"""SAM 2.1 (Segment Anything Model 2.1) wrapper for APCL instance segmentation.

Model: SAM 2.1 Hiera-Small (facebook/sam2.1-hiera-small)
  - ~46M parameters
  - Estimated VRAM: ~2.5 GB (fits in RTX 4060 8GB alongside YOLOv8n inference)
  - Supports both image and video segmentation via temporal memory

VRAM budget on RTX 4060 (8GB peak):
  - SAM 2.1 Hiera-Small image mode: ~2.5 GB
  - YOLOv8n inference: ~0.5 GB
  - Total for joint detection+segmentation: ~3.0 GB — SAFE
  - DO NOT load SAM during model training (would exceed 7.5 GB budget)

Usage modes:
  1. Image mode (box-prompted):   segment_boxes(image, boxes)
  2. Video mode (propagation):    segment_video(frame_dir, init_boxes)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

# VRAM estimates in MB for APCL capacity planning
_VRAM_ESTIMATES_MB: dict[str, int] = {
    "facebook/sam2.1-hiera-tiny":      1500,
    "facebook/sam2.1-hiera-small":     2500,
    "facebook/sam2.1-hiera-base-plus": 4000,
    "facebook/sam2.1-hiera-large":     6000,
}

# Default model — Hiera-Small balances accuracy vs VRAM on RTX 4060
DEFAULT_MODEL_ID = "facebook/sam2.1-hiera-small"


@dataclass
class SegmentationResult:
    """Single object segmentation output."""

    mask: np.ndarray        # bool (H, W) — True = foreground
    score: float            # SAM confidence score [0, 1]
    bbox: list[float]       # [x1, y1, x2, y2] input box that generated this mask
    track_id: str | None = None   # set by TrackManager when fusing with tracking


@dataclass
class SAMWrapper:
    """Wraps SAM 2.1 for box-prompted and video segmentation.

    Model is loaded lazily on first inference call to avoid holding VRAM
    during dataset preprocessing or training stages.

    Args:
        model_id:  HuggingFace model ID or local checkpoint path.
        device:    "cuda", "cpu", or None (auto-detect).

    Usage::

        sam = SAMWrapper()
        masks = sam.segment_boxes(image, [[100, 50, 300, 200], [400, 100, 600, 300]])
        for result in masks:
            print(result.score, result.mask.shape)
    """

    model_id: str = DEFAULT_MODEL_ID
    device: str | None = None
    _predictor: Any = field(init=False, default=None)
    _video_predictor: Any = field(init=False, default=None)
    _loaded_device: str = field(init=False, default="")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def segment_boxes(
        self,
        image: np.ndarray,
        boxes: list[list[float]],
    ) -> list[SegmentationResult]:
        """Segment objects from bounding-box prompts (image mode).

        Args:
            image:  BGR or RGB image (H, W, 3) uint8.
            boxes:  List of [x1, y1, x2, y2] boxes in pixel coordinates.

        Returns:
            List of SegmentationResult, one per input box.
            If SAM is not available, returns empty-mask placeholders.
        """
        if not boxes:
            return []

        try:
            predictor = self._get_predictor()
        except (ImportError, RuntimeError) as exc:
            logger.warning("SAM 2.1 not available (%s) — returning empty masks.", exc)
            return self._empty_results(image, boxes)

        rgb = image[:, :, ::-1] if image.shape[2] == 3 else image  # BGR→RGB
        predictor.set_image(rgb)

        results = []
        for box in boxes:
            box_arr = np.array(box, dtype=np.float32)
            with torch.inference_mode():
                masks, scores, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=box_arr,
                    multimask_output=False,
                )
            # masks shape: (num_masks, H, W) — we use multimask_output=False so num_masks=1
            best_mask = masks[0].astype(bool)
            best_score = float(scores[0])
            results.append(SegmentationResult(mask=best_mask, score=best_score, bbox=list(box)))

        return results

    def segment_video(
        self,
        frames: list[np.ndarray],
        init_boxes: dict[str, list[float]],
    ) -> dict[int, list[SegmentationResult]]:
        """Propagate masks across a video sequence using SAM 2.1 memory module.

        Args:
            frames:      Ordered list of BGR frames.
            init_boxes:  Dict mapping object_id (str) → [x1, y1, x2, y2] box
                         for the FIRST frame. SAM propagates these forward.

        Returns:
            Dict mapping frame_index → list of SegmentationResult with track_id set.
        """
        if not frames or not init_boxes:
            return {}

        try:
            video_predictor = self._get_video_predictor()
        except (ImportError, RuntimeError) as exc:
            logger.warning("SAM 2.1 video predictor not available (%s).", exc)
            return {}

        with torch.inference_mode():
            inference_state = video_predictor.init_state_from_frames(
                [f[:, :, ::-1] for f in frames]  # BGR→RGB for all frames
            )

            # Register initial boxes for frame 0
            for obj_id_str, box in init_boxes.items():
                video_predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=0,
                    obj_id=int(obj_id_str),
                    box=np.array(box, dtype=np.float32),
                )

            # Propagate
            frame_results: dict[int, list[SegmentationResult]] = {}
            for frame_idx, obj_ids, mask_logits in video_predictor.propagate_in_video(inference_state):
                masks = (mask_logits > 0.0).cpu().numpy()   # (N_obj, 1, H, W)
                frame_results[frame_idx] = []
                for i, obj_id in enumerate(obj_ids):
                    mask = masks[i, 0].astype(bool)
                    frame_results[frame_idx].append(SegmentationResult(
                        mask=mask,
                        score=1.0,     # SAM video mode does not output per-mask scores
                        bbox=init_boxes.get(str(obj_id), [0, 0, 0, 0]),
                        track_id=str(obj_id),
                    ))

        return frame_results

    # ------------------------------------------------------------------
    # Capacity planning
    # ------------------------------------------------------------------

    def estimate_vram_mb(self) -> int:
        """Return estimated VRAM usage in MB for capacity planning."""
        return _VRAM_ESTIMATES_MB.get(self.model_id, 2500)

    def is_safe_to_load(self, available_vram_mb: int) -> bool:
        """Return True if loading this model fits within the available VRAM."""
        return available_vram_mb >= self.estimate_vram_mb() + 500  # 500MB headroom

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _resolve_device(self) -> str:
        if self.device is not None:
            return self.device
        if torch.cuda.is_available():
            return "cuda"
        logger.warning("CUDA not available — SAM 2.1 running on CPU (very slow).")
        return "cpu"

    def _get_predictor(self) -> Any:
        if self._predictor is not None:
            return self._predictor
        try:
            from sam2.build_sam import build_sam2_hf
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise ImportError(
                "sam2 is required — pip install 'git+https://github.com/facebookresearch/sam2'"
            ) from exc

        device = self._resolve_device()
        logger.info("Loading SAM 2.1 image predictor: %s on %s ...", self.model_id, device)

        with torch.device(device):
            sam_model = build_sam2_hf(self.model_id)
            self._predictor = SAM2ImagePredictor(sam_model)

        self._loaded_device = device
        logger.info("SAM 2.1 loaded. Estimated VRAM: %d MB", self.estimate_vram_mb())
        return self._predictor

    def _get_video_predictor(self) -> Any:
        if self._video_predictor is not None:
            return self._video_predictor
        try:
            from sam2.sam2_video_predictor import SAM2VideoPredictor
        except ImportError as exc:
            raise ImportError("sam2 required for video segmentation") from exc

        device = self._resolve_device()
        logger.info("Loading SAM 2.1 video predictor: %s on %s ...", self.model_id, device)
        self._video_predictor = SAM2VideoPredictor.from_pretrained(
            self.model_id, device=device
        )
        return self._video_predictor

    @staticmethod
    def _empty_results(image: np.ndarray, boxes: list[list[float]]) -> list[SegmentationResult]:
        """Return zero-masks when SAM is unavailable — avoids crashing the pipeline."""
        h, w = image.shape[:2]
        return [
            SegmentationResult(
                mask=np.zeros((h, w), dtype=bool),
                score=0.0,
                bbox=box,
            )
            for box in boxes
        ]

    def unload(self) -> None:
        """Release VRAM by deleting the SAM model from memory."""
        if self._predictor is not None:
            del self._predictor
            self._predictor = None
        if self._video_predictor is not None:
            del self._video_predictor
            self._video_predictor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("SAM 2.1 unloaded from memory.")
