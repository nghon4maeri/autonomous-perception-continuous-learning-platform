"""What a detector and an embedding model say about unlabelled pictures, for src/platform/training/frame_selection.py."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from src.common.image import image_stats
from src.platform.training.frame_selection import instability, mirror

DINO_REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DINO_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
DINO_SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
DINO_SIZE = 224  # a multiple of the patch size 14
BATCH, READERS = 32, 8
_MEAN, _STD = (np.array(v, np.float32) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))


def _pictures(paths: Sequence[Path]) -> Iterator[list[np.ndarray]]:
    """Batches of BGR pictures, read by several threads. An unreadable picture is an error."""
    import cv2

    def read(path: Path) -> np.ndarray:
        picture = cv2.imread(str(path))
        if picture is None:
            raise ValueError(f"cannot read the picture {path.name}")
        return picture

    with ThreadPoolExecutor(READERS) as pool:
        for i in range(0, len(paths), BATCH):
            yield list(pool.map(read, paths[i : i + BATCH]))


def load_dino(folder: Path) -> torch.nn.Module:
    """DINOv2 ViT-S/14 at a fixed commit, with checked weights that are kept in ``folder``."""
    weights = folder / "dinov2_vits14.pth"
    if not weights.exists():
        torch.hub.download_url_to_file(DINO_URL, str(weights), hash_prefix=DINO_SHA256, progress=False)
    if hashlib.sha256(weights.read_bytes()).hexdigest() != DINO_SHA256:
        raise ValueError(f"{weights} is not the expected file")
    net = torch.hub.load(DINO_REPO, "dinov2_vits14", pretrained=False, trust_repo=True, skip_validation=True, verbose=False)  # a commit, no branch
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return net.eval()


def embeddings(net: torch.nn.Module, paths: Sequence[Path], device: str) -> np.ndarray:
    """(pictures, 384), length 1"""
    import cv2

    net = net.to(device)
    out = []
    for batch in _pictures(paths):
        x = np.stack([cv2.resize(p, (DINO_SIZE, DINO_SIZE), interpolation=cv2.INTER_AREA)[..., ::-1] for p in batch])
        x = ((x.astype(np.float32) / 255 - _MEAN) / _STD).transpose(0, 3, 1, 2)
        with torch.inference_mode():
            out.append(torch.nn.functional.normalize(net(torch.from_numpy(x).to(device)), dim=1).float().cpu().numpy())
    return np.concatenate(out)


def flip_signals(weights: Path, paths: Sequence[Path], confidence: float, device: str) -> dict[str, np.ndarray]:
    """Per picture: ``instability`` (NaN: no box in either view), ``brightness`` and ``sharpness``."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    rows = []
    for batch in _pictures(paths):
        views = [model.predict(v, conf=confidence, device=device, verbose=False)
                 for v in (batch, [np.ascontiguousarray(p[:, ::-1]) for p in batch])]
        for picture, plain, flipped in zip(batch, *views, strict=True):
            a, b = plain.boxes.cpu().numpy(), flipped.boxes.cpu().numpy()
            score = instability(a.xyxy, a.cls, mirror(b.xyxy, picture.shape[1]), b.cls)
            stats = image_stats(picture)
            rows.append((np.nan if score is None else score, stats["brightness"], stats["blur_score"]))
    columns = np.array(rows, dtype=float).reshape(-1, 3).T
    return dict(zip(("instability", "brightness", "sharpness"), columns, strict=True))
