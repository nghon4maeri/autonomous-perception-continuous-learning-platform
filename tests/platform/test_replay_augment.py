"""Controlled drift injection in replay: ``--augment brightness=<f>`` darkens the
image bytes sent to the gateway, in memory only; the dataset file is never modified."""

from __future__ import annotations

import hashlib

import cv2
import numpy as np
import pytest

from src.platform.ingestion import replay_producer as rp


class _Resp:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _png(tmp_path, value: int = 200):
    img = np.full((8, 10, 3), value, dtype=np.uint8)
    path = tmp_path / "000001.png"
    assert cv2.imwrite(str(path), img)
    return path


@pytest.mark.parametrize(
    ("spec", "factor"),
    [("brightness=0.3", 0.3), ("brightness=1", 1.0), (" brightness = 0.5 ", 0.5)],
)
def test_parse_augment_accepts_brightness(spec, factor):
    aug = rp.parse_augment(spec)
    assert isinstance(aug, rp.BrightnessAugment) and aug.factor == pytest.approx(factor)
    assert aug.describe() == f"brightness={factor:g}"


@pytest.mark.parametrize(
    "spec",
    ["brightness=0", "brightness=1.5", "brightness=-1", "brightness=x", "contrast=0.3", "0.3",
     "blur=0", "blur=-1", "blur=21", "blur=nan", "blur=x"],
)
def test_parse_augment_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        rp.parse_augment(spec)


def test_brightness_scales_pixels_and_keeps_format(tmp_path):
    src = _png(tmp_path, 200)
    out = rp.BrightnessAugment(0.3).apply(src.read_bytes(), ".png")
    assert out[:8] == b"\x89PNG\r\n\x1a\n"
    decoded = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded.shape == (8, 10, 3)
    assert int(decoded.max()) == 60  # round(200 * 0.3)


def test_brightness_rejects_undecodable_bytes():
    with pytest.raises(ValueError, match="decode"):
        rp.BrightnessAugment(0.3).apply(b"not an image", ".png")


def test_gateway_post_sends_darkened_bytes_and_never_touches_the_file(tmp_path):
    src = _png(tmp_path, 200)
    before = hashlib.sha256(src.read_bytes()).hexdigest()
    seen = {}

    def opener(req, timeout):
        seen["data"] = req.data
        seen["ctype"] = dict(req.header_items())["Content-type"]
        return _Resp()

    client = rp.GatewayClient(
        "http://gw:8080", opener=opener, run_id="R1", augment=rp.BrightnessAugment(0.3)
    )
    assert client.post_frame(
        sequence_id="0019", frame_id="000001", camera_id="cam2", timestamp=1.0, image_path=src
    )
    assert hashlib.sha256(src.read_bytes()).hexdigest() == before  # original untouched
    assert seen["data"] != src.read_bytes() and seen["ctype"] == "image/png"
    sent = cv2.imdecode(np.frombuffer(seen["data"], np.uint8), cv2.IMREAD_UNCHANGED)
    assert int(sent.max()) == 60


def test_gateway_post_without_augment_sends_original_bytes(tmp_path):
    src = _png(tmp_path, 200)
    seen = {}

    def opener(req, timeout):
        seen["data"] = req.data
        return _Resp()

    rp.GatewayClient("http://gw:8080", opener=opener, run_id="R1").post_frame(
        sequence_id="0019", frame_id="000001", camera_id="cam2", timestamp=1.0, image_path=src
    )
    assert seen["data"] == src.read_bytes()


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--sink", "kafka", "--augment", "brightness=0.3"], "--augment needs --sink gateway"),
        (["--sink", "gateway", "--augment", "brightness=2"], "brightness factor"),
        (["--sink", "kafka", "--replay-run-id", "R1"], "--replay-run-id needs --sink gateway"),
        (["--sink", "gateway", "--replay-run-id", "bad id/slash"], "--replay-run-id must match"),
        (["--sink", "gateway", "--replay-run-id", "R1\n"], "--replay-run-id must match"),
    ],
)
def test_cli_rejects_invalid_augment_and_run_id(extra, message, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        rp.main(["--dataset", "kitti_tracking", "--root", str(tmp_path), *extra])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_cli_passes_augment_and_run_id_to_the_gateway_client(tmp_path, monkeypatch):
    seen = {}

    class _Stop(Exception):
        pass

    def fake_client(url, run_id=None, augment=None):
        seen.update(url=url, run_id=run_id, augment=augment)
        raise _Stop

    monkeypatch.setattr(rp, "GatewayClient", fake_client)
    monkeypatch.setattr(rp, "_build_adapter", lambda *a: object())
    with pytest.raises(_Stop):
        rp.main(
            [
                "--dataset",
                "kitti_tracking",
                "--root",
                str(tmp_path),
                "--sink",
                "gateway",
                "--gateway-url",
                "http://gw:1",
                "--replay-run-id",
                "drift-b0.3",
                "--augment",
                "brightness=0.3",
            ]
        )
    assert seen["run_id"] == "drift-b0.3" and seen["augment"] == rp.BrightnessAugment(0.3)


def test_augment_failure_names_the_file(tmp_path):
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not a png")
    client = rp.GatewayClient(
        "http://gw", opener=lambda *a, **k: _Resp(), augment=rp.BrightnessAugment(0.5)
    )
    with pytest.raises(ValueError, match="broken.png"):
        client.post_frame(
            sequence_id="s", frame_id="f", camera_id="c", timestamp=0.0, image_path=bad
        )


def test_alpha_channel_is_kept_and_uint16_scaled():
    rgba = np.full((4, 4, 4), 200, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", rgba)
    out = cv2.imdecode(
        np.frombuffer(rp.BrightnessAugment(0.5).apply(buf.tobytes(), ".png"), np.uint8),
        cv2.IMREAD_UNCHANGED,
    )
    assert out[..., :3].max() == 100 and out[..., 3].min() == 200
    deep = np.full((4, 4), 60000, dtype=np.uint16)
    ok, buf = cv2.imencode(".png", deep)
    out16 = cv2.imdecode(
        np.frombuffer(rp.BrightnessAugment(0.5).apply(buf.tobytes(), ".png"), np.uint8),
        cv2.IMREAD_UNCHANGED,
    )
    assert out16.dtype == np.uint16 and int(out16.max()) == 30000


def test_jpeg_is_darkened_but_not_claimed_lossless():
    img = np.full((16, 16, 3), 200, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    out = rp.BrightnessAugment(0.3).apply(buf.tobytes(), ".jpg")
    assert out[:2] == b"\xff\xd8"  # still JPEG
    dark = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_UNCHANGED)
    assert abs(float(dark.mean()) - 60.0) < 3.0


def test_factor_one_is_an_identity_for_pixels_and_image_stats(tmp_path):
    """The control run uses brightness=1.0 so it goes through the same decode/encode path as the
    injection; PNG is lossless, so pixels and the gateway's image_stats must be unchanged."""
    from src.common.image import image_stats

    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(37, 53, 3), dtype=np.uint8)
    src = tmp_path / "rand.png"
    assert cv2.imwrite(str(src), img)
    out = rp.BrightnessAugment(1.0).apply(src.read_bytes(), ".png")
    back = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(back, img)
    assert image_stats(back) == image_stats(img)


def test_unencodable_suffix_raises_value_error_not_cv2_error(tmp_path):
    src = _png(tmp_path, 200)
    with pytest.raises(ValueError, match="re-encode"):
        rp.BrightnessAugment(0.5).apply(src.read_bytes(), ".xyz")


def test_blur_lowers_the_blur_score_and_keeps_brightness():
    from src.common.image import image_stats

    img = np.random.default_rng(0).integers(0, 256, (64, 80, 3), dtype=np.uint8)
    data = cv2.imencode(".png", img)[1].tobytes()
    stats = [image_stats(img)]
    for spec in ("blur=0.4", "blur=1"):
        aug = rp.parse_augment(spec)
        assert isinstance(aug, rp.GaussianBlurAugment) and aug.describe() == spec
        out = aug.apply(data, ".png")
        stats.append(image_stats(cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_UNCHANGED)))
    scores = [s["blur_score"] for s in stats]
    assert scores[0] > scores[1] > scores[2]
    assert [s["brightness"] for s in stats] == pytest.approx([stats[0]["brightness"]] * 3, abs=0.5)


def test_blur_keeps_the_alpha_channel():
    img = np.zeros((16, 16, 4), dtype=np.uint8)
    img[4:12, 4:12] = 255
    out = rp.GaussianBlurAugment(2.0).apply(cv2.imencode(".png", img)[1].tobytes(), ".png")
    decoded = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_UNCHANGED)
    assert (decoded[..., 3] == img[..., 3]).all() and (decoded[..., :3] != img[..., :3]).any()
