"""scripts/verify_kitti.py on synthetic KITTI trees (no real data)."""

import importlib.util
import struct
import sys
import zlib
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "verify_kitti", Path(__file__).resolve().parents[2] / "scripts" / "verify_kitti.py"
)
verify_kitti = importlib.util.module_from_spec(_spec)
sys.modules["verify_kitti"] = verify_kitti
_spec.loader.exec_module(verify_kitti)

P2 = "7.215377e+02 0 6.095593e+02 4.485728e+01 0 7.215377e+02 1.728540e+02 2.163791e-01 0 0 1 2.745884e-03"
R0 = "9.999239e-01 9.837760e-03 -7.445048e-03 -9.869795e-03 9.999421e-01 -4.278459e-03 7.402527e-03 4.351614e-03 9.999631e-01"  # real KITTI R0_rect (rigid to ~1e-7)
TR = "7.533745e-03 -9.999714e-01 -6.166020e-04 -4.069766e-03 1.480249e-02 7.280733e-04 -9.998902e-01 -7.631618e-02 9.998621e-01 7.523790e-03 1.480755e-02 -2.717806e-01"
LABEL = "Car 0.00 0 -1.57 614.24 181.78 727.31 284.77 1.57 1.73 4.15 1.00 1.75 5.63 -1.56\n"


def _png(path: Path, w: int = 8, h: int = 8) -> None:
    raw = b"".join(b"\x00" + b"\x00\x00\x00" * w for _ in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def make_object(root: Path, train=("000000", "000002"), val=("000001",)) -> Path:
    tr = root / "training"
    for idx in (*train, *val):
        _png(tr / "image_2" / f"{idx}.png")
        (tr / "label_2").mkdir(parents=True, exist_ok=True)
        (tr / "label_2" / f"{idx}.txt").write_text(LABEL)
        (tr / "calib").mkdir(parents=True, exist_ok=True)
        (tr / "calib" / f"{idx}.txt").write_text(f"P2: {P2}\nR0_rect: {R0}\nTr_velo_to_cam: {TR}\n")
    (root / "ImageSets").mkdir(parents=True, exist_ok=True)
    (root / "ImageSets" / "train.txt").write_text("\n".join(train) + "\n")
    (root / "ImageSets" / "val.txt").write_text("\n".join(val) + "\n")
    return root


def make_tracking(root: Path, seqs=("0000", "0001"), frames=3, val=("0001",)) -> Path:
    tr = root / "training"
    for seq in seqs:
        for f in range(frames):
            _png(tr / "image_02" / seq / f"{f:06d}.png")
        (tr / "label_02").mkdir(parents=True, exist_ok=True)
        (tr / "label_02" / f"{seq}.txt").write_text(
            "0 1 Car 0 0 -1.57 100 100 150 150 1.5 1.7 4.1 1.0 1.7 5.6 -1.56\n")
        (tr / "calib").mkdir(parents=True, exist_ok=True)
        # colon-less R_rect / Tr_velo_cam lines (pykitti-style keys)
        (tr / "calib" / f"{seq}.txt").write_text(f"P2: {P2}\nR_rect {R0}\nTr_velo_cam {TR}\n")
    (tr / "evaluate_tracking.seqmap.val").write_text(
        "".join(f"{s} empty 000000 {frames}\n" for s in val))
    (tr / "evaluate_tracking.seqmap.training_minus_val").write_text(
        "".join(f"{s} empty 000000 {frames}\n" for s in seqs if s not in val))
    return root


def test_ready_object_and_tracking(tmp_path, capsys):
    obj, trk = make_object(tmp_path / "obj"), make_tracking(tmp_path / "trk")
    code = verify_kitti.main(["--object-root", str(obj), "--tracking-root", str(trk)])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "split_hash[val]" in out and "KITTI READY" in out


def test_env_var_layout(tmp_path, monkeypatch, capsys):
    make_object(tmp_path / "kitti" / "object")
    monkeypatch.setenv("APCL_DATA_ROOT", str(tmp_path))
    assert verify_kitti.main(["--only", "object"]) == 0, capsys.readouterr().out


def test_missing_root_and_env_fails(monkeypatch, capsys):
    monkeypatch.delenv("APCL_DATA_ROOT", raising=False)
    assert verify_kitti.main([]) == 1
    assert "APCL_DATA_ROOT" in capsys.readouterr().out


def test_object_missing_imagesets_fails(tmp_path, capsys):
    obj = make_object(tmp_path / "obj")
    (obj / "ImageSets" / "val.txt").unlink()
    assert verify_kitti.main(["--only", "object", "--object-root", str(obj)]) == 1
    assert "ImageSets" in capsys.readouterr().out


def test_object_label_mismatch_fails(tmp_path, capsys):
    obj = make_object(tmp_path / "obj")
    (obj / "training" / "label_2" / "000002.txt").unlink()
    assert verify_kitti.main(["--only", "object", "--object-root", str(obj)]) == 1


@pytest.mark.parametrize("bad", ["frames", "calib", "overlap"])
def test_tracking_failures(tmp_path, capsys, bad):
    trk = make_tracking(tmp_path / "trk")
    tr = trk / "training"
    if bad == "frames":
        (tr / "image_02" / "0001" / "000002.png").unlink()
    elif bad == "calib":
        (tr / "calib" / "0001.txt").write_text(f"P2: {P2}\n")
    else:
        (tr / "evaluate_tracking.seqmap.training_minus_val").write_text(
            "0000 empty 000000 3\n0001 empty 000000 3\n")
    assert verify_kitti.main(["--only", "tracking", "--tracking-root", str(trk)]) == 1, capsys.readouterr().out
