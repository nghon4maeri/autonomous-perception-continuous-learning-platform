"""Drive-level leakage guard for the S3 flywheel (ADR-021).

Frames the flywheel adds to train must come from raw drives disjoint from the drives of the
object val split (3DOP). Unknown drives are rejected (fail-closed).
"""

from __future__ import annotations

import pytest

from datasets.adapters.kitti.drives import (
    DriveLeakageError,
    FrameRef,
    RawFrame,
    _tracking_drives_from_matches,
    assert_disjoint_splits,
    check_flywheel_frames,
    derive_tracking_drives,
    load_object_drive_map,
    load_object_raw_frames,
    load_tracking_drive_map,
    protected_drives,
    verify_tracking_offsets,
)

D5 = "2011_09_26_drive_0005_sync"
D9 = "2011_09_26_drive_0009_sync"
D11 = "2011_09_26_drive_0011_sync"


def _object_files(tmp_path, mapping_lines, rand):
    m = tmp_path / "train_mapping.txt"
    m.write_text("\n".join(mapping_lines) + "\n")
    r = tmp_path / "train_rand.txt"
    r.write_text(",".join(str(i) for i in rand) + "\n")
    return m, r


def test_object_map_follows_train_rand_permutation(tmp_path):
    # object frame i uses line rand[i] (1-based) of train_mapping.txt
    m, r = _object_files(
        tmp_path,
        [
            f"2011_09_26 {D5} 0000000010",
            f"2011_09_26 {D9} 0000000020",
            f"2011_09_26 {D11} 0000000030",
        ],
        [3, 1, 2],
    )
    got = load_object_drive_map(m, r, n_frames=3)
    assert got == {"000000": D11, "000001": D5, "000002": D9}


@pytest.mark.parametrize(
    "rand, why",
    [
        ([1, 1, 2], "permutation"),
        ([1, 2], "entries"),
        ([0, 1, 2], "permutation"),
        ([1, 2, 4], "permutation"),
    ],
)
def test_object_map_rejects_bad_permutation(tmp_path, rand, why):
    m, r = _object_files(tmp_path, [f"2011_09_26 {D5} 0000000010"] * 3, rand)
    with pytest.raises(ValueError, match=why):
        load_object_drive_map(m, r, n_frames=3)


def test_object_map_rejects_malformed_mapping_line(tmp_path):
    m, r = _object_files(
        tmp_path, [f"2011_09_26 {D5}", f"2011_09_26 {D9} 1", f"2011_09_26 {D11} 2"], [1, 2, 3]
    )
    with pytest.raises(ValueError, match="line 1"):
        load_object_drive_map(m, r, n_frames=3)


def test_object_map_rejects_bad_drive_name(tmp_path):
    m, r = _object_files(
        tmp_path,
        ["2011_09_26 not_a_drive 1", f"2011_09_26 {D9} 1", f"2011_09_26 {D11} 2"],
        [1, 2, 3],
    )
    with pytest.raises(ValueError, match="drive"):
        load_object_drive_map(m, r, n_frames=3)


def test_tracking_map_parses_and_requires_source(tmp_path):
    p = tmp_path / "tracking_drives.txt"
    p.write_text(f"# source: owner-verified list\n0000 {D5}\n0001 {D9}\n")
    assert load_tracking_drive_map(p) == {"0000": D5, "0001": D9}
    p.write_text(f"0000 {D5}\n")
    with pytest.raises(ValueError, match="source"):
        load_tracking_drive_map(p)


def test_tracking_map_rejects_duplicate_sequence(tmp_path):
    p = tmp_path / "tracking_drives.txt"
    p.write_text(f"# source: x\n0000 {D5}\n0000 {D9}\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_tracking_drive_map(p)


def test_protected_drives_requires_every_val_frame_mapped():
    obj = {"000000": D5, "000001": D9}
    assert protected_drives(obj, ["000000"]) == frozenset({D5})
    with pytest.raises(ValueError, match="000007"):
        protected_drives(obj, ["000000", "000007"])


def test_frame_ref_parse_and_validation():
    assert FrameRef.parse("tracking/training/0017/000123") == FrameRef(
        "tracking", "training", "0017", "000123"
    )
    assert FrameRef.parse("object/training/000042") == FrameRef(
        "object", "training", None, "000042"
    )
    for bad in [
        "tracking/training/0017",
        "object/000001",
        "raw/training/000001",
        "tracking/training/17/000001",
        "object/training/abc",
        "object/val/000001",
    ]:
        with pytest.raises(ValueError):
            FrameRef.parse(bad)


def test_check_accepts_disjoint_drives_and_reports():
    rep = check_flywheel_frames(
        [FrameRef.parse("tracking/training/0001/000000"), FrameRef.parse("object/training/000002")],
        object_drives={"000002": D11},
        tracking_drives={"0001": D9},
        protected=frozenset({D5}),
    )
    assert rep.n_frames == 2
    assert rep.drives == frozenset({D9, D11})


def test_check_rejects_frame_from_protected_drive():
    with pytest.raises(DriveLeakageError, match=D5) as ei:
        check_flywheel_frames(
            [
                FrameRef.parse("tracking/training/0000/000005"),
                FrameRef.parse("tracking/training/0001/000000"),
            ],
            object_drives={},
            tracking_drives={"0000": D5, "0001": D9},
            protected=frozenset({D5}),
        )
    assert ei.value.overlapping == {D5: 1}


def test_check_is_fail_closed_on_unknown_drive():
    with pytest.raises(DriveLeakageError, match="unknown drive") as ei:
        check_flywheel_frames(
            [FrameRef.parse("tracking/training/0020/000000")],
            object_drives={},
            tracking_drives={"0001": D9},
            protected=frozenset({D5}),
        )
    assert ei.value.unknown == ["tracking/training/0020/000000"]


def test_check_rejects_empty_protected_set():
    # an empty protected set means the val mapping was not loaded: never pass silently
    with pytest.raises(ValueError, match="protected"):
        check_flywheel_frames(
            [FrameRef.parse("object/training/000002")],
            object_drives={"000002": D11},
            tracking_drives={},
            protected=frozenset(),
        )


def test_check_rejects_object_val_frame_itself():
    # an object frame from a val drive is a leak even if the caller forgot to filter val ids
    with pytest.raises(DriveLeakageError):
        check_flywheel_frames(
            [FrameRef.parse("object/training/000000")],
            object_drives={"000000": D5},
            tracking_drives={},
            protected=frozenset({D5}),
        )


def test_tracking_drives_from_pixel_matches():
    # (sequence, tracking frame, object frame) triples of pixel-identical images
    matches = [
        ("0001", "000000", "000000"),
        ("0001", "000004", "000001"),
        ("0002", "000010", "000002"),
    ]
    obj = {"000000": D5, "000001": D5, "000002": D9}
    assert _tracking_drives_from_matches(matches, obj) == {"0001": D5, "0002": D9}


def test__tracking_drives_from_matches_rejects_conflicting_drives():
    matches = [("0001", "000000", "000000"), ("0001", "000004", "000001")]
    with pytest.raises(ValueError, match="0001"):
        _tracking_drives_from_matches(matches, {"000000": D5, "000001": D9})


def test__tracking_drives_from_matches_rejects_unmapped_object_frame():
    with pytest.raises(ValueError, match="000009"):
        _tracking_drives_from_matches([("0001", "000000", "000009")], {"000000": D5})


def test_object_map_rejects_interior_blank_line(tmp_path):
    m, r = _object_files(tmp_path, [f"2011_09_26 {D5} 1", "", f"2011_09_26 {D9} 2"], [1, 2, 3])
    with pytest.raises(ValueError, match="blank line"):
        load_object_drive_map(m, r, n_frames=3)


def test_object_map_accepts_crlf_and_rejects_date_mismatch_and_bad_entry(tmp_path):
    m = tmp_path / "train_mapping.txt"
    r = tmp_path / "train_rand.txt"
    m.write_text(f"2011_09_26 {D5} 1\r\n2011_09_26 {D9} 2\r\n")
    r.write_text("2,1\r\n")
    assert load_object_drive_map(m, r, n_frames=2) == {"000000": D9, "000001": D5}
    r.write_text("2,x\n")
    with pytest.raises(ValueError, match="non-integer"):
        load_object_drive_map(m, r, n_frames=2)
    m.write_text(f"2011_09_28 {D5} 1\n2011_09_26 {D9} 2\n")
    r.write_text("1,2\n")
    with pytest.raises(ValueError, match="does not match"):
        load_object_drive_map(m, r, n_frames=2)


def test_offsets_pass_for_contiguous_segment_and_catch_inverted_permutation(tmp_path):
    # 4 raw frames of D5 (raw 100..103) and 2 of D9; tracking 0001 = D5 raw 100.. at offset 100
    lines = [f"2011_09_26 {D5} {100 + k}" for k in range(4)] + [
        f"2011_09_26 {D9} {7 + k}" for k in range(2)
    ]
    rand = [3, 1, 6, 4, 2, 5]  # object i -> mapping line rand[i]
    m, r = _object_files(tmp_path, lines, rand)
    raw = load_object_raw_frames(m, r, n_frames=6)
    # object 000001 -> line 1 (raw 100), 000004 -> line 2 (raw 101), 000000 -> line 3 (raw 102)
    matches = [
        ("0001", "000000", "000001"),
        ("0001", "000001", "000004"),
        ("0001", "000002", "000000"),
    ]
    assert verify_tracking_offsets(matches, raw) == {"0001": 100}
    inverse = [0] * 6
    for i, line in enumerate(rand, 1):
        inverse[line - 1] = i
    m2, r2 = _object_files(tmp_path, lines, inverse)
    with pytest.raises(ValueError, match="contiguous"):
        verify_tracking_offsets(matches, load_object_raw_frames(m2, r2, n_frames=6))


def test_offsets_reject_sequence_spanning_two_drives():
    raw = {"000000": RawFrame(D5, 10), "000001": RawFrame(D9, 11)}
    with pytest.raises(ValueError, match="0003"):
        verify_tracking_offsets([("0003", "000000", "000000"), ("0003", "000001", "000001")], raw)


def test_assert_disjoint_splits():
    obj = {"000000": D5, "000001": D9, "000002": D5}
    assert_disjoint_splits(obj, ["000000", "000002"], ["000001"])
    with pytest.raises(ValueError, match=D5):
        assert_disjoint_splits(obj, ["000000"], ["000001", "000002"])


def test_protected_drives_rejects_empty_and_accepts_tuple():
    with pytest.raises(ValueError, match="empty"):
        protected_drives({"000000": D5}, [])
    assert protected_drives({"000000": D5}, ("000000",)) == frozenset({D5})


def test_check_rejects_empty_frames_and_reports_overlap_and_unknown_together():
    with pytest.raises(ValueError, match="no flywheel frames"):
        check_flywheel_frames([], object_drives={}, tracking_drives={}, protected=frozenset({D5}))
    with pytest.raises(DriveLeakageError) as ei:
        check_flywheel_frames(
            [
                FrameRef.parse("tracking/training/0000/000000"),
                FrameRef.parse("tracking/training/0009/000000"),
            ],
            object_drives={},
            tracking_drives={"0000": D5},
            protected=frozenset({D5}),
        )
    assert ei.value.overlapping == {D5: 1}
    assert ei.value.unknown == ["tracking/training/0009/000000"]


def test_leakage_error_is_not_a_value_error():
    assert not issubclass(DriveLeakageError, ValueError)


def test_frame_ref_rejects_inconsistent_fields():
    for args in [
        ("tracking", "training", None, "000001"),
        ("object", "training", "0001", "000001"),
        ("raw", "training", None, "000001"),
        ("object", "val", None, "000001"),
    ]:
        with pytest.raises(ValueError):
            FrameRef(*args)
    with pytest.raises(ValueError):
        FrameRef.parse("object/training/000001\n")


def test_testing_frames_are_always_unknown():
    # testing ids reuse training ids but come from other drives
    with pytest.raises(DriveLeakageError, match="unknown drive"):
        check_flywheel_frames(
            [
                FrameRef.parse("tracking/testing/0001/000000"),
                FrameRef.parse("object/testing/000002"),
            ],
            object_drives={"000002": D11},
            tracking_drives={"0001": D9},
            protected=frozenset({D5}),
        )


@pytest.mark.parametrize("bad", ["", "unknown", D5 + " ", "2011_09_26_drive_0005"])
def test_check_rejects_malformed_drive_names(bad):
    with pytest.raises(ValueError, match="raw drive"):
        check_flywheel_frames(
            [FrameRef.parse("tracking/training/0001/000000")],
            object_drives={},
            tracking_drives={"0001": bad},
            protected=frozenset({D5}),
        )
    with pytest.raises(ValueError, match="raw drive"):
        check_flywheel_frames(
            [FrameRef.parse("tracking/training/0001/000000")],
            object_drives={},
            tracking_drives={"0001": D9},
            protected=frozenset({bad}),
        )


def test_offsets_reject_empty_single_frame_and_negative_offset():
    raw = {"000000": RawFrame(D5, 3), "000001": RawFrame(D5, 4)}
    with pytest.raises(ValueError, match="no pixel matches"):
        verify_tracking_offsets([], raw)
    with pytest.raises(ValueError, match="< 2"):
        verify_tracking_offsets([("0001", "000000", "000000"), ("0001", "000000", "000000")], raw)
    with pytest.raises(ValueError, match="contiguous"):
        verify_tracking_offsets([("0001", "000010", "000000"), ("0001", "000011", "000001")], raw)


def test_derive_tracking_drives_runs_offset_check():
    raw = {"000000": RawFrame(D5, 3), "000001": RawFrame(D5, 4), "000002": RawFrame(D5, 9)}
    assert derive_tracking_drives(
        [("0001", "000000", "000000"), ("0001", "000001", "000001")], raw
    ) == {"0001": D5}
    with pytest.raises(ValueError, match="contiguous"):
        derive_tracking_drives([("0001", "000000", "000000"), ("0001", "000001", "000002")], raw)


def test_train_rand_rejects_empty_field_and_accepts_multiline(tmp_path):
    m, r = _object_files(
        tmp_path, [f"2011_09_26 {D5} 1", f"2011_09_26 {D9} 2", f"2011_09_26 {D11} 3"], [1, 2, 3]
    )
    r.write_text("1,,2,3\n")
    with pytest.raises(ValueError, match="empty or non-integer"):
        load_object_drive_map(m, r, n_frames=3)
    r.write_text("3,1\n2\n")
    assert load_object_drive_map(m, r, n_frames=3) == {"000000": D11, "000001": D5, "000002": D9}


def test_assert_disjoint_splits_requires_mapped_train_ids():
    with pytest.raises(ValueError, match="train frames without"):
        assert_disjoint_splits({"000000": D5}, ["000000"], ["000003"])


def test_assert_disjoint_splits_with_generators_still_detects_shared_drive():
    obj = {"000000": D5, "000001": D5}
    with pytest.raises(ValueError, match=D5):
        assert_disjoint_splits(obj, (v for v in ["000000"]), (t for t in ["000001"]))


@pytest.mark.parametrize(
    "match",
    [
        ("0001", "0", "000000"),
        ("0001", "-5", "000000"),
        ("1", "000000", "000000"),
        ("0001", "000000", "x"),
    ],
)
def test_offsets_and_derivation_reject_malformed_matches(match):
    raw = {"000000": RawFrame(D5, 3), "000001": RawFrame(D5, 4)}
    with pytest.raises(ValueError, match="malformed match"):
        verify_tracking_offsets([match, ("0001", "000001", "000001")], raw)
    with pytest.raises(ValueError, match="malformed match"):
        _tracking_drives_from_matches([match], {"000000": D5})


def test_train_rand_allows_comma_at_line_end(tmp_path):
    m, r = _object_files(
        tmp_path, [f"2011_09_26 {D5} 1", f"2011_09_26 {D9} 2", f"2011_09_26 {D11} 3"], [1, 2, 3]
    )
    r.write_text("3,1,\n2,\n")
    assert load_object_drive_map(m, r, n_frames=3) == {"000000": D11, "000001": D5, "000002": D9}


@pytest.mark.parametrize(
    "text, why", [("3,1,,\n2\n", "empty or non-integer"), ("3,1\n\n2\n", "blank line")]
)
def test_train_rand_rejects_double_comma_and_interior_blank_line(tmp_path, text, why):
    m, r = _object_files(
        tmp_path, [f"2011_09_26 {D5} 1", f"2011_09_26 {D9} 2", f"2011_09_26 {D11} 3"], [1, 2, 3]
    )
    r.write_text(text)
    with pytest.raises(ValueError, match=why):
        load_object_drive_map(m, r, n_frames=3)
