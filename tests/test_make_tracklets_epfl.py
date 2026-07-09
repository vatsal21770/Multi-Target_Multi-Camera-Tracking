"""Synthetic-fixture tests for src/prep/make_tracklets_epfl.py -- no dataset needed."""
import numpy as np
import pytest

from src.prep.make_tracklets_epfl import grid_to_tv, parse_gt, project


def write_gt(path, n_frames, n_people, grid_w, grid_h, step, first_frame, last_frame, rows):
    lines = ["1\n"]
    lines.append(f"{n_frames}\t{n_people}\t{grid_w}\t{grid_h}\t{step}\t{first_frame}\t{last_frame}\n")
    for row in rows:
        lines.append("\t".join(str(v) for v in row) + "\t\n")
    path.write_text("".join(lines))


def test_gt_header_parse_ignores_line1_and_frame_equals_row_index(tmp_path):
    gt_path = tmp_path / "gt.txt"
    n_frames, n_people = 5, 2
    # first_frame/step deliberately nonzero and not 1: if a WRONG "frame = first_frame + i*step"
    # formula crept back in, it would index a different row than "frame = row_index" -- this
    # makes that regression detectable via the per-row content check below.
    first_frame, step = 100, 7
    rows = [[i * 10 + p for p in range(n_people)] for i in range(n_frames)]
    write_gt(gt_path, n_frames, n_people, grid_w=56, grid_h=56, step=step,
             first_frame=first_frame, last_frame=n_frames - 1, rows=rows)

    header, data = parse_gt(gt_path)

    assert header == {
        "n_frames": n_frames, "n_people": n_people, "grid_w": 56, "grid_h": 56,
        "step": step, "first_frame": first_frame, "last_frame": n_frames - 1,
    }
    assert len(data) == n_frames
    # row_index i must map directly to data[i] (frame = row_index), not data[first_frame + i*step]
    for i in range(n_frames):
        assert data[i] == rows[i]


def test_grid_to_tv_known_cell():
    # grid_w=56, grid_h=56, tv_origin=(0,0), tv_dims=(358,360): the actual laboratory-6p params
    grid_w, grid_h = 56, 56
    tv_origin = (0.0, 0.0)
    tv_dims = (358.0, 360.0)
    pos = 5 * grid_w + 3  # row 5, col 3

    tv_x, tv_y = grid_to_tv(pos, grid_w, grid_h, tv_origin, tv_dims)

    expected_x = (3 + 0.5) * (358.0 / 56)
    expected_y = (5 + 0.5) * (360.0 / 56)
    assert tv_x == pytest.approx(expected_x)
    assert tv_y == pytest.approx(expected_y)


def test_homography_inverse_roundtrips_a_point():
    rng = np.random.default_rng(0)
    while True:
        H = rng.uniform(-2, 2, size=(3, 3))
        if abs(np.linalg.det(H)) > 1e-3:
            break
    H_inv = np.linalg.inv(H)

    tv_x, tv_y = 12.5, -7.3
    image_pt = project(H_inv, tv_x, tv_y)  # top-view -> image, via H^-1 (CLAUDE.md convention)
    assert image_pt is not None

    back_tv = project(H, image_pt[0], image_pt[1])  # image -> top-view, via H
    assert back_tv is not None
    assert back_tv[0] == pytest.approx(tv_x, abs=1e-6)
    assert back_tv[1] == pytest.approx(tv_y, abs=1e-6)
