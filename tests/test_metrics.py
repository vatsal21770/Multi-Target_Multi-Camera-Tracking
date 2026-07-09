"""Synthetic-fixture tests for src/eval/metrics.py -- no dataset needed."""
import pytest

from src.eval.metrics import compute_metrics


def gt_tracklet(camera_id, local_track_id, global_id_gt, t_start):
    return {"camera_id": camera_id, "local_track_id": local_track_id,
            "global_id_gt": global_id_gt, "t_start": t_start}


def prediction(camera_id, local_track_id, predicted_global_id, t_start):
    return {"camera_id": camera_id, "local_track_id": local_track_id,
            "predicted_global_id": predicted_global_id, "t_start": t_start}


def test_idf1_is_1_when_prediction_matches_gt():
    tracklets = [
        gt_tracklet(0, 0, global_id_gt=0, t_start=0.0),
        gt_tracklet(1, 0, global_id_gt=0, t_start=1.0),
        gt_tracklet(0, 1, global_id_gt=1, t_start=2.0),
    ]
    predictions = [
        prediction(0, 0, predicted_global_id=0, t_start=0.0),
        prediction(1, 0, predicted_global_id=0, t_start=1.0),
        prediction(0, 1, predicted_global_id=1, t_start=2.0),
    ]

    summary = compute_metrics(predictions, tracklets, name="test")

    assert summary["idf1"].iloc[0] == pytest.approx(1.0)


def test_idf1_below_1_on_known_mismatch():
    tracklets = [
        gt_tracklet(0, 0, global_id_gt=0, t_start=0.0),
        gt_tracklet(1, 0, global_id_gt=0, t_start=1.0),
        gt_tracklet(0, 1, global_id_gt=1, t_start=2.0),
    ]
    predictions = [
        prediction(0, 0, predicted_global_id=0, t_start=0.0),
        prediction(1, 0, predicted_global_id=99, t_start=1.0),  # should be 0, not 99
        prediction(0, 1, predicted_global_id=1, t_start=2.0),
    ]

    summary = compute_metrics(predictions, tracklets, name="test")

    assert summary["idf1"].iloc[0] < 1.0
