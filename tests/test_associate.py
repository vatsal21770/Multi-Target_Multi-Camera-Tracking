"""Synthetic-fixture tests for src/engine/associate.py -- no dataset needed."""
from src.engine.associate import associate


def make_tracklet(camera_id, local_track_id, t_start, t_end, embedding,
                   entry_zone="A", exit_zone="A"):
    return {
        "camera_id": camera_id,
        "local_track_id": local_track_id,
        "t_start": t_start,
        "t_end": t_end,
        "entry_zone": entry_zone,
        "exit_zone": exit_zone,
        "embedding": embedding,
    }


def make_topology(window, count=5):
    return {
        "cameras": [0, 1],
        "max_gap": 10.0,
        "pairs": {
            "0->1": {"count": count, "window": list(window), "zone_transitions": {}},
        },
    }


def test_appearance_identical_tracklets_inside_window_get_same_id():
    emb = [1.0, 0.0, 0.0]
    tr_a = make_tracklet(0, 0, t_start=0.0, t_end=5.0, embedding=emb)
    tr_b = make_tracklet(1, 0, t_start=6.0, t_end=10.0, embedding=emb)  # dt = 6.0 - 5.0 = 1.0
    topology = make_topology(window=[0.5, 1.5])  # 1.0 is inside this learned window

    predictions, n_ids = associate([tr_a, tr_b], topology, tau=0.5, min_half_width=0.1,
                                    max_gap=10.0, use_prior=True, verbose=False)

    assert n_ids == 1
    assert predictions[0]["predicted_global_id"] == predictions[1]["predicted_global_id"]


def test_appearance_identical_tracklets_outside_window_get_different_ids():
    emb = [1.0, 0.0, 0.0]
    tr_a = make_tracklet(0, 0, t_start=0.0, t_end=5.0, embedding=emb)
    tr_b = make_tracklet(1, 0, t_start=20.0, t_end=25.0, embedding=emb)  # dt = 15.0
    topology = make_topology(window=[0.5, 1.5])  # 15.0 is far outside this learned window

    predictions, n_ids = associate([tr_a, tr_b], topology, tau=0.5, min_half_width=0.1,
                                    max_gap=10.0, use_prior=True, verbose=False)

    assert n_ids == 2
    assert predictions[0]["predicted_global_id"] != predictions[1]["predicted_global_id"]
