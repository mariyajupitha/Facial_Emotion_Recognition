"""Unit tests: emotion mapping, smoothing, valence/arousal, tracking."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.emotions import (EMOTIONS, TemporalSmoother, ferplus8_to_7,
                          valence_arousal_engagement)
from app.tracking import Tracker


def test_ferplus_mapping_sums_to_one_and_covers_7_classes():
    probs8 = [0.1, 0.4, 0.05, 0.1, 0.05, 0.1, 0.1, 0.1]  # neutral..contempt
    out = ferplus8_to_7(probs8)
    assert set(out) == set(EMOTIONS)
    assert abs(sum(out.values()) - 1.0) < 1e-9
    assert out["happy"] == 0.4
    # contempt split: half disgust, half neutral
    assert abs(out["disgust"] - (0.1 + 0.05)) < 1e-9
    assert abs(out["neutral"] - (0.1 + 0.05)) < 1e-9


def test_valence_arousal_engagement_bounds():
    happy = valence_arousal_engagement({"happy": 1.0})
    assert happy["valence"] == 1.0 and happy["arousal"] == 0.6
    assert 0.0 <= happy["engagement"] <= 1.0
    sad = valence_arousal_engagement({"sad": 1.0})
    assert sad["valence"] == -0.85
    neutral = valence_arousal_engagement({"neutral": 1.0})
    assert neutral["engagement"] < happy["engagement"]


def test_temporal_smoother_window_average():
    s = TemporalSmoother(window=3)
    s.push("t1", {"happy": 1.0})
    s.push("t1", {"sad": 1.0})
    out = s.push("t1", {"sad": 1.0})
    assert abs(out["happy"] - 1 / 3) < 1e-9
    assert abs(out["sad"] - 2 / 3) < 1e-9
    # window slides: 4th push drops the first
    out = s.push("t1", {"sad": 1.0})
    assert out["happy"] == 0.0
    s.reset("t1")
    assert s.push("t1", {"neutral": 1.0})["neutral"] == 1.0


def test_tracker_assigns_stable_ids():
    tr = Tracker()
    ids1 = tr.update([(10, 10, 50, 50), (200, 10, 50, 50)])
    ids2 = tr.update([(12, 11, 50, 50), (198, 12, 50, 50)])
    assert ids1 == ids2 == [1, 2]
    ids3 = tr.update([(12, 11, 50, 50)])
    assert ids3 == [1]
