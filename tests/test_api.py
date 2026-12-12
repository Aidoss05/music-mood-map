import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.drift import drift_report, psi

client = TestClient(app)

GOOD = dict(danceability=0.7, energy=0.8, loudness=-5.0, speechiness=0.05, acousticness=0.1,
            instrumentalness=0.0, liveness=0.1, valence=0.8, tempo=120.0)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_predict_ok():
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["mood_cluster"] < 4
    assert isinstance(body["mood"], str)
    assert len(body["similar_tracks"]) == 5


def test_top_k():
    r = client.post("/predict", json={**GOOD, "top_k": 3})
    assert len(r.json()["similar_tracks"]) == 3


@pytest.mark.parametrize("field,value", [("valence", 1.5), ("energy", -0.1), ("tempo", 0), ("tempo", 400)])
def test_out_of_range_rejected(field, value):
    r = client.post("/predict", json={**GOOD, field: value})
    assert r.status_code == 422


def test_missing_field_rejected():
    bad = {k: v for k, v in GOOD.items() if k != "energy"}
    assert client.post("/predict", json=bad).status_code == 422


def test_similar_tracks_sorted_by_distance():
    d = [t["distance"] for t in client.post("/predict", json=GOOD).json()["similar_tracks"]]
    assert d == sorted(d)


def test_psi_same_distribution_is_small():
    x = np.random.default_rng(0).normal(size=5000)
    y = np.random.default_rng(1).normal(size=5000)
    assert psi(x, y) < 0.05


def test_psi_detects_shift():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x + 1.0) > 0.2


def test_drift_report_flags_shifted_feature():
    r = np.random.default_rng(0)
    ref = pd.DataFrame({"a": r.normal(size=3000), "b": r.normal(size=3000)})
    cur = pd.DataFrame({"a": r.normal(size=3000), "b": r.normal(1.0, 1, size=3000)})
    rep = drift_report(ref, cur, ["a", "b"])
    assert not rep.loc["a", "drift"] and rep.loc["b", "drift"]
