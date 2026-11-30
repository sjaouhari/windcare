"""Tests d'integration de l'API (ignores si aucun run n'a encore ete calcule)."""
import os

import pytest

from windcare.config import Paths

RUN = os.environ.get("WINDCARE_RUN", "main")
pytestmark = pytest.mark.skipif(not (Paths().run_dir(RUN) / "care_summary.csv").exists(),
                                reason=f"run '{RUN}' non calcule")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    return TestClient(app)


def test_health_and_models(client):
    assert client.get("/api/health").json()["status"] == "ok"
    m = client.get("/api/models").json()
    assert m["default"] in [x["model"] for x in m["models"]]


def test_timeline_sensors_and_pdf(client):
    evs = client.get("/api/events").json()["events"]
    eid = next(e["event_id"] for e in evs if e.get("detected") is not None)
    tl = client.get(f"/api/events/{eid}/timeline").json()
    s = tl["series"]
    assert len(s["ts"]) == len(s["score"]) == len(s["criticality"]) > 0
    sens = client.get(f"/api/events/{eid}/sensors").json()
    assert 0 < sum(x["share"] for x in sens["sensors"]) <= 1.0001
    pdf = client.get(f"/api/events/{eid}/report.pdf")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"


def test_import_roundtrip_matches_batch(client):
    """Le fichier d'exemple reimporte doit donner la meme premiere alerte que le calcul en lot."""
    csv = client.get("/api/events/34/sample.csv").content
    res = client.post("/api/events/34/score?model=lgbm", files={"file": ("t.csv", csv, "text/csv")})
    assert res.status_code == 200
    tl = client.get("/api/events/34/timeline?model=lgbm").json()
    got, ref = res.json()["first_alarm"], tl["first_alarm"]
    assert (got is None) == (ref is None)
    if ref:
        assert got["ts"] == ref["ts"]


def test_import_rejects_incomplete_file(client):
    bad = b"time_stamp;sensor_1\n2023-01-01 00:00:00;1\n"
    res = client.post("/api/events/34/score?model=lgbm", files={"file": ("t.csv", bad, "text/csv")})
    assert res.status_code == 422
