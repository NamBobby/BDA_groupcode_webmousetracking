"""End-to-end test for Flask Web Demo (/ and /api/analyze)."""
import os
import pytest

from webapp.app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_index_ok(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Website Mouse Tracking by Spark" in resp.data


def test_analyze_linear_bot_events(client):
    events = []
    ts = 0
    for i in range(30):
        u = i / 29.0
        events.append({
            "ts_ms": ts,
            "button": "NoButton",
            "state": "Released" if i == 29 else "Move",
            "x": int(20 + 380 * u),
            "y": int(30 + 250 * u),
            "viewport_w": 440,
            "viewport_h": 320,
        })
        ts += 15

    resp = client.post("/api/analyze", json={"events": events})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["total_events"] == 30
    assert data["num_actions"] == 1
    assert len(data["heatmap_cells"]) > 0
    assert os.path.exists(data["csv_file"])
