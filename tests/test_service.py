import json
import urllib.request
import urllib.error

BASE = "http://127.0.0.1:8000"

def request(path, data=None):
    headers = {"Content-Type": "application/json"}
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(BASE + path, data=body, headers=headers)
    try:
        with urllib.request.urlopen(req) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()

def test_health():
    status, body = request("/health")
    assert status == 200
    assert json.loads(body)["status"] == "healthy"

def test_valid_window():
    status, body = request("/score", {"window": [[0, 0, 0, 0]] * 32})
    assert status == 200
    result = json.loads(body)
    assert "anomaly_score" in result
    assert "threshold" in result
    assert isinstance(result["is_anomaly"], bool)

def test_invalid_window_returns_422():
    status, _ = request("/score", {"window": [[1, 2, 3, 4]]})
    assert status == 422

def test_prometheus_metrics():
    status, body = request("/metrics")
    assert status == 200
    assert "anomaly_requests_total" in body
