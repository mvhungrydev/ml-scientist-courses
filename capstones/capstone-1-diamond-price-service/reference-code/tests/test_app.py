def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_model_info(client):
    body = client.get("/model-info").json()
    assert body["metrics"]["mape_pct"] < 10
    assert "carat" in body["features"]


def test_predict_returns_plausible_price(client, diamond):
    r = client.post("/predict", json=diamond)
    assert r.status_code == 200
    body = r.json()
    assert 1_000 < body["price"] < 5_000          # a 0.7 ct Ideal G VS2 sells for roughly $2,000–3,500
    assert body["model_version"]
    assert "x-request-id" in r.headers


def test_bigger_diamond_costs_more(client, diamond):
    small = client.post("/predict", json=diamond).json()["price"]
    big = client.post("/predict", json={**diamond, "carat": 1.5, "x": 7.3, "y": 7.35, "z": 4.5}).json()["price"]
    assert big > 2 * small


def test_rejects_invalid_input(client, diamond):
    assert client.post("/predict", json={**diamond, "carat": -1}).status_code == 422
    assert client.post("/predict", json={**diamond, "cut": "Amazing"}).status_code == 422
    assert client.post("/predict", json={**diamond, "colour": "G"}).status_code == 422   # unknown field
    missing = {k: v for k, v in diamond.items() if k != "clarity"}
    assert client.post("/predict", json=missing).status_code == 422


def test_batch_matches_single(client, diamond):
    single = client.post("/predict", json=diamond).json()["price"]
    batch = client.post("/predict/batch", json={"diamonds": [diamond, diamond]}).json()
    assert batch["prices"] == [single, single]


def test_batch_limits(client, diamond):
    assert client.post("/predict/batch", json={"diamonds": []}).status_code == 422
    assert client.post("/predict/batch", json={"diamonds": [diamond] * 1001}).status_code == 422
