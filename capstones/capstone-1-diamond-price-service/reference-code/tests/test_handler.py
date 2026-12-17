import json

from pricer.handler import handler


def http_api_event(method: str, path: str, body: dict | None = None) -> dict:
    """A minimal API Gateway HTTP API (payload format 2.0) event."""
    return {
        "version": "2.0", "routeKey": "$default", "rawPath": path, "rawQueryString": "",
        "headers": {"content-type": "application/json", "host": "example.execute-api.us-east-1.amazonaws.com"},
        "requestContext": {"http": {"method": method, "path": path, "protocol": "HTTP/1.1", "sourceIp": "1.2.3.4",
                                    "userAgent": "pytest"}, "stage": "$default", "requestId": "test"},
        "body": json.dumps(body) if body is not None else None, "isBase64Encoded": False,
    }


class FakeContext:
    function_name = "pricer"
    aws_request_id = "test-request"


def test_lambda_health():
    resp = handler(http_api_event("GET", "/health"), FakeContext())
    assert resp["statusCode"] == 200
    assert json.loads(resp["body"]) == {"status": "ok"}


def test_lambda_predict(diamond):
    resp = handler(http_api_event("POST", "/predict", diamond), FakeContext())
    assert resp["statusCode"] == 200
    assert json.loads(resp["body"])["price"] > 0
