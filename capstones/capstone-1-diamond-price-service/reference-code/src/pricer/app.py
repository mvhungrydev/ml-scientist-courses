"""HTTP API for the diamond price model."""
import json
import logging
import sys
import time
import uuid

from fastapi import Depends, FastAPI, Request

from pricer.model import PriceModel, get_model
from pricer.schemas import BatchPrediction, BatchRequest, Diamond, Prediction

logger = logging.getLogger("pricer")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)            # Lambda sends stdout to CloudWatch Logs
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
logger.propagate = False

app = FastAPI(title="Diamond Price Service", version="0.1.0")


def log_event(event: str, **fields) -> None:
    """One JSON object per line: easy to query in CloudWatch Logs Insights."""
    logger.info(json.dumps({"event": event, **fields}, default=str))


@app.middleware("http")
async def request_log(request: Request, call_next):
    request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    start = time.perf_counter()
    response = await call_next(request)
    log_event("request", request_id=request_id, method=request.method, path=request.url.path,
              status=response.status_code, latency_ms=round((time.perf_counter() - start) * 1000, 2))
    response.headers["x-request-id"] = request_id
    return response


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/model-info")
def model_info(model: PriceModel = Depends(get_model)) -> dict:
    meta = model.metadata
    return {"model_version": meta["model_version"], "trained_at": meta["trained_at"],
            "metrics": meta["metrics"], "features": meta["features"]}


@app.post("/predict", response_model=Prediction)
def predict(diamond: Diamond, model: PriceModel = Depends(get_model)) -> Prediction:
    features = diamond.model_dump()
    price = model.predict([features])[0]
    log_event("prediction", model_version=model.version, features=features, price=price)
    return Prediction(price=price, model_version=model.version)


@app.post("/predict/batch", response_model=BatchPrediction)
def predict_batch(batch: BatchRequest, model: PriceModel = Depends(get_model)) -> BatchPrediction:
    rows = [d.model_dump() for d in batch.diamonds]
    prices = model.predict(rows)
    for features, price in zip(rows, prices):
        log_event("prediction", model_version=model.version, features=features, price=price)
    return BatchPrediction(prices=prices, model_version=model.version)
