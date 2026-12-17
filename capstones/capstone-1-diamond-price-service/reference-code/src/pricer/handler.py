"""AWS Lambda entry point: Mangum translates API Gateway events into ASGI requests for FastAPI."""
from mangum import Mangum

from pricer.app import app
from pricer.model import get_model

get_model()                     # load during the cold start (init phase), not on the first request
handler = Mangum(app, lifespan="off")
