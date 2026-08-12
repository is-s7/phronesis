"""FastAPI entrypoint: classifies a prompt, dispatches it, logs the result."""
import logging
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app import api_clients, database, ml_engine

STATIC_DIR = Path(__file__).parent / "static"

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="LLM Cost Router")
db_conn = database.init_db()


class RouteRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)


class RouteResponse(BaseModel):
    route_chosen: int
    model_used: str
    response: str
    latency_ms: float


@app.post("/route", response_model=RouteResponse)
async def route_prompt(request: RouteRequest) -> RouteResponse:
    start = time.perf_counter()

    route_choice = ml_engine.classify(request.prompt)
    model_used, llm_response, input_tokens, output_tokens = await api_clients.call_llm(request.prompt, route_choice, db_conn)

    latency_ms = (time.perf_counter() - start) * 1000

    database.log_request(db_conn, request.prompt, route_choice, model_used, latency_ms, input_tokens, output_tokens)
    logger.info(f"Routed prompt to class {route_choice} ({model_used}) in {latency_ms:.1f}ms")

    return RouteResponse(
        route_chosen=route_choice,
        model_used=model_used,
        response=llm_response,
        latency_ms=latency_ms,
    )


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return (STATIC_DIR / "index.html").read_text()
