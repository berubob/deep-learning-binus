"""Run from the project root:  uvicorn app.server:app --port 8000
Optional: MODEL_DIR=models/court-summarizer (default)."""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.summarizer import Summarizer

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "models" / "court-summarizer"))
METRICS = ROOT / "outputs" / "metrics.json"
state = {}


@asynccontextmanager
async def lifespan(_):
    state["model"] = Summarizer(str(MODEL_DIR))  # loaded once at startup
    yield


app = FastAPI(title="Court Verdict Generator", lifespan=lifespan)


class SummarizeRequest(BaseModel):
    text: str = Field(min_length=50, max_length=2_000_000)
    num_beams: int = Field(4, ge=1, le=8)
    max_new_tokens: int = Field(1024, ge=32, le=2048)


@app.get("/api/health")
def health():
    return {"status": "ok", "device": state["model"].device}


@app.get("/api/metrics")
def metrics():
    if not METRICS.exists():
        raise HTTPException(404, "metrics.json not found - run the notebook first")
    def clean(o):  # older metrics.json files may contain NaN, which is not valid JSON
        if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list): return [clean(v) for v in o]
        return None if isinstance(o, float) and o != o else o
    return clean(json.loads(METRICS.read_text(encoding="utf-8")))


@app.post("/api/summarize")
def summarize(req: SummarizeRequest):  # sync def -> runs in a worker thread, doesn't block the loop
    return state["model"].summarize(req.text, req.num_beams, req.max_new_tokens)


app.mount("/", StaticFiles(directory=ROOT / "app" / "static", html=True), name="static")