from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import time
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from shared.config import settings

app = FastAPI(
    title="Multi-Agent AI Pipeline — Orchestrator",
    description=(
        "Coordinates the Researcher, Summarizer, and Content Generator agents "
        "to produce publication-ready content from any topic."
    ),
    version="1.0.0",
)


class PipelineRequest(BaseModel):
    topic: str = Field(..., min_length=3, description="Topic to research and write about")
    content_format: Literal["blog", "report", "social"] = "blog"
    summary_style: Literal["bullets", "narrative", "technical"] = "bullets"
    language: str = "en"
    engine: Literal["crewai", "langgraph"] = Field(
        "crewai",
        description="Orchestration engine: 'crewai' (default) or 'langgraph' (stateful)"
    )


class PipelineResponse(BaseModel):
    topic: str
    engine: str
    provider: str
    model: str
    elapsed_seconds: float
    research: str
    summary: str
    content: str


class StatusResponse(BaseModel):
    status: str
    provider: str
    model: str
    agents: list[str]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "agent": "orchestrator",
        "provider": settings.LLM_PROVIDER,
        "model": settings.get_model(),
    }


@app.get("/pipeline/status", response_model=StatusResponse)
def status():
    return StatusResponse(
        status="ready",
        provider=settings.LLM_PROVIDER,
        model=settings.get_model(),
        agents=["researcher", "summarizer", "content-generator"],
    )


@app.post("/pipeline/run", response_model=PipelineResponse)
def run_pipeline(req: PipelineRequest):
    if not req.topic.strip():
        raise HTTPException(status_code=422, detail="topic cannot be empty")

    start = time.time()

    try:
        if req.engine == "langgraph":
            from .graph import run_pipeline_graph
            result = run_pipeline_graph(
                topic=req.topic,
                content_format=req.content_format,
                summary_style=req.summary_style,
                language=req.language,
            )
        else:
            from .crew import run_pipeline_crewai
            result = run_pipeline_crewai(
                topic=req.topic,
                content_format=req.content_format,
                summary_style=req.summary_style,
                language=req.language,
            )

        elapsed = round(time.time() - start, 2)

        return PipelineResponse(
            topic=req.topic,
            engine=req.engine,
            provider=settings.LLM_PROVIDER,
            model=settings.get_model(),
            elapsed_seconds=elapsed,
            research=result.get("research", ""),
            summary=result.get("summary", ""),
            content=result.get("content", ""),
        )

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
