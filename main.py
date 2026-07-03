import config

import time
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_pipeline import RAGPipeline


pipeline: Optional[RAGPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    if not Path(config.INDEX_DIR).exists():
        raise RuntimeError("Index not found. Run 'python ingest.py' first.")
    pipeline = RAGPipeline()
    print(f"Pipeline loaded: {pipeline.get_stats()['total_documents']:,} documents")
    yield
    pipeline = None


app = FastAPI(
    title="Python Q&A Bot",
    description="RAG-powered Python programming assistant using Stack Overflow data",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, description="Python-related question")
    session_id: str = Field(default="default", description="Session ID for conversation memory")


class SourceInfo(BaseModel):
    title: str
    tags: str
    answer_score: int
    relevance_score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceInfo]
    session_id: str
    response_time_ms: float


class HealthResponse(BaseModel):
    status: str
    total_documents: int
    embedding_model: str
    llm_model: str
    active_sessions: int


@app.get("/health", response_model=HealthResponse)
async def health_check():
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    stats = pipeline.get_stats()
    return HealthResponse(status="healthy", **stats)


@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    start = time.time()

    try:
        result = pipeline.ask(request.question, request.session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")

    elapsed_ms = round((time.time() - start) * 1000, 2)

    return AskResponse(
        answer=result["answer"],
        sources=[SourceInfo(**s) for s in result["sources"]],
        session_id=result["session_id"],
        response_time_ms=elapsed_ms,
    )


@app.post("/reset")
async def reset_session(session_id: str = "default"):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    pipeline.reset_session(session_id)
    return {"message": f"Session '{session_id}' reset", "status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)