"""Local FastAPI service. Single-user, intentionally loopback-only."""
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit
import json
from dataclasses import asdict
from fastapi import FastAPI, HTTPException, UploadFile, File, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Literal
from starlette.middleware.trustedhost import TrustedHostMiddleware
from .config import Settings, MAX_BYTES, ROOT
from .service import RAGService
from .types import RetrievalConfig
from .generation import model_status
from .models import ModelUnavailable

class AskRequest(BaseModel):
    question: str = Field(min_length=3,max_length=1000)
    document_ids: list[str] = Field(default_factory=list,max_length=40)
    mode: Literal["keyword","semantic","hybrid","reranked"] = "keyword"
    strategy: Literal["fixed","recursive"] = "recursive"
    chunk_size: int = Field(default=800,ge=200,le=1800)
    overlap: int = Field(default=150,ge=0,le=899)
    top_k: int = Field(default=4,ge=1,le=10)
    candidates: int = Field(default=15,ge=1,le=50)
    min_cosine: float = Field(default=0.35,ge=-1,le=1)
    use_llm: bool = False
    allow_fallback: bool = True

def create_app(service=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.service=service or RAGService()
        yield

    app=FastAPI(title="Intelligent Document QA — Hybrid RAG",version="2.0.0",lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=["127.0.0.1","localhost","testserver"])

    @app.middleware("http")
    async def local_only(request:Request,call_next):
        if request.method in {"POST","DELETE","PUT","PATCH"}:
            origin=request.headers.get("origin")
            if request.headers.get("sec-fetch-site")=="cross-site" or (origin and (urlsplit(origin).netloc!=request.headers.get("host") or urlsplit(origin).scheme!=request.url.scheme)):
                return JSONResponse({"detail":"Cross-origin changes are disabled."},status_code=403)
        response=await call_next(request)
        response.headers["Cache-Control"]="no-store"
        response.headers["X-Content-Type-Options"]="nosniff"
        return response

    @app.exception_handler(ValueError)
    async def invalid(request,exc):
        return JSONResponse({"detail":str(exc)},status_code=422)

    @app.exception_handler(KeyError)
    async def not_found(request,exc):
        return JSONResponse({"detail":"Document not found."},status_code=404)

    @app.exception_handler(ModelUnavailable)
    async def model_missing(request,exc):
        return JSONResponse({"detail":str(exc)},status_code=503)

    @app.get("/")
    def home():
        return {"application":"Intelligent Document QA","api_docs":"/docs","frontend":"Run streamlit run app.py","local_only":True}

    @app.get("/health")
    def health():
        return {"status":"ok","version":"2.0.0"}

    @app.get("/documents")
    def documents(request:Request):
        return request.app.state.service.documents()

    @app.post("/documents",status_code=201)
    def upload(request:Request,file:UploadFile=File(...),ocr:bool=Query(False)):
        try:
            data=file.file.read(MAX_BYTES+1)
        finally:
            file.file.close()
        if len(data)>MAX_BYTES:raise HTTPException(413,"File exceeds 20 MB.")
        return request.app.state.service.add_document(file.filename or "",data,ocr)

    @app.get("/documents/{document_id}")
    def preview(request:Request,document_id:str):
        return request.app.state.service.preview(document_id)

    @app.delete("/documents/{document_id}")
    def remove(request:Request,document_id:str):
        request.app.state.service.delete_document(document_id)
        return {"ok":True}

    @app.post("/ask")
    def ask(request:Request,body:AskRequest):
        config=RetrievalConfig(**body.model_dump(exclude={"question","document_ids","use_llm","allow_fallback"}))
        return request.app.state.service.ask(body.question,config,body.document_ids,body.use_llm,body.allow_fallback)

    @app.get("/models")
    def models(request:Request):
        settings=request.app.state.service.settings
        return {**model_status(settings),"embedding_model":settings.embedding_model,"reranker_model":settings.reranker_model}

    @app.get("/evaluation")
    def evaluation():
        path=ROOT/"results"/"benchmark.json"
        if not path.is_file():
            return {"status":"not_run","instructions":"python -m rag.evaluation --modes keyword"}
        report=json.loads(path.read_text(encoding="utf-8"))
        return {**report,"variants":[{k:v for k,v in variant.items() if k!="questions"} for variant in report["variants"]]}
    return app

app=create_app()
