"""Run actual embeddings, FAISS, reranker and optional Ollama. No fake models."""
import argparse
import tempfile
from dataclasses import replace
from pathlib import Path
from rag.config import Settings,ROOT
from rag.service import RAGService
from rag.types import RetrievalConfig
from rag.models import ModelUnavailable

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--llm",action="store_true",help="Also require actual local LLM generation")
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        service=RAGService(replace(Settings(),data_dir=Path(d)))
        for file in sorted((ROOT/"samples").glob("*.txt")):
            service.add_document(file.name,file.read_bytes())
        for mode in ("semantic","hybrid","reranked"):
            result=service.ask("What is the refund policy?",RetrievalConfig(mode=mode),
                               use_llm=args.llm and mode=="reranked",allow_fallback=False)
            if result["retrieval"]["vector_backend"]!="FAISS IndexFlatIP":
                raise RuntimeError("Actual FAISS backend not available: "+str(result["retrieval"]["vector_backend"]))
            if not result["sources"]:
                raise RuntimeError("No evidence retrieved in "+mode)
            if mode=="reranked" and not any(s["neural"] is not None for s in result["sources"]):
                raise RuntimeError("Actual reranker scores missing")
            if args.llm and mode=="reranked" and result["answer_mode"]!="local_llm":
                raise RuntimeError("No validated local LLM answer: "+str(result["warning"]))
            print(mode, "OK", result["answer_mode"], result["retrieval"]["vector_backend"])

if __name__=="__main__":main()
