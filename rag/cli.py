"""Offline terminal interface, independent of Streamlit or a running API."""
import argparse
import json
from pathlib import Path
from .service import RAGService
from .types import RetrievalConfig

def main():
    parser=argparse.ArgumentParser(description="Local document QA (no web UI required)")
    cmd=parser.add_subparsers(dest="action",required=True)
    add=cmd.add_parser("add");add.add_argument("file",type=Path);add.add_argument("--ocr",action="store_true")
    cmd.add_parser("list")
    remove=cmd.add_parser("delete");remove.add_argument("id")
    ask=cmd.add_parser("ask");ask.add_argument("question")
    ask.add_argument("--mode",choices=["keyword","semantic","hybrid","reranked"],default="keyword")
    ask.add_argument("--llm",action="store_true")
    ask.add_argument("--strict",action="store_true",help="Do not fall back to keyword retrieval")
    args=parser.parse_args()
    service=RAGService()
    if args.action=="add":result=service.add_document(args.file.name,args.file.read_bytes(),args.ocr)
    elif args.action=="list":result=service.documents()
    elif args.action=="delete":service.delete_document(args.id);result={"ok":True}
    else:result=service.ask(args.question,RetrievalConfig(mode=args.mode),use_llm=args.llm,allow_fallback=not args.strict)
    print(json.dumps(result,ensure_ascii=True,indent=2))

if __name__=="__main__":main()
