"""Orchestrate ingestion, scope, cached index, retrieval and generation."""
import shutil
import threading
import time
from .config import Settings
from .store import Corpus
from .ingestion import load_document
from .chunking import chunk_documents
from .types import RetrievalConfig
from .retrieval import Retriever
from .generation import generate
from .models import ModelUnavailable

class RAGService:
    def __init__(self,settings=None,encoder=None,reranker=None,use_faiss=True):
        self.settings=settings or Settings()
        self.corpus=Corpus(self.settings.data_dir)
        self.encoder=encoder;self.reranker=reranker;self.use_faiss=use_faiss
        self.lock=threading.RLock()
        self._retriever=None;self._key=None

    def _invalidate(self):
        self._retriever=None;self._key=None
        # Cached vectors include deleted document content; remove on library changes.
        shutil.rmtree(self.settings.cache_dir,ignore_errors=True)

    def add_document(self,name,raw,ocr=False):
        document=load_document(name,raw,ocr,self.settings.tesseract_cmd)
        with self.lock:
            self.corpus.add(document)
            self._invalidate()
        return self.public(document)

    def delete_document(self,document_id):
        with self.lock:
            self.corpus.remove(document_id)
            self._invalidate()

    @staticmethod
    def public(d):
        return {"id":d.id,"filename":d.filename,"size":d.size,"sections":len(d.units),
                "characters":sum(len(u.text) for u in d.units)}

    def documents(self):
        with self.lock:
            return [self.public(d) for d in self.corpus.scoped()]

    def preview(self,document_id):
        with self.lock:
            d=self.corpus.documents[document_id]
            return [{"location":u.location,"text":u.text} for u in d.units]

    def search(self,question,config,ids=None,allow_fallback=True):
        with self.lock:
            documents=self.corpus.scoped(ids)
            if not documents:
                raise ValueError("Upload a document first.")
            key=(tuple(d.id for d in documents),config.strategy,config.chunk_size,config.overlap)
            if self._key!=key:
                chunks=chunk_documents(documents,config)
                self._retriever=Retriever(chunks,self.settings,self.encoder,self.reranker,self.use_faiss)
                self._key=key
            try:
                hits,meta=self._retriever.search(question,config)
                meta["warning"]=None
            except ModelUnavailable as exc:
                if not allow_fallback or config.mode=="keyword":
                    raise
                from dataclasses import replace
                hits,meta=self._retriever.search(question,replace(config,mode="keyword"))
                meta["warning"]=str(exc)+" Keyword fallback used."
            meta["requested_mode"]=config.mode
            meta["chunks"]=len(self._retriever.chunks)
            return hits,meta

    def ask(self,question,config,ids=None,use_llm=False,allow_fallback=True):
        question=question.strip()
        if not 3<=len(question)<=1000:
            raise ValueError("Question must contain 3–1000 characters.")
        start=time.perf_counter()
        hits,meta=self.search(question,config,ids,allow_fallback)
        retrieval_ms=round((time.perf_counter()-start)*1000,2)
        # Limit generation context to 5 chunks and 6000 characters; keep citations stable.
        evidence=[];total=0
        for hit in hits:
            if len(evidence)>=5 or total+len(hit.chunk.text)>6000:break
            evidence.append(hit);total+=len(hit.chunk.text)
        generation_start=time.perf_counter()
        answer=generate(question,evidence,self.settings,use_llm)
        return {**answer,"retrieval":meta,"sources":[hit.public(i) for i,hit in enumerate(evidence,1)],
                "retrieval_ms":retrieval_ms,"generation_ms":round((time.perf_counter()-generation_start)*1000,2),
                "total_ms":round((time.perf_counter()-start)*1000,2)}
