"""Lazy local ML model adapters. The dependency-free keyword mode never loads them."""
from functools import lru_cache
from pathlib import Path
import hashlib
import importlib
import json
import os
from tempfile import NamedTemporaryFile
import numpy as np

class ModelUnavailable(RuntimeError):
    pass

@lru_cache(maxsize=2)
def _embedding_model(name,device,offline):
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(name,device=device,local_files_only=offline,trust_remote_code=False)
    except Exception as exc:
        raise ModelUnavailable("Unable to load Sentence Transformer. Install AI requirements and download model weights.") from exc

@lru_cache(maxsize=2)
def _cross_encoder(name,device,offline):
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(name,device=device,max_length=512,local_files_only=offline,trust_remote_code=False)
    except Exception as exc:
        raise ModelUnavailable("Unable to load neural reranker. Install AI requirements and download model weights.") from exc

class SemanticModel:
    def __init__(self,settings):
        self.settings=settings
        self.identity=settings.embedding_model

    def encode(self,texts):
        model=_embedding_model(self.settings.embedding_model,self.settings.device,self.settings.offline_models)
        try:
            return np.asarray(model.encode(list(texts),batch_size=16,normalize_embeddings=True,
                                           show_progress_bar=False,convert_to_numpy=True),dtype=np.float32)
        except Exception as exc:
            raise ModelUnavailable("Embedding inference failed.") from exc

class NeuralReranker:
    def __init__(self,settings):
        self.settings=settings

    def score(self,question,texts):
        model=_cross_encoder(self.settings.reranker_model,self.settings.device,self.settings.offline_models)
        try:
            values=np.asarray(model.predict([(question,text) for text in texts],
                                            batch_size=8,show_progress_bar=False),dtype=float).reshape(-1)
            if len(values)!=len(texts) or not np.isfinite(values).all():
                raise ValueError("invalid reranker scores")
            return values.tolist()
        except Exception as exc:
            raise ModelUnavailable("Cross-encoder inference failed.") from exc

def unit_vectors(values):
    a=np.asarray(values,dtype=np.float32)
    if a.ndim!=2 or not a.shape[0] or not a.shape[1] or not np.isfinite(a).all():
        raise ModelUnavailable("Embedding model returned an invalid matrix.")
    norms=np.linalg.norm(a,axis=1,keepdims=True)
    if np.any(norms<=1e-12):
        raise ModelUnavailable("Embedding model returned a zero vector.")
    return np.ascontiguousarray(a/norms,dtype=np.float32)

def valid_faiss_hits(scores,indices,count,threshold):
    """Fix V1's -1 padding bug: accept only indices within the real chunk list."""
    return [(int(i),float(s)) for s,i in zip(scores,indices) if 0<=int(i)<count and np.isfinite(s) and float(s)>=threshold]

class VectorIndex:
    def __init__(self, chunks, encoder, cache_dir: Path, use_faiss=True):
        self.chunks=chunks; self.encoder=encoder
        if not chunks:
            raise ValueError("No chunks to index.")
        identity=json.dumps({"model":encoder.identity,"scheme":"normalized-cosine-v1","chunks":[x.id for x in chunks]},sort_keys=True)
        self.cache_key=hashlib.sha256(identity.encode()).hexdigest()
        cache_dir.mkdir(parents=True,exist_ok=True)
        self.vector_file=cache_dir/(self.cache_key+".npy")
        self.index_file=cache_dir/(self.cache_key+".faiss")
        self.cache_hit=False
        try:
            matrix=np.load(self.vector_file,allow_pickle=False)
            if len(matrix)!=len(chunks):
                raise ValueError("cache length mismatch")
            self.matrix=unit_vectors(matrix);self.cache_hit=True
        except (OSError,ValueError,ModelUnavailable):
            self.matrix=unit_vectors(encoder.encode([x.text for x in chunks]))
            if len(self.matrix)!=len(chunks):
                raise ModelUnavailable("Embedding count does not match chunks.")
            with NamedTemporaryFile(dir=cache_dir,delete=False,suffix=".npy") as f:
                name=Path(f.name)
                np.save(f,self.matrix,allow_pickle=False)
            try:
                os.replace(name,self.vector_file)
            finally:
                name.unlink(missing_ok=True)
        self.backend="numpy exact cosine"
        self.index=None
        if use_faiss:
            try:
                faiss=importlib.import_module("faiss")
            except (ImportError,OSError):
                faiss=None
            if faiss is not None:
                # Rebuild cheap flat index from verified shape-checked vectors; never deserialize
                # arbitrary uploaded native FAISS binary. Write a local artifact for inspection.
                self.index=faiss.IndexFlatIP(self.matrix.shape[1])
                self.index.add(self.matrix)
                with NamedTemporaryFile(dir=cache_dir,delete=False,suffix=".faiss") as f:
                    name=Path(f.name)
                try:
                    faiss.write_index(self.index,str(name))
                    os.replace(name,self.index_file)
                finally:
                    name.unlink(missing_ok=True)
                self.backend="FAISS IndexFlatIP"

    def search(self,question,limit,threshold):
        query=unit_vectors(self.encoder.encode([question]))
        if query.shape!=(1,self.matrix.shape[1]):
            raise ModelUnavailable("Query embedding dimension differs from cached vectors.")
        limit=min(limit,len(self.chunks))
        if self.index is not None:
            scores,indices=self.index.search(query,limit)
            return valid_faiss_hits(scores[0],indices[0],len(self.chunks),threshold)
        # Exact fallback: same normalized dot-product calculation, no fake embedding model.
        scores=self.matrix @ query[0]
        order=np.argsort(-scores,kind="stable")[:limit]
        return [(int(i),float(scores[i])) for i in order if scores[i]>=threshold]
