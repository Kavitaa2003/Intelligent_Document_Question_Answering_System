"""Retrieval modes: BM25, semantic, reciprocal rank fusion, neural reranking."""
from .lexical import BM25
from .models import VectorIndex, SemanticModel, NeuralReranker, ModelUnavailable
from .types import Hit

def reciprocal_rank_fusion(*ranked_lists,k=60):
    scores={}
    for ranks in ranked_lists:
        for rank, (index,_) in enumerate(ranks,1):
            scores[index]=scores.get(index,0.0)+1/(k+rank)
    return sorted(scores.items(),key=lambda row:(-row[1],row[0]))

class Retriever:
    def __init__(self,chunks,settings,encoder=None,reranker=None,use_faiss=True):
        self.chunks=chunks
        self.settings=settings
        self.keyword=BM25(chunks)
        self.encoder=encoder or SemanticModel(settings)
        self.reranker=reranker or NeuralReranker(settings)
        self.use_faiss=use_faiss
        self.vector=None

    def search(self,question,config):
        if not self.chunks:
            return [],{"mode":config.mode,"vector_backend":None,"cache_hit":None}
        keyword=self.keyword.search(question,config.candidates) if config.mode!="semantic" else []
        semantic=[]
        if config.mode!="keyword":
            if self.vector is None:
                self.vector=VectorIndex(self.chunks,self.encoder,self.settings.cache_dir,self.use_faiss)
            semantic=self.vector.search(question,config.candidates,config.min_cosine)
        bm25=dict(keyword);cosine=dict(semantic)
        if config.mode=="keyword":
            ranked=keyword
        elif config.mode=="semantic":
            ranked=semantic
        else:
            ranked=reciprocal_rank_fusion(keyword,semantic)
        # RRF may yield up to 2*candidates; rerank only the best requested pool.
        ranked=ranked[:config.candidates]
        neural={}
        if config.mode=="reranked" and ranked:
            values=self.reranker.score(question,[self.chunks[i].text for i,_ in ranked])
            if len(values)!=len(ranked):
                raise ModelUnavailable("Reranking count mismatch.")
            neural={i:float(s) for (i,_),s in zip(ranked,values)}
            ranked=sorted(neural.items(),key=lambda x:(-x[1],x[0]))
        hits=[Hit(self.chunks[i],float(score),bm25.get(i),cosine.get(i),neural.get(i))
              for i,score in ranked[:config.top_k]]
        return hits,{"mode":config.mode,"vector_backend":self.vector.backend if self.vector and config.mode!="keyword" else None,
                     "cache_hit":self.vector.cache_hit if self.vector and config.mode!="keyword" else None}
