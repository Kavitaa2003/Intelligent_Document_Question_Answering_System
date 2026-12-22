"""Small, dependency-free BM25 implementation (inverted postings).

Students can read every step and compare with rank_bm25 or a search engine later.
"""
import math
import re
from collections import Counter, defaultdict

STOP_WORDS=set("a an the is are was were of to in on for from with by and or as at be been being it its this that these those can could would should will what which where when why how who whom do does did have has had me my i you your please tell about give much many any information".split())

def tokens(text: str):
    return [x for x in re.findall(r"[^\W_]+",text.lower(),re.UNICODE) if x not in STOP_WORDS]

class BM25:
    def __init__(self,chunks,k1=1.5,b=0.75):
        self.chunks=chunks
        self.k1=k1;self.b=b
        self.lengths=[];self.postings=defaultdict(list)
        for index,chunk in enumerate(chunks):
            words=tokens(chunk.text)
            self.lengths.append(len(words))
            for term,count in Counter(words).items():
                self.postings[term].append((index,count))
        self.avgdl=sum(self.lengths)/max(len(self.lengths),1) or 1

    def search(self,query,limit):
        scores=defaultdict(float)
        N=len(self.chunks)
        for term in set(tokens(query)):
            posting=self.postings.get(term,[])
            if not posting:
                continue
            idf=math.log1p((N-len(posting)+0.5)/(len(posting)+0.5))
            for index,tf in posting:
                norm=self.k1*(1-self.b+self.b*self.lengths[index]/self.avgdl)
                scores[index]+=idf*(tf*(self.k1+1))/(tf+norm)
        return sorted(scores.items(),key=lambda x:(-x[1],x[0]))[:limit]
