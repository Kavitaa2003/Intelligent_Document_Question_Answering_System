"""Unit and integration tests. ML adapter tests use deterministic injected doubles."""
import io
import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
from docx import Document as WordDocument
from PIL import Image,ImageDraw,ImageFont
from pypdf import PdfWriter
from rag.config import Settings
from rag.types import RetrievalConfig,Document,Unit,Chunk,Hit
from rag.ingestion import load_document,DocumentError
from rag.chunking import chunk_documents
from rag.lexical import BM25
from rag.models import VectorIndex,valid_faiss_hits,ModelUnavailable,unit_vectors
from rag.retrieval import reciprocal_rank_fusion,Retriever
from rag.generation import generate,NO_EVIDENCE,cited_ids
from rag.evaluation import retrieval_metrics,key_coverage,judge_faithfulness,validate_dataset
from rag.service import RAGService
from rag.api import create_app

ROOT=Path(__file__).resolve().parents[1]

class FakeEncoder:
    """Only test ranking logic, never sold as a real embedding model."""
    identity="test-double-encoder-v1"
    def __init__(self):self.calls=[]
    def encode(self,texts):
        self.calls.append(list(texts))
        return np.asarray([[1.,0.,0.] if any(w in t.lower() for w in ("refund","money","return")) else [0.,1.,0.] if "leave" in t.lower() else [0.,0.,1.] for t in texts],dtype=np.float32)

class FakeReranker:
    def score(self,question,texts):
        return [10. if "refund" in text.lower() else .1 for text in texts]

def chunks():
    return [Chunk("a","a","refund.txt","Lines 1-1",0,42,"Refunds are available for 30 calendar days."),
            Chunk("b","b","leave.txt","Lines 1-1",0,31,"Employees receive 18 leave days."),
            Chunk("c","c","other.txt","Lines 1-1",0,17,"Warranty details.")]

class CoreTests(unittest.TestCase):
    def test_fixed_chunk_size_and_overlap(self):
        doc=Document("a","example.pdf",(Unit("Page 1","x"*1200),Unit("Page 2","y"*200)),1400)
        config=RetrievalConfig(strategy="fixed",chunk_size=500,overlap=100)
        results=chunk_documents([doc],config)
        self.assertEqual([c.start for c in results[:3]],[0,400,800])
        self.assertEqual([c.location for c in results],["Page 1","Page 1","Page 1","Page 2"])
        self.assertTrue(all(len(c.text)<=500 for c in results))
    def test_boundary_split_and_stable_ids(self):
        d=Document("d","x.txt",(Unit("Lines 1-1","This sentence is meaningful. "*170),),4000)
        c=RetrievalConfig(chunk_size=500,overlap=100)
        first=chunk_documents([d],c);second=chunk_documents([d],c)
        self.assertEqual(first,second)
        self.assertTrue(first[0].text.endswith("."))
    def test_reject_bad_config(self):
        with self.assertRaises(ValueError):RetrievalConfig(chunk_size=200,overlap=100)
        with self.assertRaises(ValueError):RetrievalConfig(top_k=10,candidates=3)
    def test_lexical_rank(self):
        result=BM25(chunks()).search("refunds available",3)
        self.assertEqual(result[0][0],0)
        self.assertEqual(BM25(chunks()).search("plutonium",3),[])
    def test_rrf_merges_and_orders(self):
        rank=reciprocal_rank_fusion([(0,50),(1,10)],[(1,.9),(2,.8)])
        self.assertEqual(rank[0][0],1)
    def test_faiss_padding_fix(self):
        self.assertEqual(valid_faiss_hits([.8,.7,.6],[0,-1,5],2,.3),[(0,.8)])
    def test_cosine_normalization(self):
        self.assertTrue(np.allclose(unit_vectors([[2.,0.],[0.,3.]]),[[1.,0.],[0.,1.]]))
        with self.assertRaises(ModelUnavailable):unit_vectors([[0.,0.]])
    def test_vector_cache_and_exact_numpy(self):
        with tempfile.TemporaryDirectory() as d:
            a=FakeEncoder();v=VectorIndex(chunks(),a,Path(d),False)
            self.assertEqual(v.search("money back",10,.35)[0][0],0)
            self.assertEqual(v.search("money back",10,1.0),[(0,1.0)])
            b=FakeEncoder();loaded=VectorIndex(chunks(),b,Path(d),False)
            self.assertTrue(loaded.cache_hit);self.assertEqual(b.calls,[])
            self.assertEqual(loaded.search("leave",3,.35)[0][0],1)
    def test_semantic_and_hybrid_ranking_doubles(self):
        with tempfile.TemporaryDirectory() as d:
            settings=replace(Settings(),data_dir=Path(d))
            r=Retriever(chunks(),settings,FakeEncoder(),FakeReranker(),False)
            h,m=r.search("money back",RetrievalConfig(mode="semantic"))
            self.assertEqual(h[0].chunk.id,"a")
            h,m=r.search("refund",RetrievalConfig(mode="hybrid"))
            self.assertEqual(h[0].chunk.id,"a")
            h,m=r.search("refund",RetrievalConfig(mode="reranked"))
            self.assertEqual(h[0].neural,10)
            self.assertEqual(m["vector_backend"],"numpy exact cosine")
    def test_valid_citations_and_fallback(self):
        h=[Hit(chunks()[0],.5)]
        self.assertEqual(cited_ids("Answer [1]",1),[1]);self.assertEqual(cited_ids("Answer [99]",1),[])
        good=generate("refunds",h,Settings(),True,chat=lambda *a,**k:"30 days [1]")
        self.assertEqual(good["answer_mode"],"local_llm")
        bad=generate("refunds",h,Settings(),True,chat=lambda *a,**k:"wrong [9]")
        self.assertEqual(bad["answer_mode"],"extractive")
        self.assertIn("[1]",bad["answer"])
        self.assertEqual(generate("plutonium",[],Settings())["answer"],NO_EVIDENCE)
    def test_citation_no_evidence(self):
        self.assertEqual(generate("refunds",[Hit(chunks()[0],1)],Settings(),True,chat=lambda *a,**k:NO_EVIDENCE)["answer_mode"],"no_evidence")
    def test_metrics_and_dedup(self):
        metrics=retrieval_metrics(["a","a","c","b"],["a","b"],3)
        self.assertAlmostEqual(metrics["precision"],2/3);self.assertEqual(metrics["recall"],1);self.assertEqual(metrics["mrr"],1)
        self.assertEqual(retrieval_metrics(["x","b"],["b"],3)["mrr"],.5)
        self.assertIsNone(retrieval_metrics(["a"],[],3)["recall"])
        self.assertEqual(key_coverage("Refund period is 30 days.",["30 days"]),1.0)
        self.assertEqual(key_coverage("Refund period is 130 days.",["30 days"]),0.0)
    def test_judge_does_not_invent_scores(self):
        src=[{"rank":1,"excerpt":"Refunds are 30 days."}]
        response='{"claims":[{"claim":"30 days","supported":true},{"claim":"Free shipping","supported":false}]}'
        self.assertEqual(judge_faithfulness("30 days. Free shipping.",src,Settings(),chat=lambda *a,**k:response),.5)
        self.assertIsNone(judge_faithfulness("text",src,Settings(),chat=lambda *a,**k:"invalid"))
    def test_dataset(self):
        data=json.loads((ROOT/"datasets/questions.json").read_text())
        validate_dataset(data);self.assertEqual(len(data),50);self.assertEqual(sum(not q["evidence"] for q in data),10)

class DocumentTests(unittest.TestCase):
    def test_txt_and_locations(self):
        d=load_document("policy.txt",b"Refunds within 30 days.\nKeep invoice.")
        self.assertEqual(d.units[0].location,"Lines 1-2")
    def test_docx(self):
        d=WordDocument();d.add_paragraph("Suppliers must submit valid GST.");b=io.BytesIO();d.save(b)
        result=load_document("example.docx",b.getvalue());self.assertEqual(result.units[0].location,"Paragraph 1")
    def test_pdf_with_real_text(self):
        from reportlab.pdfgen.canvas import Canvas
        stream=io.BytesIO();c=Canvas(stream);c.drawString(100,750,"Refunds may be requested within 30 calendar days.");c.showPage();c.drawString(100,750,"Travel claims within 15 calendar days.");c.save()
        d=load_document("policy.pdf",stream.getvalue());self.assertEqual([u.location for u in d.units],["Page 1","Page 2"]);self.assertIn("15 calendar days",d.units[1].text)
    @unittest.skipUnless(shutil.which("tesseract"),"Tesseract executable not installed")
    def test_real_ocr(self):
        im=Image.new("RGB",(1200,420),"white");draw=ImageDraw.Draw(im)
        try:font=ImageFont.truetype("DejaVuSans.ttf",42)
        except OSError:font=ImageFont.load_default(size=42)
        draw.text((30,60),"Scanned invoice amount 750 rupees.",font=font,fill="black")
        b=io.BytesIO();im.save(b,format="PDF")
        d=load_document("scan.pdf",b.getvalue(),True)
        self.assertIn("750",d.units[0].text)
    def test_invalid_formats(self):
        for name,raw in [("evil.exe",b"x"),("invalid.pdf",b"x"),("empty.txt",b""),("invalid.docx",b"x"),("utf.txt",b"\xff")]:
            with self.assertRaises(DocumentError):load_document(name,raw)

class APITests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.settings=replace(Settings(),data_dir=Path(self.temp.name))
        self.service=RAGService(self.settings,FakeEncoder(),FakeReranker(),False)
        self.client=TestClient(create_app(self.service))
        self.client.__enter__();self.addCleanup(self.client.__exit__,None,None,None)
    def upload(self,file="refund_policy.txt"):
        return self.client.post("/documents",files={"file":(file,(ROOT/"samples"/file).read_bytes())})
    def test_api_upload_ask_delete_persist(self):
        r=self.upload();self.assertEqual(r.status_code,201,r.text);id_=r.json()["id"]
        res=self.client.post("/ask",json={"question":"What is the refund policy period?","document_ids":[id_]})
        self.assertEqual(res.status_code,200,res.text);answer=res.json()
        self.assertIn("30 calendar days",answer["answer"]);self.assertEqual(answer["retrieval"]["mode"],"keyword")
        self.assertEqual(answer["sources"][0]["file"],"refund_policy.txt")
        self.assertTrue(answer["citation_ids"])
        self.assertEqual(len(RAGService(self.settings).documents()),1)
        self.assertEqual(self.client.get("/documents/"+id_).status_code,200)
        self.assertEqual(self.client.delete("/documents/"+id_).status_code,200)
        self.assertEqual(self.client.get("/documents").json(),[])
        self.assertEqual(RAGService(self.settings).documents(),[])
    def test_duplicate_and_invalid_scope(self):
        self.upload();self.assertEqual(self.upload().status_code,422)
        self.assertEqual(self.client.post("/ask",json={"question":"refund","document_ids":["unknown"]}).status_code,404)
        self.assertEqual(self.client.post("/ask",json={"question":"refund","overlap":400}).status_code,422)
    def test_semantic_and_reranking_api_with_doubles(self):
        self.upload();self.upload("leave_policy.txt")
        answer=self.client.post("/ask",json={"question":"refund policy","mode":"reranked"}).json()
        self.assertEqual(answer["retrieval"]["mode"],"reranked")
        self.assertEqual(answer["sources"][0]["file"],"refund_policy.txt")
        self.assertEqual(answer["sources"][0]["neural"],10)
    def test_model_fallback_strict(self):
        self.upload()
        with patch.object(self.service.encoder,"encode",side_effect=ModelUnavailable("model missing")):
            answer=self.client.post("/ask",json={"question":"refund","mode":"hybrid"}).json()
            self.assertEqual(answer["retrieval"]["mode"],"keyword");self.assertIn("fallback",answer["retrieval"]["warning"])
            self.assertEqual(self.client.post("/ask",json={"question":"refund","mode":"hybrid","allow_fallback":False}).status_code,503)
    def test_no_evidence_and_no_documents(self):
        self.assertEqual(self.client.post("/ask",json={"question":"refund"}).status_code,422)
        self.upload()
        answer=self.client.post("/ask",json={"question":"radioactive plutonium half life"}).json()
        self.assertEqual(answer["answer"],NO_EVIDENCE)
    def test_local_security_and_health(self):
        self.assertEqual(self.client.get("/health").json()["status"],"ok")
        self.assertEqual(self.client.post("/ask",headers={"Origin":"https://evil.example"},json={"question":"test"}).status_code,403)
        self.assertEqual(self.client.get("/health",headers={"Host":"evil.example"}).status_code,400)
    def test_cache_removed_after_delete(self):
        id_=self.upload().json()["id"]
        res=self.client.post("/ask",json={"question":"refund","mode":"semantic"})
        self.assertEqual(res.status_code,200,res.text)
        self.assertTrue(list(self.settings.cache_dir.glob("*.npy")))
        self.client.delete("/documents/"+id_)
        self.assertFalse(self.settings.cache_dir.exists())

if __name__=="__main__":unittest.main()
