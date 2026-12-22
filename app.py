"""Streamlit frontend, keeping Kavita's original local web-app approach."""
import httpx
import streamlit as st
import pandas as pd

BASE="http://127.0.0.1:8000"
st.set_page_config(page_title="Intelligent Document QA",page_icon="📚",layout="wide")

def api(method,path,**kwargs):
    try:
        with httpx.Client(base_url=BASE,timeout=httpx.Timeout(600,connect=3),trust_env=False) as client:
            response=client.request(method,path,**kwargs)
            if not response.is_success:
                data=response.json()
                raise RuntimeError(str(data.get("detail","Request failed.")))
            return response.json()
    except httpx.HTTPError as exc:
        raise RuntimeError("Cannot reach the local API. Run the backend first; check its console.") from exc

def available_docs():
    try:return api("GET","/documents")
    except RuntimeError as exc:
        st.error(str(exc));return []

st.markdown("""
<style>
.block-container {max-width: 1140px; padding-top:2rem; padding-bottom:3rem;}
[data-testid="stSidebar"] {background-color:#10283b;}
[data-testid="stSidebar"] * {color: #edf4f8 !important;}
[data-testid="stMetric"] {border:1px solid #dbe4ea;border-radius:12px;padding:12px;background:rgba(120,150,165,0.06);}
</style>
""",unsafe_allow_html=True)
with st.sidebar:
    st.title("Document QA")
    st.caption("Local hybrid RAG workspace")
    view=st.radio("Workspace",["Ask documents","Document library","Evaluation studio","Model settings"],label_visibility="collapsed")
    st.divider()
    try:
        status=api("GET","/models")
        st.success("Local Ollama online") if status["online"] else st.info("Keyword / extractive mode available")
    except RuntimeError:
        st.warning("Backend disconnected")
    st.caption("Documents stay on your local computer. Verify important answers against evidence.")

st.title(view)
docs=available_docs()
if view=="Document library":
    st.write("Upload searchable PDFs, DOCX, or TXT. OCR is optional for scanned PDF pages.")
    files=st.file_uploader("Choose documents",type=["pdf","docx","txt"],accept_multiple_files=True)
    ocr=st.checkbox("Enable Tesseract OCR for scanned PDFs")
    if st.button("Process files",type="primary",disabled=not files):
        for file in files:
            with st.spinner("Processing "+file.name):
                try:api("POST","/documents",params={"ocr":ocr},files={"file":(file.name,file.getvalue())});st.success(file.name+" uploaded.")
                except RuntimeError as exc:st.error(file.name+": "+str(exc))
        docs=available_docs()
    st.divider()
    if not docs:st.info("Your library is empty.")
    for doc in docs:
        a,b,c=st.columns([6,2,2])
        a.markdown("**"+doc["filename"].replace("*","")+"**")
        a.caption(f"{doc['sections']} sections · {doc['characters']:,} characters")
        if b.button("Preview",key="p"+doc["id"]):
            try:st.session_state["preview"]=api("GET","/documents/"+doc["id"])
            except RuntimeError as exc:st.error(str(exc))
        if c.button("Delete",key="d"+doc["id"]):
            st.session_state["confirm_delete"]=doc["id"]
        if st.session_state.get("confirm_delete")==doc["id"]:
            st.warning("Remove this document and cached vectors?")
            x,y=st.columns(2)
            if x.button("Confirm deletion",key="yes"+doc["id"]):
                try:
                    api("DELETE","/documents/"+doc["id"])
                    st.session_state.pop("confirm_delete",None);st.session_state.pop("preview",None);st.session_state.pop("answer",None)
                    st.rerun()
                except RuntimeError as exc:st.error(str(exc))
            if y.button("Cancel",key="no"+doc["id"]):
                st.session_state.pop("confirm_delete",None);st.rerun()
    if st.session_state.get("preview"):
        with st.expander("Extracted source text",expanded=True):
            for u in st.session_state["preview"]:
                st.markdown("**"+u["location"]+"**");st.text(u["text"])
            if st.button("Close preview"):
                st.session_state.pop("preview",None);st.rerun()
elif view=="Ask documents":
    if not docs:st.info("Upload a document in Document library to begin.")
    labels={d["id"]:d["filename"] for d in docs}
    ids=st.multiselect("Search within (empty = all documents)",list(labels),format_func=labels.get)
    with st.expander("Retrieval configuration",expanded=True):
        a,b,c=st.columns(3)
        mode=a.selectbox("Retrieval method",["keyword","semantic","hybrid","reranked"],format_func=lambda x:{"keyword":"BM25 (no AI required)","semantic":"FAISS semantic","hybrid":"Hybrid BM25 + vectors","reranked":"Hybrid + neural reranker"}[x])
        strategy=b.selectbox("Chunking",["recursive","fixed"])
        size=c.slider("Chunk size (characters)",200,1800,800,100)
        x,y,z=st.columns(3)
        overlap=x.slider("Overlap",0,min(300,size//2-1),min(150,size//2-1),1)
        top_k=y.slider("Top-K",1,10,4)
        candidates=z.slider("Candidate pool",10,50,15)
        threshold=st.slider("Minimum cosine similarity (heuristic)",-1.0,1.0,0.35,0.05)
        llm=st.checkbox("Generate answer with local Ollama")
        fallback=st.checkbox("Allow keyword fallback if embedding model is unavailable",value=True)
    with st.form("question"):
        question=st.text_area("Your question",height=100,max_chars=1000,placeholder="What is the refund policy?")
        submit=st.form_submit_button("Retrieve and answer",type="primary",disabled=not docs)
    if submit:
        if len(question.strip())<3:st.warning("Enter a meaningful question.")
        else:
            with st.spinner("Retrieving evidence and generating answer…"):
                try:
                    st.session_state["answer"]=api("POST","/ask",json={"question":question,"document_ids":ids,"mode":mode,
                        "strategy":strategy,"chunk_size":size,"overlap":overlap,"top_k":top_k,"candidates":max(top_k,candidates),
                        "min_cosine":threshold,"use_llm":llm,"allow_fallback":fallback})
                    st.session_state["last_question"]=question
                except RuntimeError as exc:st.error(str(exc))
    answer=st.session_state.get("answer")
    if answer:
        st.subheader(st.session_state["last_question"])
        st.caption(f"Response mode: {answer['answer_mode']} · Retrieval: {answer['retrieval']['mode']} · {answer['retrieval'].get('vector_backend') or 'BM25'}")
        for message in (answer.get("warning"),answer["retrieval"].get("warning")):
            if message:st.warning(message)
        st.write(answer["answer"])
        a,b,c=st.columns(3)
        a.metric("Retrieval",f"{answer['retrieval_ms']:.1f} ms");b.metric("Generation",f"{answer['generation_ms']:.1f} ms");c.metric("Indexed chunks",answer["retrieval"]["chunks"])
        st.subheader("Retrieved evidence")
        for source in answer["sources"]:
            citation="Cited" if source["rank"] in answer["citation_ids"] else "Retrieved"
            with st.expander(f"[{source['rank']}] {source['file']} — {source['location']} ({citation})"):
                st.text(source["excerpt"])
                st.caption("Ranking scores are not calibrated confidence probabilities.")
                st.write({key:source[key] for key in ("bm25","cosine","neural") if source[key] is not None})
        st.caption("Verify citations. Extractive mode selects matching sentences, not verified conclusions.")
        if st.button("Clear answer"):st.session_state.pop("answer",None);st.rerun()
elif view=="Evaluation studio":
    st.write("Compare actual benchmark results on the bundled labeled dataset. Missing model runs are reported, never fabricated.")
    try:
        report=api("GET","/evaluation")
        if report.get("status")=="not_run":st.info("No benchmark results yet.")
        else:
            st.caption(f"Run: {report['timestamp_utc']} · {report['questions']} questions · {report['label_scope']}")
            rows=[]
            for variant in report["variants"]:
                if variant["status"]=="completed":rows.append({"variant":variant["name"],**variant["summary"]})
                else:st.warning(variant["name"]+": "+variant.get("reason","Skipped"))
            if rows:
                frame=pd.DataFrame(rows).set_index("variant")
                fields=["precision_at_k","recall_at_k","mrr_at_k","key_phrase_coverage"]
                st.dataframe(frame,use_container_width=True)
                st.bar_chart(frame[fields])
                st.caption("Key-phrase coverage is a proxy, not guaranteed correctness. Judge faithfulness is optional; blank means not measured.")
    except RuntimeError as exc:st.error(str(exc))
    st.code("python -m rag.evaluation --modes keyword semantic hybrid reranked --chunking",language="bash")
    st.code("python -m rag.evaluation --modes keyword semantic hybrid reranked --llm --judge",language="bash")
    st.write("Run from the project root in your activated environment. Reopen this view to see results.")
else:
    try:
        data=api("GET","/models")
        st.write("Ollama online:" ,data["online"])
        st.write("Configured generator:",data["configured"])
        st.write("Embedding:",data["embedding_model"])
        st.write("Reranker:",data["reranker_model"])
        st.write("Installed Ollama models:",data["models"])
        st.code("ollama pull "+data["configured"],language="bash")
    except RuntimeError as exc:st.error(str(exc))
    st.write("Model settings are in .env. Restart the backend after changing them. Model downloads require internet; subsequent local inference can run offline.")
