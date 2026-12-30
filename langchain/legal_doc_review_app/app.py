
import os
import tempfile
from typing import List, Tuple

import streamlit as st
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings


APP_TITLE = "Legal Document Review (LangChain + Gemini + FAISS)"


# -----------------------------
# Helpers
# -----------------------------
def extract_text_from_pdf(file_path: str) -> Tuple[str, List[str]]:
    """
    Extracts text from a text-based PDF using PyPDF2.
    Returns (full_text, warnings).
    """
    warnings = []
    try:
        reader = PdfReader(file_path)
        if reader.is_encrypted:
            # Try empty-password decrypt (common for "no password" encrypted PDFs)
            try:
                reader.decrypt("")
                warnings.append("PDF appears encrypted; attempted empty-password decrypt.")
            except Exception:
                raise ValueError("This PDF is encrypted and could not be decrypted. Please provide an unencrypted PDF.")

        pages_text = []
        for i, page in enumerate(reader.pages):
            try:
                t = page.extract_text() or ""
            except Exception as e:
                t = ""
                warnings.append(f"Could not extract text from page {i+1}: {e}")
            pages_text.append(t)

        full_text = "\n".join(pages_text).strip()

        if len(full_text) < 50:
            warnings.append(
                "Very little text was extracted. This may be a scanned (image-only) PDF or a PDF with unsupported encoding."
            )

        return full_text, warnings

    except Exception as e:
        raise RuntimeError(f"Failed to read PDF: {e}")


def build_vectorstore(text: str, api_key: str) -> FAISS:
    """
    Chunk, embed, and store in FAISS.
    """
    if not text or len(text.strip()) == 0:
        raise ValueError("No text found to index. Please upload a text-based PDF.")

    os.environ["GOOGLE_API_KEY"] = api_key.strip()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)

    docs = [Document(page_content=c, metadata={"chunk": idx}) for idx, c in enumerate(chunks)]

    embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    task_type="RETRIEVAL_DOCUMENT",
)

    vs = FAISS.from_documents(docs, embeddings)
    return vs


def format_sources(docs: List[Document], max_chars: int = 800) -> str:
    parts = []
    for i, d in enumerate(docs, start=1):
        snippet = d.page_content.strip().replace("\n", " ")
        if len(snippet) > max_chars:
            snippet = snippet[: max_chars - 3] + "..."
        parts.append(f"[{i}] {snippet}")
    return "\n\n".join(parts).strip()


def make_qa_chain(api_key: str):
    os.environ["GOOGLE_API_KEY"] = api_key.strip()
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a careful legal document assistant. Use ONLY the provided context. "
         "If the answer is not in the context, say you can't find it in the document. "
         "Do not invent clauses or facts. Provide a short, direct answer and, when helpful, "
         "quote small excerpts (<=25 words) from the context."),
        ("human",
         "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:")
    ])

    chain = (
        {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def make_summary_chain(api_key: str):
    os.environ["GOOGLE_API_KEY"] = api_key.strip()
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You summarize legal documents. Produce a concise, structured summary with headings: "
         "Parties, Purpose, Key Obligations, Payment/Consideration (if any), Term & Termination, "
         "Confidentiality, Liability/Indemnity (if any), Governing Law (if stated), and Other Notable Clauses. "
         "If a section is not present, say 'Not stated'. Use ONLY the provided context."),
        ("human",
         "Document excerpts:\n{context}\n\nWrite the summary:")
    ])

    chain = (
        {"context": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title(APP_TITLE)
st.caption("Upload a legal PDF, preview extracted text, ask document-specific questions (RAG), and generate a summary.")

with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Google Gemini API Key", type="password", help="Stored only for this session.")
    st.write("Tip: You can also set `GOOGLE_API_KEY` as an environment variable.")
    st.divider()
    st.header("Index settings")
    k = st.slider("Top-k chunks to retrieve", min_value=2, max_value=10, value=5)
    st.caption("Higher k may improve recall but can add noise.")

# Session state init
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "doc_text" not in st.session_state:
    st.session_state.doc_text = ""
if "doc_name" not in st.session_state:
    st.session_state.doc_name = ""

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1) Upload PDF")
    uploaded = st.file_uploader("Choose a text-based legal PDF", type=["pdf"])

    if uploaded is not None:
        if not api_key and not os.getenv("GOOGLE_API_KEY"):
            st.error("Please provide a Google Gemini API key in the sidebar (or set GOOGLE_API_KEY).")
        else:
            # Resolve API key preference: user input > env
            effective_key = api_key.strip() if api_key else os.getenv("GOOGLE_API_KEY", "").strip()

            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.getbuffer())
                tmp_path = tmp.name

            try:
                text, warnings = extract_text_from_pdf(tmp_path)
                st.session_state.doc_text = text
                st.session_state.doc_name = uploaded.name

                if warnings:
                    for w in warnings:
                        st.warning(w)

                st.success("Text extracted successfully. Building vector index...")

                vs = build_vectorstore(text, effective_key)
                st.session_state.vectorstore = vs
                st.success("Vector index ready!")

            except Exception as e:
                st.session_state.vectorstore = None
                st.session_state.doc_text = ""
                st.session_state.doc_name = ""
                st.error(str(e))
            finally:
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

with col2:
    st.subheader("2) Text Preview")
    if st.session_state.doc_text:
        st.write(f"**Document:** {st.session_state.doc_name}")
        preview = st.session_state.doc_text[:4000]
        st.text_area("Extracted text (preview)", value=preview, height=350)
    else:
        st.info("Upload a PDF to see extracted text here.")

st.divider()

left, right = st.columns([1, 1])

with left:
    st.subheader("3) Ask Questions (RAG)")
    question = st.text_input("Ask a question about the uploaded document", placeholder="e.g., What are the terms for termination?")

    if st.button("Get Answer", type="primary", disabled=not question):
        if st.session_state.vectorstore is None:
            st.error("Please upload and index a PDF first.")
        else:
            effective_key = api_key.strip() if api_key else os.getenv("GOOGLE_API_KEY", "").strip()
            if not effective_key:
                st.error("Missing API key.")
            else:
                retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": k})
                docs = docs = retriever.invoke(question)

                context = format_sources(docs)

                qa_chain = make_qa_chain(effective_key)
                answer = qa_chain.invoke({"context": context, "question": question})

                st.markdown("**Answer**")
                st.write(answer)

                with st.expander("Retrieved context"):
                    st.text(context)

with right:
    st.subheader("4) Summarize Document")
    if st.button("Generate Summary"):
        if st.session_state.vectorstore is None:
            st.error("Please upload and index a PDF first.")
        else:
            effective_key = api_key.strip() if api_key else os.getenv("GOOGLE_API_KEY", "").strip()
            if not effective_key:
                st.error("Missing API key.")
            else:
                # Summarize from top chunks for broad coverage:
                # Use a few generic queries to fetch representative sections.
                retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": max(k, 6)})
                seed_questions = [
                    "Identify the parties, purpose, and key obligations.",
                    "What is the term and termination clause?",
                    "What are confidentiality and non-disclosure provisions?",
                    "What are payment, fees, or consideration terms?",
                    "What are liability, limitation of liability, indemnity clauses?",
                ]
                gathered = []
                seen = set()
                for q in seed_questions:
                    for d in retriever.invoke(q):

                        key = (d.metadata.get("chunk"), d.page_content[:60])
                        if key not in seen:
                            seen.add(key)
                            gathered.append(d)
                    if len(gathered) >= 10:
                        break

                context = format_sources(gathered[:10], max_chars=1000)
                sum_chain = make_summary_chain(effective_key)
                summary = sum_chain.invoke({"context": context})

                st.markdown("**Summary**")
                st.write(summary)

                with st.expander("Summary context excerpts"):
                    st.text(context)

st.divider()
st.caption("Note: This is a demo application. For production use, add authentication, document access controls, audit logs, and jurisdiction-specific legal review.")
