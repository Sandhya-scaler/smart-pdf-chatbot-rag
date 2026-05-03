import streamlit as st
import pdfplumber
import chromadb
import ollama
import base64
from sentence_transformers import SentenceTransformer
from uuid import uuid4
from chromadb.config import Settings

# -----------------------------
# PAGE SETTINGS
# -----------------------------
st.set_page_config(page_title="Smart PDF Chatbot", layout="wide")

st.title("📄 Smart PDF Chatbot")

# -----------------------------
# LOAD MODELS
# -----------------------------
@st.cache_resource
def load_models():
    embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    client = chromadb.Client(
        Settings(persist_directory="chroma_db")
    )

    collection = client.get_or_create_collection(name="pdf_docs")

    return embed_model, collection


with st.spinner("Loading AI models..."):
    embed_model, collection = load_models()

# -----------------------------
# SESSION STATE
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------------
# PDF VIEWER
# -----------------------------
def display_pdf(uploaded_file):
    uploaded_file.seek(0)
    base64_pdf = base64.b64encode(uploaded_file.read()).decode("utf-8")

    pdf_display = f"""
        <iframe
        src="data:application/pdf;base64,{base64_pdf}"
        width="100%"
        height="650px">
        </iframe>
    """

    st.markdown(pdf_display, unsafe_allow_html=True)

# -----------------------------
# CHUNKING (KEEP SAME)
# -----------------------------
def chunk_text(text, chunk_size=400):
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i+chunk_size])
    return chunks

# -----------------------------
# LAYOUT
# -----------------------------
left, right = st.columns([1, 2])

# =================================
# LEFT PANEL
# =================================
with left:
    st.subheader("Upload PDF")

    uploaded_files = st.file_uploader(
        "Upload your PDF",
        type="pdf",
        accept_multiple_files=True
    )

    if uploaded_files:

        # ⚠️ CLEAR OLD DATA (IMPORTANT FIX)
        existing = collection.get()
        if existing and existing["ids"]:
            collection.delete(ids=existing["ids"])

        all_chunks = []
        all_meta = []

        with st.spinner("Processing PDF..."):

            for file in uploaded_files:

                with pdfplumber.open(file) as pdf:

                    for page_num, page in enumerate(pdf.pages):

                        text = page.extract_text()

                        if not text:
                            continue

                        chunks = chunk_text(text)

                        for chunk in chunks:
                            all_chunks.append(chunk)

                            all_meta.append({
                                "source": file.name,
                                "page": page_num + 1
                            })

        embeddings = embed_model.encode(all_chunks).tolist()
        ids = [str(uuid4()) for _ in all_chunks]

        collection.add(
            documents=all_chunks,
            embeddings=embeddings,
            metadatas=all_meta,
            ids=ids
        )

        st.success("PDF uploaded!")

    st.divider()

    if uploaded_files:
        st.subheader("PDF Preview")
        display_pdf(uploaded_files[0])

# =================================
# RIGHT PANEL (FIXED UI)
# =================================
with right:

    # ✅ CHAT HISTORY FIRST
    chat_container = st.container()

    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

    # ✅ INPUT ALWAYS AT BOTTOM (FIXED)
    question = st.chat_input("Ask something about the PDF")

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with chat_container:
            with st.chat_message("user"):
                st.write(question)

        # -----------------------------
        # VECTOR SEARCH
        # -----------------------------
        query_embed = embed_model.encode(question).tolist()

        results = collection.query(
            query_embeddings=[query_embed],
            n_results=8
        )

        docs = results["documents"][0]
        metas = results["metadatas"][0]

        context = "\n\n".join(docs)

        # -----------------------------
        # PROMPT (KEEP SAME LOGIC)
        # -----------------------------
        prompt = f"""
You are an AI assistant that answers questions using the provided document context.

Rules:
- Use ONLY the context below.
- Do NOT use outside knowledge.
- If the user asks for a summary, summarize the document.
- If answer not found, say:
"The answer is not available in the document."

Context:
{context}

Question:
{question}

Answer clearly:
"""

        # -----------------------------
        # LLM CALL
        # -----------------------------
        with st.spinner("Generating answer..."):

            response = ollama.chat(
                model="llama3.2:1b",
                messages=[{"role": "user", "content": prompt}]
            )

            answer = response["message"]["content"]

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

        with chat_container:
            with st.chat_message("assistant"):
                st.write(answer)

        # -----------------------------
        # SOURCES
        # -----------------------------
        st.divider()
        st.subheader("Sources")

        for m in metas[:3]:
            st.write(f"{m['source']} - Page {m['page']}")