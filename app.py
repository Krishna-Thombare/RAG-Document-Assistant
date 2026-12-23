import hashlib
import os
import tempfile
from pathlib import Path

import streamlit as st
from sentence_transformers import SentenceTransformer

from src.database import save_user
from src.search import RAGSearch

SAMPLE_DIR = Path(__file__).parent / "data"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
FILE_TYPES = ["pdf", "txt", "csv", "xlsx", "docx", "json"]

st.set_page_config(page_title="RAG Document Assistant", page_icon="📚")

st.markdown(
    """
    <style>
      .block-container { padding-top: 3rem; }
      .pipeline { display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; margin-bottom: 1.5rem; }
      .pipeline span { border: 1px solid #2dd4bf55; border-radius: 999px; padding: .2rem .8rem;
                       font: .8rem monospace; color: #2dd4bf; }
      .pipeline i { opacity: .5; font-style: normal; }
    </style>
    """,
    unsafe_allow_html=True,
)

# On Streamlit Cloud the key comes from Secrets; locally it comes from .env
try:
    os.environ.setdefault("GROQ_API_KEY", st.secrets["GROQ_API_KEY"])
except (FileNotFoundError, KeyError):
    pass

@st.cache_resource(show_spinner=False)
def load_model():
    return SentenceTransformer(EMBEDDING_MODEL)

@st.cache_resource(show_spinner="Indexing documents...", max_entries=5)
def build_rag(file_key, _files):
    """Build an index for the uploaded files, or for the sample data if there are none."""
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = SAMPLE_DIR
        if _files:
            data_dir = Path(tmp) / "data"
            data_dir.mkdir()
            for f in _files:
                name = Path(f.name)
                # The loaders match lowercase extensions only
                (data_dir / (name.stem + name.suffix.lower())).write_bytes(f.getvalue())
        return RAGSearch(
            persist_dir=os.path.join(tmp, "index"),
            data_dir=str(data_dir),
            model=load_model(),
        )

def show_sources(sources):
    with st.expander(f"Retrieved context · {len(sources)} chunks"):
        for i, r in enumerate(sources, 1):
            meta = r["metadata"]
            page = f" · page {meta['page'] + 1}" if meta.get("page") is not None else ""
            # Embeddings are unit length, so cosine similarity = 1 - squared L2 / 2
            score = 1 - float(r["distance"]) / 2
            with st.container(border=True):
                st.caption(f"[{i}] {meta.get('source', 'unknown')}{page} · similarity {score:.2f}")
                st.text(meta["text"][:400] + ("..." if len(meta["text"]) > 400 else ""))

def show_header():
    st.title("📚 RAG Document Assistant")
    st.markdown(
        '<div class="pipeline"><span>Retrieve</span><i>→</i><span>Augment</span><i>→</i>'
        "<span>Generate</span></div>",
        unsafe_allow_html=True,
    )

# ---------- Login ----------
if "auth" not in st.secrets:
    st.error("Google login is not set up. Add the [auth] section to .streamlit/secrets.toml.")
    st.stop()

if not st.user.is_logged_in:
    show_header()
    st.caption("Log in to ask questions about your documents.")
    st.button("Log in with Google", type="primary", on_click=st.login)
    st.stop()

# Save the user once per session
if "user_id" not in st.session_state:
    try:
        st.session_state.user_id = save_user(
            st.user["sub"], st.user["email"], st.user.get("name", "")
        )
    except Exception as e:
        print(f"[ERROR] Database: {e}")
        st.error("Could not connect to the database. Please try again later.")
        st.button("Log out", on_click=st.logout)
        st.stop()

# ---------- Sidebar ----------
with st.sidebar:
    st.caption(f"Signed in as {st.user.get('name') or st.user['email']}")
    st.button("Log out", on_click=st.logout, use_container_width=True)
    st.divider()
    st.subheader("Knowledge base")
    files = st.file_uploader("Upload documents", type=FILE_TYPES, accept_multiple_files=True)
    if files:
        st.caption(f"Answering from your {len(files)} file(s).")
    else:
        with st.expander("Using sample documents"):
            for path in sorted(SAMPLE_DIR.rglob("*.*")):
                if path.suffix.lstrip(".") in FILE_TYPES:
                    st.caption(f"📄 {path.name}")
    top_k = st.slider("Chunks to retrieve", 1, 8, 3)
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []

# ---------- Main ----------
show_header()

if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is missing. Add it to a .env file, or to Secrets on Streamlit Cloud.")
    st.stop()

file_key = tuple((f.name, hashlib.sha256(f.getvalue()).hexdigest()) for f in files)

# Start a fresh chat when the documents change
if st.session_state.get("file_key") != file_key:
    st.session_state.file_key = file_key
    st.session_state.messages = []

try:
    rag = build_rag(file_key, files)
except Exception as e:
    st.error(f"Could not index the documents: {e}")
    st.stop()

if not st.session_state.messages:
    st.caption('Ask a question about your documents, e.g. "What is AI and how it has evolved?"')

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

if query := st.chat_input("Ask about your documents"):
    with st.chat_message("user"):
        st.markdown(query)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving and generating..."):
                answer, sources = rag.answer(query, top_k=top_k, history=st.session_state.messages)
        except Exception as e:
            st.error(f"Could not generate an answer: {e}")
        else:
            st.markdown(answer)
            if sources:
                show_sources(sources)
            st.session_state.messages += [
                {"role": "user", "content": query},
                {"role": "assistant", "content": answer, "sources": sources},
            ]