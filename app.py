import hashlib
import os
import tempfile
from pathlib import Path

import streamlit as st
from groq import RateLimitError
from sentence_transformers import SentenceTransformer

from src.database import (
    count_question,
    delete_conversation,
    list_conversations,
    load_chunks,
    load_conversation,
    questions_today,
    rename_conversation,
    save_exchange,
    save_user,
)
from src.search import RAGSearch

SAMPLE_DIR = Path(__file__).parent / "data"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
FILE_TYPES = ["pdf", "txt", "csv", "xlsx", "docx", "json"]
MAX_FILES = 3
MAX_FILE_MB = 2
MAX_CHATS = 20
MAX_QUESTIONS_PER_CHAT = 30
MAX_QUESTIONS_PER_DAY = 15
MAX_GUEST_QUESTIONS_PER_DAY = 30  # shared by all guests
MAX_QUESTION_CHARS = 1000

st.set_page_config(page_title="RAG Document Assistant", page_icon="📚")

# Colours come from .streamlit/config.toml; this adds the finishing touches
st.markdown(
    """
    <style>
      .block-container { padding-top: 3.5rem; }
      .hero { text-align: center; margin-bottom: 1.2rem; }
      .hero h1 { padding-bottom: .6rem; }
      .pill { display: inline-block; border: 1px solid #4f8cff; background: #4f8cff1f; color: #a9c7ff;
              border-radius: 99px; padding: .2rem .8rem; margin: 0 .25rem .4rem; font-size: .85rem;
              font-weight: 600; }
      .pill.low { border-color: #f5b642; background: #f5b6421f; color: #ffd27a; }
      .note { background: #4f8cff1f; border-left: 4px solid #4f8cff; border-radius: 8px;
              padding: .75rem 1rem; margin-bottom: 1rem; font-weight: 500; }
      .note.warn { background: #f5b6421f; border-left-color: #f5b642; }
      [data-testid="stSidebar"] { border-right: 1px solid #243766; }
      [data-testid="stChatMessage"] { border: 1px solid #243766; border-radius: 14px; padding-right: 1rem; }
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
def build_rag(index_key, _files, _chunks=None):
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
            chunks=_chunks,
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

def show_header(quota=None, low=False):
    badge = f'<span class="pill{" low" if low else ""}">⚡ {quota}</span>' if quota else ""
    st.markdown(
        '<div class="hero"><h1>📚 Ask Your Documents</h1>'
        f'<span class="pill">Retrieve → Augment → Generate</span>{badge}</div>',
        unsafe_allow_html=True,
    )

def show_note(text, warn=False):
    """A highlighted message. Only pass fixed text, never user input."""
    st.markdown(f'<div class="note{" warn" if warn else ""}">{text}</div>', unsafe_allow_html=True)

def new_chat():
    st.session_state.conversation_id = None
    st.session_state.documents = []
    st.session_state.messages = []
    # A new key gives an empty file uploader
    st.session_state.uploader_key = st.session_state.get("uploader_key", 0) + 1

def open_chat(conversation_id):
    try:
        chat = load_conversation(conversation_id, st.session_state.user_id)
    except Exception as e:
        print(f"[ERROR] Database: {e}")
        st.toast("Could not open that chat.")
        return
    if chat:
        st.session_state.conversation_id = conversation_id
        st.session_state.documents, st.session_state.messages = chat

def rename_chat(conversation_id):
    title = st.session_state[f"title_{conversation_id}"].strip()
    if not title:
        return
    try:
        rename_conversation(conversation_id, st.session_state.user_id, title)
    except Exception as e:
        print(f"[ERROR] Database: {e}")
        st.toast("Could not rename the chat.")

def delete_chat(conversation_id):
    try:
        delete_conversation(conversation_id, st.session_state.user_id)
    except Exception as e:
        print(f"[ERROR] Database: {e}")
        st.toast("Could not delete the chat.")
        return
    new_chat()

# ---------- Login ----------
if "auth" not in st.secrets:
    st.error("Google login is not set up. Add the [auth] section to .streamlit/secrets.toml.")
    st.stop()

logged_in = st.user.is_logged_in

# All guests share one database record, used only to count their questions.
# Never list, load or save chats with it.
identity = st.user["sub"] if logged_in else "guest"

if st.session_state.get("identity") != identity:
    try:
        if logged_in:
            user_id = save_user(identity, st.user["email"], st.user.get("name", ""))
        else:
            user_id = save_user("guest", "", "Guest")
    except Exception as e:
        print(f"[ERROR] Database: {e}")
        if logged_in:
            st.error("Could not connect to the database. Please try again later.")
            st.button("Log out", on_click=st.logout)
            st.stop()
        user_id = None
    else:
        st.session_state.identity = identity
    st.session_state.user_id = user_id
    new_chat()

if "conversation_id" not in st.session_state:
    new_chat()
conversation_id = st.session_state.conversation_id

# ---------- Sidebar ----------
with st.sidebar:
    if logged_in:
        st.markdown(f"**👤 {st.user.get('name') or st.user['email']}**")
        st.button("Log out", on_click=st.logout, use_container_width=True)
    else:
        st.button("Log in with Google", on_click=st.login, use_container_width=True)
        st.caption("Log in to save your chats.")
    st.button("＋ New chat", on_click=new_chat, type="primary", use_container_width=True)

    # Guests have no saved chats, so their documents tab comes first
    if logged_in:
        chats_tab, docs_tab, settings_tab = st.tabs(["💬 Chats", "📚 Docs", "⚙️ Settings"])
    else:
        docs_tab, chats_tab, settings_tab = st.tabs(["📚 Docs", "💬 Chats", "⚙️ Settings"])

    with docs_tab:
        files = []
        if conversation_id is None:
            files = st.file_uploader(
                f"Upload up to {MAX_FILES} files, {MAX_FILE_MB} MB each",
                type=FILE_TYPES,
                accept_multiple_files=True,
                key=f"files_{st.session_state.uploader_key}",
            )
        documents = [f.name for f in files] if conversation_id is None else st.session_state.documents
        if documents:
            st.caption("Answering from:")
            for name in documents:
                st.caption(f"📄 {name}")
        else:
            with st.expander("Using sample documents"):
                for path in sorted(SAMPLE_DIR.rglob("*.*")):
                    if path.suffix.lstrip(".") in FILE_TYPES:
                        st.caption(f"📄 {path.name}")

    with settings_tab:
        top_k = st.slider(
            "Chunks to retrieve", 1, 8, 4, help="How many document pieces are used for each answer"
        )

    chats = []
    with chats_tab:
        if not logged_in:
            st.caption("Log in to see your saved chats.")
        else:
            try:
                chats = list_conversations(st.session_state.user_id)
            except Exception as e:
                print(f"[ERROR] Database: {e}")
                st.caption("Could not load your chats.")
            else:
                if not chats:
                    st.caption("No saved chats yet. Ask your first question.")
            for chat in chats:
                st.button(
                    chat["title"],
                    key=f"chat_{chat['id']}",
                    on_click=open_chat,
                    args=(chat["id"],),
                    type="secondary" if chat["id"] != conversation_id else "primary",
                    use_container_width=True,
                )

            current = next((c for c in chats if c["id"] == conversation_id), None)
            if current:
                rename_col, delete_col = st.columns(2)
                with rename_col.popover("✏️ Rename", use_container_width=True):
                    with st.form(f"rename_{conversation_id}", border=False):
                        st.text_input(
                            "New title",
                            value=current["title"],
                            max_chars=60,
                            key=f"title_{conversation_id}",
                        )
                        st.form_submit_button("Save", on_click=rename_chat, args=(conversation_id,))
                with delete_col.popover("🗑️ Delete", use_container_width=True):
                    st.caption("This permanently deletes this chat.")
                    st.button("Yes, delete", on_click=delete_chat, args=(conversation_id,))

try:
    used_today = questions_today(st.session_state.user_id) if st.session_state.user_id else None
except Exception as e:
    print(f"[ERROR] Database: {e}")
    used_today = None

# ---------- Main ----------
quota, low = None, False
if used_today is not None:
    limit = MAX_QUESTIONS_PER_DAY if logged_in else MAX_GUEST_QUESTIONS_PER_DAY
    left = max(0, limit - used_today)
    low = left <= 3
    kind = "" if logged_in else "guest "
    quota = f"{left} of {limit} {kind}questions left today"
show_header(quota, low)

if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is missing. Add it to a .env file, or to Secrets on Streamlit Cloud.")
    st.stop()

if len(files) > MAX_FILES or any(f.size > MAX_FILE_MB * 1024 * 1024 for f in files):
    st.error(f"Please upload at most {MAX_FILES} files of {MAX_FILE_MB} MB each.")
    st.stop()

# Guests can change files at any time, so start fresh when they do
if not logged_in:
    file_names = [(f.name, f.size) for f in files]
    if st.session_state.get("guest_files", []) != file_names:
        st.session_state.messages = []
    st.session_state.guest_files = file_names

try:
    if conversation_id and documents:
        # Reopened chat with uploads: rebuild the index from the saved chunks
        chunks = load_chunks(conversation_id, st.session_state.user_id)
        rag = build_rag(("chat", conversation_id), [], chunks)
    else:
        rag = build_rag(tuple((f.name, hashlib.sha256(f.getvalue()).hexdigest()) for f in files), files)
except Exception as e:
    print(f"[ERROR] Indexing: {e}")
    st.error("Could not index the documents. Check that the files contain readable text.")
    st.stop()

if not logged_in:
    show_note("💡 Guest chats are lost on refresh. Log in with Google to save them.")

if not st.session_state.messages:
    show_note("👋 Ask a question to begin, for example: <b>What is AI and how has it evolved?</b>")
    if logged_in:
        st.caption("Your chats and the text of uploaded documents are saved to your account.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

# Work out whether another question is allowed
blocked = None
if used_today is None:
    blocked = "Could not check your usage. Please try again later."
elif not logged_in and used_today >= MAX_GUEST_QUESTIONS_PER_DAY:
    blocked = "Guest questions are used up for today. Log in to continue."
elif logged_in and used_today >= MAX_QUESTIONS_PER_DAY:
    blocked = "You have used today's questions. The limit resets at 5:30 AM IST."
elif len(st.session_state.messages) >= MAX_QUESTIONS_PER_CHAT * 2:
    blocked = "This chat is full. Please start a new chat."
elif conversation_id is None and len(chats) >= MAX_CHATS:
    blocked = f"You have {MAX_CHATS} chats. Delete one to start another."

if blocked:
    show_note(f"⏳ {blocked}", warn=True)

if query := st.chat_input(
    "Ask about your documents", max_chars=MAX_QUESTION_CHARS, disabled=bool(blocked)
):
    with st.chat_message("user"):
        st.markdown(query)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving and generating..."):
                answer, results = rag.answer(query, top_k=top_k, history=st.session_state.messages)
        except RateLimitError as e:
            print(f"[ERROR] Rate limit: {e}")
            st.error(
                "The free AI limit has been reached. Wait a minute and try again. "
                "If it continues, today's shared limit is used up."
            )
        except Exception as e:
            print(f"[ERROR] Answer: {e}")
            st.error("Could not generate an answer. Please wait a minute and try again.")
        else:
            st.markdown(answer)
            try:
                count_question(st.session_state.user_id)
            except Exception as e:
                print(f"[ERROR] Database: {e}")
            # Plain Python types, so the sources can be saved as JSON
            sources = [{"distance": float(r["distance"]), "metadata": r["metadata"]} for r in results]
            if sources:
                show_sources(sources)
            st.session_state.messages += [
                {"role": "user", "content": query},
                {"role": "assistant", "content": answer, "sources": sources},
            ]
            if not logged_in:
                st.rerun()  # guest chats are not saved; rerun to update the counter
            try:
                st.session_state.conversation_id = save_exchange(
                    st.session_state.user_id,
                    conversation_id,
                    query,
                    answer,
                    sources,
                    documents,
                    rag.vectorstore.metadata if documents and not conversation_id else None,
                )
                st.session_state.documents = documents
            except Exception as e:
                print(f"[ERROR] Database: {e}")
                st.warning("This answer could not be saved.")
            else:
                st.rerun()