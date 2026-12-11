import streamlit as st
from persona import check_identity, SYSTEM_PROMPT
from llm import MODEL_NAME, load_model, stream_reply
from embedder import load_embedder
from ingest import ingest_pdf
from rag import answer_question
from memory import build_context, new_memory

st.set_page_config(
    page_title="Cyrax",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.block-container {padding-top: 2rem; max-width: 820px;}
.cyrax-title {
    font-size: 3rem; font-weight: 800; line-height: 1.1;
    background: linear-gradient(90deg, #6C8CFF, #B06CFF);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.cyrax-tag {color: #9AA4B2; margin: 0.2rem 0 1.5rem 0; font-size: 1.05rem;}
div.stButton > button {border-radius: 12px; text-align: left; padding: 0.7rem 1rem;}
[data-testid="stChatMessage"] {border-radius: 14px;}
</style>
"""

SUGGESTIONS = [
    "Explain how a transformer works in simple words",
    "What is Kirchhoff's current law?",
    "Give me 3 tips to study electrical engineering",
    "What is the difference between RAM and storage?",
]

USER_AVATAR = "🧑‍💻"
BOT_AVATAR = "🤖"

st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return load_model()


@st.cache_resource
def get_embedder():
    return load_embedder()


def reset_chat():
    st.session_state.history = [{"role": "system", "content": SYSTEM_PROMPT}]
    st.session_state.sources = {}
    st.session_state.memory = new_memory()
    st.session_state.pop("pending", None)


def chat_as_text():
    lines = []
    for m in st.session_state.history:
        if m["role"] != "system":
            who = "You" if m["role"] == "user" else "Cyrax"
            lines.append(f"{who}: {m['content']}")
    return "\n\n".join(lines)


def show_sources(hits):
    if hits:
        with st.expander(f"Sources ({len(hits)})"):
            for h in hits:
                st.caption(f"{h['source']} · page {h['page']} · score {h['score']:.2f}")


tokenizer, model = get_model()

if "history" not in st.session_state:
    reset_chat()

with st.sidebar:
    st.markdown("### 🤖 Cyrax")
    st.caption("Open-source LLM chatbot · created by Anay")
    st.divider()
    mode = st.radio("Mode", ["Chat", "Document Q&A"])
    uploaded = None
    if mode == "Document Q&A":
        uploaded = st.file_uploader("Upload a PDF", type="pdf")
    else:
        temperature = st.slider("Creativity", 0.1, 1.5, 0.7)
    st.divider()
    if st.button("New chat", use_container_width=True):
        reset_chat()
        st.rerun()
    if len(st.session_state.history) > 1:
        st.download_button(
            "Download chat",
            chat_as_text(),
            file_name="cyrax_chat.txt",
            use_container_width=True,
        )
    st.caption(f"Model: {MODEL_NAME}")

if mode == "Document Q&A":
    temperature = 0.7

collection = None
if mode == "Document Q&A":
    if uploaded is None:
        st.info("Upload a PDF in the sidebar to ask questions about it.")
    else:
        try:
            with st.spinner("Reading the document..."):
                collection, n_chunks, _ = ingest_pdf(
                    uploaded.getvalue(), uploaded.name, get_embedder()
                )
            st.sidebar.success(f"{uploaded.name}: {n_chunks} chunks ready")
        except ValueError as e:
            st.sidebar.error(str(e))

st.markdown('<div class="cyrax-title">Cyrax</div>', unsafe_allow_html=True)

for i, msg in enumerate(st.session_state.history):
    if msg["role"] == "system":
        continue
    avatar = USER_AVATAR if msg["role"] == "user" else BOT_AVATAR
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        show_sources(st.session_state.sources.get(i, []))

is_empty = len(st.session_state.history) == 1
if is_empty and not st.session_state.get("pending"):
    st.markdown(
        '<div class="cyrax-tag">Ask me anything, or switch to Document Q&A '
        "and chat with your own PDFs.</div>",
        unsafe_allow_html=True,
    )
    if mode == "Chat":
        cols = st.columns(2)
        for n, text in enumerate(SUGGESTIONS):
            if cols[n % 2].button(text, use_container_width=True, key=f"sugg{n}"):
                st.session_state.pending = text
                st.rerun()

can_chat = mode == "Chat" or collection is not None
typed = st.chat_input("Message Cyrax...", disabled=not can_chat)
user_input = typed or st.session_state.pop("pending", None)

if user_input:
    st.session_state.history.append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(user_input)

    hits = []
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        canned = check_identity(user_input)
        if canned:
            reply = canned
            st.markdown(reply)
        elif mode == "Document Q&A":
            with st.spinner("Searching the document..."):
                reply, hits = answer_question(
                    user_input, tokenizer, model, get_embedder(), collection
                )
            st.markdown(reply)
            show_sources(hits)
        else:
            context = build_context(
                st.session_state.history,
                tokenizer,
                model,
                st.session_state.memory,
            )
            reply = st.write_stream(
                stream_reply(tokenizer, model, context, temperature=temperature)
            )

    st.session_state.history.append({"role": "assistant", "content": reply})
    st.session_state.sources[len(st.session_state.history) - 1] = hits
    st.rerun()