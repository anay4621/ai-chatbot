import streamlit as st
from persona import check_identity, SYSTEM_PROMPT
from llm import load_model, generate_reply
from embedder import load_embedder
from ingest import ingest_pdf
from rag import answer_question
from memory import build_context, new_memory

st.set_page_config(page_title="Cyrax", page_icon="🤖")
st.title("Cyrax")
st.caption("An open-source LLM chatbot built from scratch")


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


tokenizer, model = get_model()

if "history" not in st.session_state:
    reset_chat()

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Mode", ["Chat", "Document Q&A"])
    uploaded = None
    if mode == "Document Q&A":
        uploaded = st.file_uploader("Upload a PDF", type="pdf")
    if st.button("Clear chat"):
        reset_chat()
        st.rerun()

collection = None
if mode == "Document Q&A":
    if uploaded is None:
        st.info("Upload a PDF in the sidebar to start asking questions about it.")
    else:
        embedder = get_embedder()
        try:
            with st.spinner("Reading the document..."):
                collection, n_chunks, is_new = ingest_pdf(
                    uploaded.getvalue(), uploaded.name, embedder
                )
            st.sidebar.success(f"{uploaded.name}: {n_chunks} chunks ready")
        except ValueError as e:
            st.sidebar.error(str(e))

for i, msg in enumerate(st.session_state.history):
    if msg["role"] == "system":
        continue
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for h in st.session_state.sources.get(i, []):
            st.caption(f"Source: {h['source']} p.{h['page']} (score {h['score']:.2f})")

can_chat = mode == "Chat" or collection is not None

if user_input := st.chat_input("Ask Cyrax anything...", disabled=not can_chat):
    st.session_state.history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    hits = []
    with st.chat_message("assistant"):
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
            for h in hits:
                st.caption(
                    f"Source: {h['source']} p.{h['page']} (score {h['score']:.2f})"
                )
        else:
            with st.spinner("Thinking..."):
                context = build_context(
                    st.session_state.history,
                    tokenizer,
                    model,
                    st.session_state.memory,
                )
                reply, n_tokens = generate_reply(tokenizer, model, context)
            st.markdown(reply)
            st.caption(f"prompt tokens: {n_tokens}")

    st.session_state.history.append({"role": "assistant", "content": reply})
    st.session_state.sources[len(st.session_state.history) - 1] = hits