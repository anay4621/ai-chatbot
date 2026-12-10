import streamlit as st
from persona import check_identity, SYSTEM_PROMPT
from llm import load_model, generate_reply

st.set_page_config(page_title="Cyrax", page_icon="🤖")
st.title("Cyrax")
st.caption("An open-source LLM chatbot built from scratch")


@st.cache_resource
def get_model():
    return load_model()


tokenizer, model = get_model()

if "history" not in st.session_state:
    st.session_state.history = [{"role": "system", "content": SYSTEM_PROMPT}]

for msg in st.session_state.history:
    if msg["role"] != "system":
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

if user_input := st.chat_input("Ask Cyrax anything..."):
    st.session_state.history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        canned = check_identity(user_input)
        if canned:
            reply = canned
            st.markdown(reply)
        else:
            with st.spinner("Thinking..."):
                reply, n_tokens = generate_reply(
                    tokenizer, model, st.session_state.history
                )
            st.markdown(reply)
            st.caption(f"prompt tokens: {n_tokens}")

    st.session_state.history.append({"role": "assistant", "content": reply})