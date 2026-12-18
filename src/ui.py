"""Streamlit chat UI. Run from the project root:  python -m streamlit run src/ui.py"""
from uuid import uuid4

import streamlit as st

from src.graph.graph import build_graph

st.set_page_config(page_title="Research Assistant")
st.title("Research Assistant")

@st.cache_resource
def get_graph():
    return build_graph(long_term_memory=False)

graph = get_graph()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid4())
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("Ask a question", submit_mode="disable"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                result = graph.invoke(
                    {"question": question},
                    {"configurable": {"thread_id": st.session_state.thread_id}},
                )
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()
        st.markdown(result["answer"])

    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "trace": result["trace"]}
    )