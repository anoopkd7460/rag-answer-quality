import streamlit as st

from src.generation.rag_service import RAGService
from src.ui.presentation import prepare_sources


st.set_page_config(
    page_title="RAG Answer Quality Lab",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 RAG Answer Quality Lab")
st.caption(
    "Ask questions and receive context-grounded answers "
    "from the AI/ML knowledge base."
)


@st.cache_resource
def get_rag_service(top_k):
    """Create and cache the RAG service for the selected top-k."""
    return RAGService(top_k=top_k)


with st.sidebar:
    st.header("Settings")
    top_k = st.slider(
        "Retrieved document chunks",
        min_value=1,
        max_value=20,
        value=5,
        help="Number of relevant chunks retrieved for each question.",
    )

    st.divider()
    st.markdown("**Technology stack**")
    st.markdown(
        "- Sentence Transformers\n"
        "- ChromaDB\n"
        "- Gemini API\n"
        "- Streamlit"
    )

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_sources(sources):
    prepared = prepare_sources(sources)

    if not prepared:
        st.info("No source documents were retrieved.")
        return

    with st.expander(f"Retrieved sources ({len(prepared)})"):
        for index, source in enumerate(prepared, start=1):
            st.markdown(f"**{index}. {source['label']}**")
            st.caption(f"Similarity: {source['similarity']}")
            if source["chunk_id"]:
                st.caption(f"Chunk ID: {source['chunk_id']}")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            if message.get("error"):
                st.error(message["content"])
            else:
                st.markdown(message["content"])

            if message.get("sources"):
                render_sources(message["sources"])


question = st.chat_input("Ask a question about machine learning, AI, or related topics...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving context and generating an answer..."):
                service = get_rag_service(top_k)
                result = service.ask(question)

            if result["generation_status"] == "success" and result["answer"]:
                answer = result["answer"]
                st.markdown(answer)

                if result["sources"]:
                    render_sources(result["sources"])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": result["sources"],
                    "error": False,
                })

            else:
                error_message = (
                    result.get("error")
                    or "The answer could not be generated."
                )
                st.error(error_message)

                if result["sources"]:
                    render_sources(result["sources"])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": result["sources"],
                    "error": True,
                })

        except Exception as exc:
            error_message = (
                f"Application error: {type(exc).__name__}: {exc}"
            )
            st.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message,
                "sources": [],
                "error": True,
            })

