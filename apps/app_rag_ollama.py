from pathlib import Path
import hashlib
import inspect
import os

import streamlit as st
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "RAG FILES"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "rag_pdf_collection"

# Facilita a troca futura de modelos locais do Ollama.
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "gemma4:latest")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "embeddinggemma:latest")
LLM_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.2"))
LLM_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "1024"))
OLLAMA_REASONING = os.getenv("OLLAMA_REASONING", "false").lower() == "true"


st.set_page_config(page_title="RAG com PDFs", page_icon="📚", layout="centered")
st.title("Chat RAG com PDFs locais")
st.write("Faça perguntas com base nos PDFs presentes na pasta `src/RAG FILES`.")


def list_pdf_files() -> list[Path]:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(PDF_DIR.glob("*.pdf"))


def build_documents(pdf_files: list[Path]) -> list[Document]:
    documents: list[Document] = []
    for pdf_file in pdf_files:
        loader = PyPDFLoader(str(pdf_file))
        documents.extend(loader.load())
    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    return text_splitter.split_documents(documents)


def docs_to_string(docs: list[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def build_pdf_signature(pdf_files: list[Path]) -> str:
    signature_base = "|".join(
        f"{pdf_file.name}:{pdf_file.stat().st_mtime_ns}:{pdf_file.stat().st_size}"
        for pdf_file in pdf_files
    )
    return hashlib.sha256(signature_base.encode("utf-8")).hexdigest()


@st.cache_resource(show_spinner=False)
def load_llm(model_name: str, base_url: str) -> ChatOllama:
    llm_kwargs = {
        "model": model_name,
        "base_url": base_url,
        "temperature": LLM_TEMPERATURE,
        "num_predict": LLM_NUM_PREDICT,
    }

    # Quando suportado, desligamos o reasoning para evitar respostas finais vazias
    # em modelos como qwen3.5 que podem gastar toda a cota "pensando".
    if "reasoning" in inspect.signature(ChatOllama).parameters:
        llm_kwargs["reasoning"] = OLLAMA_REASONING

    return ChatOllama(**llm_kwargs)


@st.cache_resource(show_spinner=False)
def load_embeddings(model_name: str, base_url: str) -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=model_name,
        base_url=base_url,
    )


@st.cache_resource(show_spinner=False)
def build_vector_store(
    pdf_signature: str,
    pdf_paths: tuple[str, ...],
    embedding_model: str,
    base_url: str,
) -> Chroma:
    del pdf_signature
    pdf_files = [Path(path) for path in pdf_paths]
    documents = build_documents(pdf_files)
    splits = split_documents(documents)
    embeddings = load_embeddings(embedding_model, base_url)

    vector_store = Chroma(
        collection_name=f"{COLLECTION_NAME}_{embedding_model.replace(':', '_').replace('/', '_')}",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    existing_ids = vector_store.get().get("ids", [])
    if existing_ids:
        vector_store.delete(ids=existing_ids)

    ids = [f"chunk-{index}" for index in range(len(splits))]
    vector_store.add_documents(documents=splits, ids=ids)
    return vector_store


def create_rag_chain(vector_store: Chroma, chat_history: StreamlitChatMessageHistory):
    llm = load_llm(OLLAMA_CHAT_MODEL, OLLAMA_BASE_URL)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Voce e um assistente que responde apenas com base no contexto recuperado dos PDFs. "
                "Responda sempre em portugues, de forma clara e objetiva. "
                "Se a resposta nao estiver no contexto, diga isso explicitamente.",
            ),
            MessagesPlaceholder(variable_name="history"),
            (
                "human",
                "Contexto:\n{context}\n\nPergunta: {question}",
            ),
        ]
    )

    def retrieve_context(payload: dict) -> str:
        question = payload["question"]
        retriever = vector_store.as_retriever(search_kwargs={"k": 4})
        docs = retriever.invoke(question)
        return docs_to_string(docs)

    chain = {
        "context": RunnableLambda(retrieve_context),
        "question": RunnableLambda(lambda payload: payload["question"]),
        "history": RunnableLambda(lambda payload: payload.get("history", [])),
    } | prompt | llm

    return RunnableWithMessageHistory(
        chain,
        lambda session_id: chat_history,
        input_messages_key="question",
        history_messages_key="history",
    )


def extract_response_text(response: AIMessage | str) -> str:
    if isinstance(response, str):
        return response.strip()

    content = response.content
    if isinstance(content, str) and content.strip():
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        if parts:
            return "\n".join(parts)

    reasoning_text = (getattr(response, "additional_kwargs", {}) or {}).get("reasoning_content")
    if isinstance(reasoning_text, str) and reasoning_text.strip():
        return reasoning_text.strip()

    return (
        "O modelo nao retornou uma resposta final. "
        "Tente aumentar OLLAMA_NUM_PREDICT ou manter OLLAMA_REASONING=false."
    )


pdf_files = list_pdf_files()

with st.sidebar:
    st.subheader("Base RAG")
    st.write(f"Pasta monitorada: `{PDF_DIR.name}`")
    st.caption(f"LLM Ollama: {OLLAMA_CHAT_MODEL}")
    st.caption(f"Embedding Ollama: {OLLAMA_EMBEDDING_MODEL}")
    if pdf_files:
        st.write(f"PDFs encontrados: {len(pdf_files)}")
        for pdf_file in pdf_files:
            st.caption(pdf_file.name)
    else:
        st.warning("Nenhum PDF encontrado. Adicione arquivos em `src/RAG FILES`.")

    if st.button("Recarregar base vetorial"):
        build_vector_store.clear()
        st.cache_resource.clear()
        st.rerun()


if "chat_history" not in st.session_state:
    st.session_state.chat_history = StreamlitChatMessageHistory(key="rag_chat_messages")

if len(st.session_state.chat_history.messages) == 0:
    st.session_state.chat_history.add_ai_message(
        "Envie sua pergunta e eu responderei com base nos PDFs da pasta RAG FILES."
    )


if not pdf_files:
    for msg in st.session_state.chat_history.messages:
        st.chat_message(msg.type).write(msg.content)
    st.stop()


pdf_signature = build_pdf_signature(pdf_files)
pdf_paths = tuple(str(pdf_file) for pdf_file in pdf_files)

with st.spinner("Preparando a base RAG..."):
    st.session_state.vector_store = build_vector_store(
        pdf_signature,
        pdf_paths,
        OLLAMA_EMBEDDING_MODEL,
        OLLAMA_BASE_URL,
    )
    conversational_rag_chain = create_rag_chain(
        st.session_state.vector_store,
        st.session_state.chat_history,
    )


for msg in st.session_state.chat_history.messages:
    st.chat_message(msg.type).write(msg.content)


if user_input := st.chat_input("Pergunte algo sobre os PDFs..."):
    st.chat_message("human").write(user_input)

    with st.spinner("Buscando resposta nos documentos..."):
        config = {"configurable": {"session_id": "rag_streamlit_session"}}
        response = conversational_rag_chain.invoke({"question": user_input}, config=config)

    st.chat_message("ai").write(extract_response_text(response))
