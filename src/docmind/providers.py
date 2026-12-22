"""Factories for the pluggable pieces: chat model, embeddings, vector store."""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore

from .config import Settings


def build_llm(s: Settings) -> BaseChatModel:
    if s.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=s.llm_model, base_url=s.ollama_base_url, temperature=s.llm_temperature
        )
    if s.llm_provider == "huggingface":
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

        endpoint = HuggingFaceEndpoint(
            repo_id=s.llm_model,
            huggingfacehub_api_token=s.hf_api_token,
            temperature=max(s.llm_temperature, 0.01),  # HF rejects 0
            max_new_tokens=512,
        )
        return ChatHuggingFace(llm=endpoint)
    if s.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic  # pip install docmind[anthropic]

        return ChatAnthropic(
            model=s.llm_model, api_key=s.anthropic_api_key, temperature=s.llm_temperature
        )
    raise ValueError(f"Unknown provider {s.llm_provider}")


def build_embeddings(s: Settings) -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=s.embedding_model)


def build_vectorstore(s: Settings, embeddings: Embeddings) -> VectorStore:
    from langchain_chroma import Chroma

    return Chroma(
        collection_name=s.collection,
        embedding_function=embeddings,
        persist_directory=s.chroma_dir,
    )
