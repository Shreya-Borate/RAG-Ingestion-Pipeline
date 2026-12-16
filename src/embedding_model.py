"""Factory for the project's Hugging Face sentence embedding model."""

from langchain_huggingface import HuggingFaceEmbeddings


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model(
    model_name: str = DEFAULT_MODEL_NAME,
) -> HuggingFaceEmbeddings:
    """Initialize and return a Hugging Face embedding model.

    Args:
        model_name: Hugging Face model ID or local model path. Defaults to
            ``sentence-transformers/all-MiniLM-L6-v2``.

    Returns:
        An initialized LangChain Hugging Face embeddings instance.
    """
    return HuggingFaceEmbeddings(model_name=model_name)
