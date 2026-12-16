"""Create a persistent Chroma vector store from LangChain documents."""

from langchain_chroma import Chroma
from langchain_core.documents import Document


PERSIST_DIRECTORY = "./chroma_db"
COLLECTION_NAME = "rag_documents"


def create_vector_store(documents: list[Document], embedding_model) -> Chroma:
    """Embed documents and store them with metadata in persistent Chroma.

    Args:
        documents: Document chunks to store, including their source metadata.
        embedding_model: Initialized LangChain embedding model.

    Returns:
        The initialized persistent Chroma vector store.

    Raises:
        ValueError: If ``documents`` is empty.
        RuntimeError: If Chroma cannot create or write the persistent store.
    """
    if not documents:
        raise ValueError("Cannot create a vector store from empty documents.")

    try:
        # Chroma persists each chunk's text, embedding, and metadata at this path.
        return Chroma.from_documents(
            documents=documents,
            embedding=embedding_model,
            persist_directory=PERSIST_DIRECTORY,
            collection_name=COLLECTION_NAME,
        )
    except Exception as exc:
        raise RuntimeError(f"Unable to create or write the Chroma store: {exc}") from exc
