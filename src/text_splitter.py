"""Split LangChain documents into overlapping text chunks."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents: list[Document]) -> list[Document]:
    """Split page documents into smaller documents while preserving metadata.

    Args:
        documents: LangChain ``Document`` objects, such as those returned by
            ``src.document_loader.load_pdf_document``.

    Returns:
        Chunk documents with each source document's metadata copied onto every
        chunk. Empty input returns an empty list.
    """
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    return splitter.split_documents(documents)
