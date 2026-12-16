
import os
from langchain_pymupdf4llm import PyMuPDF4LLMLoader


def load_pdf_document(file_path):
    """
    Load a PDF file and extract its text page by page.

    Args:
        file_path (str): Path to the PDF file.

    Returns:
        list: List of LangChain Document objects containing
              page content and metadata.

    Raises:
        FileNotFoundError: If the PDF file does not exist.
        ValueError: If the PDF is empty or contains no extractable text.
        Exception: If PDF loading fails.
    """

    # Check whether the PDF file exists
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    try:
        # Initialize PDF loader in page-wise mode
        loader = PyMuPDF4LLMLoader(
            file_path=file_path,
            mode="page"
        )

        # Load PDF and extract page-wise content
        documents = loader.load()

        # Check whether PDF contains pages
        if not documents:
            raise ValueError("PDF contains no pages.")

        # Check whether PDF contains extractable text
        if not any(doc.page_content.strip() for doc in documents):
            raise ValueError("PDF contains no extractable text.")

        # Preserve source and page metadata
        for index, doc in enumerate(documents):
            doc.metadata.setdefault("source", file_path)
            doc.metadata.setdefault("page", index)

        return documents

    except (FileNotFoundError, ValueError):
        raise

    except Exception as e:
        raise Exception(f"Error loading PDF: {str(e)}") from e
