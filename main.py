"""Load, split, embed, and persist a PDF's chunks in Chroma."""

from pathlib import Path

from src.document_loader import load_pdf_document
from src.embedding_model import get_embedding_model
from src.text_splitter import split_documents
from src.vector_store import PERSIST_DIRECTORY, create_vector_store


# Resolve the sample PDF relative to the project root.
BASE_DIR = Path(__file__).resolve().parent
file_path = BASE_DIR / "documents" / "svm_study_material.pdf"

try:
    # Connect the pipeline: PDF pages -> chunks -> embeddings -> persistent Chroma.
    documents = load_pdf_document(str(file_path))
    chunks = split_documents(documents)
    if not chunks:
        raise ValueError("No text chunks were produced from the PDF.")

    embedding_model = get_embedding_model()
    vector_store = create_vector_store(chunks, embedding_model)

    print("Number of stored chunks:", len(chunks))
    print(f"Successfully stored chunks in {PERSIST_DIRECTORY}.")

except FileNotFoundError as exc:
    print("File Error:", exc)
except ValueError as exc:
    print("PDF or input error:", exc)
except Exception as exc:
    print("Pipeline or storage error:", exc)
