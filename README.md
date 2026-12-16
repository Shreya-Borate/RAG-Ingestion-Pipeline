# PDF RAG Ingestion Pipeline

A small Python project that reads a PDF, splits its pages into overlapping text chunks, creates Hugging Face embeddings, and saves the chunks and metadata in a persistent Chroma collection.

## Pipeline

1. **PDF loading** — `src/document_loader.py` uses `PyMuPDF4LLMLoader` in page mode and keeps page and source metadata.
2. **Text splitting** — `src/text_splitter.py` uses `RecursiveCharacterTextSplitter` with a 500-character chunk size and 50-character overlap.
3. **Embeddings** — `src/embedding_model.py` initializes `sentence-transformers/all-MiniLM-L6-v2` through LangChain's Hugging Face integration.
4. **Vector storage** — `src/vector_store.py` embeds the chunks and stores them in the `rag_documents` Chroma collection under `./chroma_db`.

This project currently ingests documents only. It does not implement retrieval or similarity search.

## Requirements

- Python 3.10 or newer
- The packages in `requirements.txt`
- `langchain-pymupdf4llm` for the PDF loader

The PDF loader package is currently imported by the project but is not listed in `requirements.txt`. Install it explicitly:

```bash
python -m pip install -r requirements.txt
python -m pip install langchain-pymupdf4llm
```

## Run

The example PDF is `documents/svm_study_material.pdf`. From the project root, run:

```bash
python main.py
```

The script loads and splits the PDF, initializes the embedding model, and writes the chunks to Chroma. On the first run, the embedding model may be downloaded. The script prints the number of stored chunks and confirms the Chroma storage directory after a successful write.

## Project layout

```text
.
├── documents/
│   └── svm_study_material.pdf
├── src/
│   ├── document_loader.py
│   ├── text_splitter.py
│   ├── embedding_model.py
│   └── vector_store.py
├── main.py
└── requirements.txt
```

`chroma_db/` is created in the current working directory when the pipeline writes to Chroma.
