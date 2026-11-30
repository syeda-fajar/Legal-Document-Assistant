import json
import sys
from io import BytesIO
from pathlib import Path
import chromadb
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm import embed
from services.pdf_processor import extract_text_from_pdf, chunk_text_with_metadata

PDF_FILES = [
    "contract.pdf",
    "service_agreement.pdf",
    "nda.pdf",
    "lease.pdf",
]
CHROMA_PATH = BASE_DIR / "chroma_local_db"
COLLECTION_NAME = "contract_local"
PAGES_STORE_PATH = BASE_DIR / "pages_store.json"


def main():
    pages_store = {}
    all_raw_docs = []
    all_metadatas = []
    all_ids = []

    for filename in PDF_FILES:
        pdf_path = PROJECT_ROOT / filename
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found at: {pdf_path}")

        # 1. Save exact per-page text for get_page()
        reader = PdfReader(str(pdf_path))
        for page_num, page_obj in enumerate(reader.pages, start=1):
            pages_store[f"{pdf_path.name}::{page_num}"] = (
                page_obj.extract_text() or ""
            ).strip()

        # 2. Extract and chunk text for vector search
        with pdf_path.open("rb") as f:
            pdf_bytes = BytesIO(f.read())

        full_text, page_boundaries = extract_text_from_pdf(pdf_bytes)
        chunks = chunk_text_with_metadata(
            full_text,
            page_boundaries,
            filename=pdf_path.name,
        )

        if not chunks:
            raise ValueError(f"No chunks produced from {pdf_path.name}")

        stem = pdf_path.stem
        for i, c in enumerate(chunks):
            meta = c["metadata"]
            all_raw_docs.append(c["document"])
            all_metadatas.append(meta)
            all_ids.append(f"{stem}_p{meta['page_number']}_{i}")

    with PAGES_STORE_PATH.open("w", encoding="utf-8") as pf:
        json.dump(pages_store, pf, ensure_ascii=False, indent=2)

    prefixed_docs = [f"search_document: {doc}" for doc in all_raw_docs]
    vectors = embed(prefixed_docs)

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    existing = [col.name for col in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(name=COLLECTION_NAME)
    collection.add(
        ids=all_ids,
        documents=all_raw_docs,
        metadatas=all_metadatas,
        embeddings=vectors,
    )

    print(
        f"Saved {len(pages_store)} pages to {PAGES_STORE_PATH} and indexed "
        f"{len(all_raw_docs)} chunks from {len(PDF_FILES)} PDFs into '{COLLECTION_NAME}'."
    )


if __name__ == "__main__":
    main()