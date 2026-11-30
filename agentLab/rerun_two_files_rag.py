import csv
from pathlib import Path
import chromadb

from llm import chat, embed

BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "testset.csv"
CHROMA_PATH = BASE_DIR / "chroma_local_db"
COLLECTION_NAME = "contract_local"
OUT_CSV = BASE_DIR / "two_files_rag_rerun.csv"
TOP_K_PER_FILE = 3

INSTRUCTION = "Answer only from the text below. If the answer is not there, say NOT FOUND."


def query_file_chunks(collection, q_vec: list[float], filename: str, top_k: int = 3):
    res = collection.query(
        query_embeddings=[q_vec],
        n_results=top_k,
        where={"source_filename": filename},
    )
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    return list(zip(docs, metas or []))


def main():
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_collection(name=COLLECTION_NAME)

    rows_out = []
    with INPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            status = (row.get("status") or "").strip().lower()
            if status == "skipped" or (row.get("type") or "").strip() != "two_files":
                continue

            q_vec = embed([f"search_query: {row['question']}"])[0]
            files = [x.strip() for x in (row.get("source_file") or "").split(";") if x.strip()]

            chunks_formatted = []
            page_tags = []

            for fname in files:
                hits = query_file_chunks(collection, q_vec, fname, top_k=TOP_K_PER_FILE)
                for doc, meta in hits:
                    meta = meta or {}
                    src = str(meta.get("source_filename") or fname)
                    pg = str(meta.get("page_number") or "?")
                    page_tags.append(f"{src}:{pg}")
                    chunks_formatted.append(f"[{src} | page {pg}]\n{doc}")

            context_text = "\n\n---\n\n".join(chunks_formatted)
            prompt = f"{INSTRUCTION}\n\nText:\n{context_text}\n\nQuestion: {row['question']}"
            answer = chat([{"role": "user", "content": prompt}], temperature=0).strip()

            out_row = {
                "id": row["id"],
                "source_file": row["source_file"],
                "question": row["question"],
                "expected_answer": row["expected_answer"],
                "model_answer": answer,
                "retrieved_pages": "|".join(page_tags),
                "manual_rag_ok": "",
            }
            rows_out.append(out_row)
            print(f"ID {row['id']} | pages={out_row['retrieved_pages']} | ans={answer[:90]}")

    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "source_file",
                "question",
                "expected_answer",
                "model_answer",
                "retrieved_pages",
                "manual_rag_ok",
            ],
        )
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"\nSaved {len(rows_out)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()