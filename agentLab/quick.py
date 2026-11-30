import chromadb
from pathlib import Path

col = chromadb.PersistentClient(path=str(Path("chroma_local_db"))).get_collection("contract_local")
sample = col.get(limit=5, include=["metadatas"])
for m in sample["metadatas"]:
    print(m)