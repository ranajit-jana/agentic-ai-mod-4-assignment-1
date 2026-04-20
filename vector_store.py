from __future__ import annotations

import os
import re
import logging
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

load_dotenv()
logger = logging.getLogger(__name__)

FAQ_PATH = Path(__file__).parent / "faq.txt"
CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "techtrend_faq"
EMBEDDING_MODEL = "text-embedding-3-small"


def _parse_faq(path: Path) -> list[Document]:
    """Parse faq.txt into one Document per Q&A block."""
    text = path.read_text(encoding="utf-8")
    # Split on lines that start a new Q:
    blocks = re.split(r"\n(?=Q:)", text)
    docs = []
    for block in blocks:
        block = block.strip()
        if not block.startswith("Q:"):
            continue  # skip header comment lines
        match = re.match(r"Q:\s*(.+?)\nA:\s*(.+)", block, re.DOTALL)
        if not match:
            continue
        question = match.group(1).strip()
        answer = match.group(2).strip()
        docs.append(Document(
            page_content=f"Q: {question}\nA: {answer}",
            metadata={"question": question},
        ))
    logger.info("vector_store | parsed %d Q&A chunks from %s", len(docs), path.name)
    return docs


def get_vector_store() -> Chroma:
    """Return the persisted Chroma vector store (lazy-load, no re-embedding if already built)."""
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=os.getenv("OPENAI_API_KEY"),
    )
    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    return store


def populate_vector_store(force: bool = False) -> Chroma:
    """Embed FAQ chunks and persist to ChromaDB. Skips if already populated unless force=True."""
    store = get_vector_store()

    existing = store.get()
    if existing["ids"] and not force:
        logger.info("vector_store | already populated (%d docs) — skipping", len(existing["ids"]))
        return store

    docs = _parse_faq(FAQ_PATH)
    store.add_documents(docs)
    logger.info("vector_store | embedded and stored %d documents → %s", len(docs), CHROMA_DIR)
    return store


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    store = populate_vector_store(force=True)
    results = store.similarity_search("How do I reset my password?", k=2)
    print(f"\nTop 2 results for 'How do I reset my password?':")
    for i, doc in enumerate(results, 1):
        print(f"\n[{i}] {doc.page_content[:200]}...")
