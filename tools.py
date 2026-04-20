from __future__ import annotations

import logging
from langchain_core.tools import tool
from database import get_history
from vector_store import get_vector_store

logger = logging.getLogger(__name__)


@tool
def fetch_user_history(user_id: str) -> str:
    """Fetch the past support query history for a given user_id from the database.
    Use this when the user references a previous issue or asks about past interactions."""
    records = get_history(user_id)
    logger.info("fetch_user_history | user_id=%s | records_found=%d", user_id, len(records))
    if not records:
        return f"No previous support history found for user '{user_id}'."
    lines = [f"{i+1}. Query: {r['query']} → Resolution: {r['resolution']} (on {r['timestamp'][:10]})"
             for i, r in enumerate(records)]
    return "Past support history:\n" + "\n".join(lines)


@tool
def search_faq(query: str) -> str:
    """Search the TechTrend FAQ knowledge base for answers to customer questions.
    Use this for any product-related question before generating a response from scratch."""
    store = get_vector_store()
    results = store.similarity_search(query, k=3)
    logger.info("search_faq | query=%r | results=%d", query[:60], len(results))
    if not results:
        return "No relevant FAQ entries found."
    sections = [f"[{i+1}] {doc.page_content}" for i, doc in enumerate(results)]
    return "Relevant FAQ entries:\n\n" + "\n\n".join(sections)


ALL_TOOLS = [fetch_user_history, search_faq]
