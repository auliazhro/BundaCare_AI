"""Shared Groq structured-output call for the LLM advisors (Agent 3, Agent 5).

Returns None (never raises) when Groq is not configured or fails, so each advisor
can fall back to its static template and the graph never crashes.
"""
import logging
import os

from langchain_groq import ChatGroq
from pydantic import BaseModel

from src.config import GROQ_MAX_RETRIES, GROQ_TEMPERATURE, GROQ_TIMEOUT_SECONDS


logger = logging.getLogger(__name__)


def llm_enabled(config: dict | None) -> bool:
    """Read the per-run switch graph.invoke(..., config={"configurable": {"use_llm": False}})."""
    return bool(((config or {}).get("configurable") or {}).get("use_llm", True))


def invoke_structured(schema: type[BaseModel], system_prompt: str, user_prompt: str) -> dict | None:
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL")
    if not api_key or not model:
        return None
    try:
        llm = ChatGroq(
            model=model,
            api_key=api_key,
            temperature=GROQ_TEMPERATURE,
            timeout=GROQ_TIMEOUT_SECONDS,
            max_retries=GROQ_MAX_RETRIES,
        ).with_structured_output(schema)
        result = llm.invoke([("system", system_prompt), ("human", user_prompt)])
        return result.model_dump()
    except Exception:  # LLM/network/parse failure -> caller uses its template
        logger.warning("Panggilan Groq gagal (%s); memakai template.", schema.__name__, exc_info=True)
        return None
