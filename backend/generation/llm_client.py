"""
generation/llm_client.py

LLM client abstraction supporting OpenAI and Mistral backends.

Design goals:
  - Single call site for all generation (generate_response)
  - Provider selected at runtime via settings.llm_provider
  - Low temperature (0.2) to minimise hallucination
  - Structured response: answer text + parsed citations + token usage
  - Graceful error handling — never propagates raw API exceptions to callers

Response schema returned by generate_response():
    {
        "answer"     : str   — the generated answer text
        "citations"  : list  — citation dicts from prompt_builder
        "model"      : str   — model identifier actually used
        "usage"      : dict  — {"prompt_tokens": N, "completion_tokens": M, "total_tokens": T}
        "error"      : str | None  — error message if generation failed
    }
"""

from __future__ import annotations

from backend.core.config import settings
from backend.core.logger import get_logger
from backend.generation.prompt_builder import build_messages, build_citation_list
from backend.retrieval.retriever import RetrievedChunk
from backend.etl.cleaning.text_cleaner import detect_language

logger = get_logger(__name__)

# Generation parameters — conservative settings to reduce hallucination
_TEMPERATURE = 0.2
_MAX_TOKENS = 1024


# ─────────────────────────────────────────────────────────────────────────────
# OpenAI backend
# ─────────────────────────────────────────────────────────────────────────────

def _call_openai(messages: list[dict]) -> dict:
    """
    Call the OpenAI Chat Completions API.

    Returns:
        {"text": str, "model": str, "usage": dict}
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise RuntimeError("openai package not installed. Run: pip install openai")

    client = OpenAI(api_key=settings.openai_api_key)

    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=messages,
        temperature=_TEMPERATURE,
        max_tokens=_MAX_TOKENS,
    )

    text = response.choices[0].message.content or ""
    usage = {
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
    }

    return {"text": text, "model": response.model, "usage": usage}


# ─────────────────────────────────────────────────────────────────────────────
# Mistral backend
# ─────────────────────────────────────────────────────────────────────────────

def _call_mistral(messages: list[dict]) -> dict:
    """
    Call the Mistral Chat API (compatible with mistralai SDK v1.x).

    Returns:
        {"text": str, "model": str, "usage": dict}
    """
    try:
        from mistralai import Mistral
    except ImportError:
        raise RuntimeError("mistralai package not installed. Run: pip install mistralai")

    client = Mistral(api_key=settings.mistral_api_key)

    response = client.chat.complete(
        model=settings.llm_model,
        messages=messages,          # plain dicts work directly with v1.x SDK
        temperature=_TEMPERATURE,
        max_tokens=_MAX_TOKENS,
    )

    text = response.choices[0].message.content or ""
    usage_obj = response.usage
    usage = {
        "prompt_tokens": getattr(usage_obj, "prompt_tokens", 0),
        "completion_tokens": getattr(usage_obj, "completion_tokens", 0),
        "total_tokens": getattr(usage_obj, "total_tokens", 0),
    }

    return {"text": text, "model": settings.llm_model, "usage": usage}


# ─────────────────────────────────────────────────────────────────────────────
# Groq backend (free tier — uses OpenAI-compatible API)
# ─────────────────────────────────────────────────────────────────────────────

def _call_groq(messages: list[dict]) -> dict:
    try:
        from openai import OpenAI
    except ImportError:
        raise RuntimeError("openai package not installed. Run: pip install openai")

    client = OpenAI(
        api_key=settings.groq_api_key,
        base_url="https://api.groq.com/openai/v1",
    )

    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=messages,
        temperature=_TEMPERATURE,
        max_tokens=_MAX_TOKENS,
    )

    text = response.choices[0].message.content or ""
    usage = {
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
    }

    return {"text": text, "model": response.model, "usage": usage}


# ─────────────────────────────────────────────────────────────────────────────
# Citation validator
# ─────────────────────────────────────────────────────────────────────────────

def _validate_citations(answer: str, num_chunks: int) -> list[str]:
    """
    Extract citation references present in the answer text.

    Returns a list of valid reference strings found, e.g. ["[1]", "[3]"].
    References pointing beyond the provided chunk count are flagged.
    """
    import re
    found = re.findall(r"\[\d+\]", answer)
    valid = []
    for ref in found:
        n = int(ref.strip("[]"))
        if 1 <= n <= num_chunks:
            valid.append(ref)
        else:
            logger.warning(
                f"Answer contains citation {ref} but only {num_chunks} "
                "passages were provided — possible hallucinated reference."
            )
    return valid


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def generate_response(
    query: str,
    chunks: list[RetrievedChunk],
    conversation_history: list[dict] | None = None,
) -> dict:
    """
    Full generation step: build prompt → call LLM → validate → return response.

    Args:
        query                : user query (French or Arabic)
        chunks               : ordered list of RetrievedChunk from retrieval layer
        conversation_history : optional prior turns for multi-turn conversation

    Returns:
        {
            "answer"    : str         — generated answer with inline citations
            "citations" : list[dict]  — structured citation list for the UI
            "model"     : str         — model identifier used
            "usage"     : dict        — token usage statistics
            "error"     : str | None  — error message if generation failed
        }
    """
    # Detect query language to select the correct system prompt
    query_language = detect_language(query)
    logger.info(
        f"Generating response | provider={settings.llm_provider} | "
        f"lang={query_language} | chunks={len(chunks)}"
    )

    # Build the messages list
    messages = build_messages(
        query=query,
        chunks=chunks,
        query_language=query_language,
        conversation_history=conversation_history,
    )

    # Call the selected LLM provider
    try:
        if settings.llm_provider == "openai":
            raw = _call_openai(messages)
        elif settings.llm_provider == "mistral":
            raw = _call_mistral(messages)
        elif settings.llm_provider == "groq":
            raw = _call_groq(messages)
        else:
            raise ValueError(
                f"Unknown LLM provider: '{settings.llm_provider}'. "
                "Set LLM_PROVIDER to 'openai', 'mistral', or 'groq' in .env"
            )
    except Exception as exc:
        logger.error(f"LLM call failed: {exc}")
        return {
            "answer": "",
            "citations": [],
            "model": settings.llm_model,
            "usage": {},
            "error": str(exc),
        }

    answer_text = raw["text"]

    # Validate that cited references exist in the provided context
    _validate_citations(answer_text, num_chunks=len(chunks))

    # Build structured citation list for the frontend
    citations = build_citation_list(chunks)

    logger.info(
        f"Generation complete | model={raw['model']} | "
        f"tokens={raw['usage'].get('total_tokens', '?')}"
    )

    return {
        "answer": answer_text,
        "citations": citations,
        "model": raw["model"],
        "usage": raw["usage"],
        "error": None,
    }
