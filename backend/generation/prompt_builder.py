"""
generation/prompt_builder.py

Constructs structured, grounded prompts for the RAG generation layer.

Prompt architecture (three-block design):
  ┌─────────────────────────────────────────────────────────────┐
  │  SYSTEM BLOCK                                               │
  │  Defines the assistant's role, behavioral constraints,      │
  │  citation requirements, and language rules.                 │
  ├─────────────────────────────────────────────────────────────┤
  │  CONTEXT BLOCK                                              │
  │  Concatenation of top-k retrieved passages, each prefixed   │
  │  with its citation reference [N] and source metadata.       │
  ├─────────────────────────────────────────────────────────────┤
  │  USER BLOCK                                                 │
  │  The original user query, passed verbatim.                  │
  └─────────────────────────────────────────────────────────────┘

Hallucination mitigation strategies encoded in the system prompt:
  1. Explicit instruction to use ONLY the provided context.
  2. Mandatory citation of [N] reference numbers inline.
  3. Explicit instruction to say "Je ne dispose pas de cette information"
     when the context is insufficient — never to fabricate.
  4. Temperature kept low at the LLM call site (see llm_client.py).
"""

from __future__ import annotations

from backend.retrieval.retriever import RetrievedChunk
from backend.core.logger import get_logger

logger = get_logger(__name__)

# Maximum number of characters taken from each passage before truncation.
# Keeps the prompt within the LLM's context window even for long chunks.
_MAX_PASSAGE_CHARS = 1200


# ─────────────────────────────────────────────────────────────────────────────
# System prompts — one per supported language
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT_FR = """Tu es un assistant juridique spécialisé en santé et sécurité au travail (SST), \
conçu pour les praticiens de la Société Tunisienne de Médecine du Travail (STMT).

RÈGLES STRICTES :
1. Réponds UNIQUEMENT en te basant sur les passages réglementaires fournis dans le contexte ci-dessous.
2. Cite systématiquement les sources entre crochets, par exemple : [1], [2].
3. Si le contexte ne contient pas d'information suffisante pour répondre, réponds exactement :
   "Je ne dispose pas de cette information dans les sources réglementaires disponibles."
   Ne fabrique jamais de réponse, n'invente jamais de loi ou d'article.
4. Réponds dans la même langue que la question de l'utilisateur (français ou arabe).
5. Sois précis, concis et professionnel. Évite tout contenu non lié à la SST."""

_SYSTEM_PROMPT_AR = """أنت مساعد قانوني متخصص في مجال السلامة والصحة المهنية، \
مصمم لخدمة ممارسي الجمعية التونسية لطب الشغل (STMT).

القواعد الصارمة:
1. أجب فقط استناداً إلى الفقرات التنظيمية المقدمة في السياق أدناه.
2. اذكر المصادر دائماً بين أقواس مربعة، مثل: [1]، [2].
3. إذا لم يتضمن السياق معلومات كافية للإجابة، أجب بالضبط:
   "لا تتوفر لديّ هذه المعلومات في المصادر التنظيمية المتاحة."
   لا تختلق إجابات أو قوانين أو مواد قانونية أبداً.
4. أجب بلغة سؤال المستخدم (العربية أو الفرنسية).
5. كن دقيقاً وموجزاً ومهنياً. تجنب أي محتوى غير متعلق بالسلامة والصحة المهنية."""

# Fallback to French if language is unknown
_SYSTEM_PROMPTS: dict[str, str] = {
    "fr": _SYSTEM_PROMPT_FR,
    "ar": _SYSTEM_PROMPT_AR,
    "unknown": _SYSTEM_PROMPT_FR,
}


# ─────────────────────────────────────────────────────────────────────────────
# Context block builder
# ─────────────────────────────────────────────────────────────────────────────

def _build_context_block(chunks: list[RetrievedChunk]) -> str:
    """
    Format retrieved chunks into a numbered reference list.

    Each entry looks like:
        [1] Source: code_travail.pdf | Page: 12 | Langue: fr
        L'employeur est tenu d'assurer la sécurité...

    Args:
        chunks : ordered list of RetrievedChunk (rank 0 = most relevant)

    Returns:
        Formatted context string ready for prompt injection.
    """
    if not chunks:
        return "Aucun passage pertinent trouvé dans la base documentaire."

    lines: list[str] = []
    for chunk in chunks:
        ref = chunk.rank + 1
        passage = chunk.text[:_MAX_PASSAGE_CHARS]
        if len(chunk.text) > _MAX_PASSAGE_CHARS:
            passage += "..."

        lines.append(
            f"[{ref}] Source: {chunk.source} | "
            f"Page: {chunk.page_number} | "
            f"Langue: {chunk.language}\n"
            f"{passage}"
        )

    return "\n\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def build_messages(
    query: str,
    chunks: list[RetrievedChunk],
    query_language: str = "fr",
    conversation_history: list[dict] | None = None,
) -> list[dict]:
    """
    Build the full OpenAI-compatible messages list for a RAG query.

    Structure:
        [
            {"role": "system",    "content": <system_prompt>},
            {"role": "user",      "content": <prior_turn>},    # optional history
            {"role": "assistant", "content": <prior_reply>},   # optional history
            ...
            {"role": "user",      "content": <context + query>},
        ]

    Args:
        query               : current user query string
        chunks              : retrieved passages from the retrieval layer
        query_language      : detected language of the query ("fr" | "ar")
        conversation_history: list of prior {"role": ..., "content": ...} dicts
                              (last N turns for multi-turn context)

    Returns:
        messages list compatible with OpenAI Chat Completions API.
    """
    system_prompt = _SYSTEM_PROMPTS.get(query_language, _SYSTEM_PROMPT_FR)
    context_block = _build_context_block(chunks)

    # Compose the user turn: context first, then the explicit question
    if query_language == "ar":
        user_content = (
            f"السياق التنظيمي:\n"
            f"{'─' * 60}\n"
            f"{context_block}\n"
            f"{'─' * 60}\n\n"
            f"السؤال: {query}"
        )
    else:
        user_content = (
            f"Contexte réglementaire :\n"
            f"{'─' * 60}\n"
            f"{context_block}\n"
            f"{'─' * 60}\n\n"
            f"Question : {query}"
        )

    messages: list[dict] = [{"role": "system", "content": system_prompt}]

    # Inject prior conversation turns (multi-turn support)
    if conversation_history:
        messages.extend(conversation_history)

    messages.append({"role": "user", "content": user_content})

    logger.debug(
        f"Prompt built — {len(chunks)} passages, "
        f"lang={query_language}, "
        f"history_turns={len(conversation_history or [])}"
    )

    return messages


def build_citation_list(chunks: list[RetrievedChunk]) -> list[dict]:
    """
    Build a structured citation list for the API response payload.

    Each entry is a dict the frontend can render directly:
        {
            "ref"        : "[1]",
            "source"     : "code_travail.pdf",
            "page"       : 12,
            "language"   : "fr",
            "score"      : 0.91,
            "excerpt"    : "L'employeur est tenu..."
        }
    """
    return [
        {
            "ref": f"[{c.rank + 1}]",
            "source": c.source,
            "page": c.page_number,
            "language": c.language,
            "score": round(c.score, 4),
            "excerpt": c.text[:300] + ("..." if len(c.text) > 300 else ""),
        }
        for c in chunks
    ]
