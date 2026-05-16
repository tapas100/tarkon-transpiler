"""
Async LLM client — OpenAI-compatible endpoint (Ollama / Together / etc).
Never raises. Returns None on any error.
"""
import logging
from typing import Optional

import httpx

from .config import settings
from .models import TranspileRequest

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT_TEMPLATE = """\
You are an educational speech normalizer for an AI tutoring app used by Indian students aged 10-18.
Your job: convert raw, messy speech transcripts into clean, structured English queries.

Rules:
1. Fix grammar and spelling
2. Restore punctuation
3. Translate Hinglish/Tanglish to English
4. Resolve vague references using the context below
5. Keep the student's intent exactly — do NOT add information
6. Output ONLY the cleaned query — no explanation, no prefix, no quotes

Context:
- Subject: {subject}
- Topic: {topic}
- Grade: {grade_level}
- Recent topics: {recent_topics}

Raw input: "{raw_text}"

Output the cleaned query only:\
"""


class LLMClient:
    def __init__(self) -> None:
        self._client = httpx.AsyncClient(
            base_url=settings.LLM_URL,
            timeout=settings.LLM_TIMEOUT_S,
        )

    async def transpile(self, raw: str, context: TranspileRequest) -> Optional[str]:
        """Call LLM to produce a clean structured query. Returns None on failure."""
        prompt = _SYSTEM_PROMPT_TEMPLATE.format(
            subject=context.subject or "general",
            topic=context.topic or "current lesson",
            grade_level=context.grade_level or "unknown",
            recent_topics=", ".join(context.recent_topics) or "none",
            raw_text=raw,
        )
        try:
            resp = await self._client.post(
                "/chat/completions",
                json={
                    "model": settings.LLM_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": settings.LLM_MAX_TOKENS,
                    "temperature": 0.1,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            result = data["choices"][0]["message"]["content"].strip()
            return result if result else None
        except Exception as exc:
            logger.warning("LLM call failed: %s", exc)
            return None

    async def aclose(self) -> None:
        await self._client.aclose()


llm_client = LLMClient()
