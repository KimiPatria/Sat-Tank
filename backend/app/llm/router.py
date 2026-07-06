"""Role-based LLM routing across two free-tier providers.

Each agent role has a provider preference chain; on rate limits or server
errors we retry once with backoff, then fall through to the next provider, so
one provider's free-tier limit never kills a run mid-investigation.

Deliberate choice: the CRITIC's primary provider differs from the
SYNTHESIZER's, so the report is never verified by the same model family that
wrote it — cross-provider verification decorrelates errors.
"""

import asyncio
import json
import re
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

import httpx

from app.config import get_settings

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class Role(str, Enum):
    PLANNER = "planner"
    ANALYST = "analyst"
    SYNTHESIZER = "synthesizer"
    CRITIC = "critic"
    VERIFIER = "verifier"  # independent re-derivation of the conclusion


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMError(Exception):
    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class AllProvidersFailed(Exception):
    pass


async def _call_groq(model: str, system: str, user: str, json_mode: bool, temperature: float) -> LLMResponse:
    key = get_settings().groq_api_key
    if not key:
        raise LLMError("GROQ_API_KEY not set", retryable=False)
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "max_tokens": 4096,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    async with httpx.AsyncClient(timeout=90) as client:
        resp = await client.post(
            GROQ_URL, json=body, headers={"Authorization": f"Bearer {key}"}
        )
    if resp.status_code == 429 or resp.status_code >= 500:
        raise LLMError(f"groq {resp.status_code}: {resp.text[:200]}", retryable=True)
    if resp.status_code != 200:
        raise LLMError(f"groq {resp.status_code}: {resp.text[:200]}", retryable=False)
    data = resp.json()
    usage = data.get("usage", {})
    return LLMResponse(
        text=data["choices"][0]["message"]["content"],
        provider="groq",
        model=model,
        input_tokens=usage.get("prompt_tokens", 0),
        output_tokens=usage.get("completion_tokens", 0),
    )


async def _call_gemini(model: str, system: str, user: str, json_mode: bool, temperature: float) -> LLMResponse:
    key = get_settings().gemini_api_key
    if not key:
        raise LLMError("GEMINI_API_KEY not set", retryable=False)
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": 4096},
    }
    if json_mode:
        body["generationConfig"]["responseMimeType"] = "application/json"
    async with httpx.AsyncClient(timeout=90) as client:
        resp = await client.post(
            GEMINI_URL.format(model=model), params={"key": key}, json=body
        )
    if resp.status_code == 429 or resp.status_code >= 500:
        raise LLMError(f"gemini {resp.status_code}: {resp.text[:200]}", retryable=True)
    if resp.status_code != 200:
        raise LLMError(f"gemini {resp.status_code}: {resp.text[:200]}", retryable=False)
    data = resp.json()
    try:
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts)
    except (KeyError, IndexError):
        raise LLMError(f"gemini malformed response: {str(data)[:200]}", retryable=False)
    usage = data.get("usageMetadata", {})
    return LLMResponse(
        text=text,
        provider="gemini",
        model=model,
        input_tokens=usage.get("promptTokenCount", 0),
        output_tokens=usage.get("candidatesTokenCount", 0),
    )


class LLMRouter:
    def __init__(self):
        s = get_settings()
        # (callable, model) preference chain per role.
        self.chains: dict[Role, list[tuple]] = {
            Role.PLANNER: [(_call_groq, s.groq_model_strong), (_call_gemini, s.gemini_model)],
            Role.ANALYST: [(_call_gemini, s.gemini_model), (_call_groq, s.groq_model_fast)],
            Role.SYNTHESIZER: [(_call_groq, s.groq_model_strong), (_call_gemini, s.gemini_model)],
            Role.CRITIC: [(_call_gemini, s.gemini_model), (_call_groq, s.groq_model_strong)],
            Role.VERIFIER: [(_call_gemini, s.gemini_model), (_call_groq, s.groq_model_strong)],
        }
        self.usage: dict[str, dict[str, int]] = {}

    @staticmethod
    def _provider_of(call) -> str:
        if call is _call_groq:
            return "groq"
        if call is _call_gemini:
            return "gemini"
        return getattr(call, "provider_name", call.__name__)  # test fakes

    def _record(self, resp: LLMResponse) -> None:
        u = self.usage.setdefault(resp.provider, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
        u["calls"] += 1
        u["input_tokens"] += resp.input_tokens
        u["output_tokens"] += resp.output_tokens

    async def complete(
        self,
        role: Role,
        system: str,
        user: str,
        json_mode: bool = False,
        temperature: float = 0.2,
        prefer_provider: str | None = None,
    ) -> LLMResponse:
        """prefer_provider reorders the role's chain so that provider is tried
        first (stable sort — the rest keeps its order). Used by cross-provider
        verification to route the check away from the model that wrote the
        report; fallback still applies if the preferred provider is down."""
        chain = self.chains[role]
        if prefer_provider:
            chain = sorted(chain, key=lambda cm: self._provider_of(cm[0]) != prefer_provider)
        errors = []
        for call, model in chain:
            for attempt in range(2):
                try:
                    resp = await call(model, system, user, json_mode, temperature)
                    self._record(resp)
                    return resp
                except LLMError as e:
                    errors.append(str(e))
                    if e.retryable and attempt == 0:
                        await asyncio.sleep(2.5)
                        continue
                    break  # non-retryable or retry exhausted -> next provider
                except httpx.HTTPError as e:
                    errors.append(f"network: {e}")
                    break
        raise AllProvidersFailed(f"all providers failed for {role.value}: {errors}")


def parse_json_response(text: str) -> dict:
    """Tolerant JSON extraction — models occasionally wrap JSON in fences/prose."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


@lru_cache
def get_router() -> LLMRouter:
    return LLMRouter()
