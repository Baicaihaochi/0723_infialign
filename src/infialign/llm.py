from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Mapping, Sequence

from .errors import ConfigurationError


class OpenAICompatibleClient:
    """Small dependency-free client for a local or remote chat-completions API."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        base_url = str(config.get("base_url", "")).rstrip("/")
        model = str(config.get("model", "")).strip()
        if not base_url or not model:
            raise ConfigurationError("LLM service configuration requires base_url and model")
        self.url = (
            base_url
            if base_url.endswith("/chat/completions")
            else f"{base_url}/chat/completions"
        )
        self.model = model
        self.api_key_env = str(config.get("api_key_env", "OPENAI_API_KEY"))
        self.timeout = float(config.get("timeout_seconds", 120))
        self.max_retries = int(config.get("max_retries", 3))
        if self.max_retries < 0:
            raise ConfigurationError("max_retries must be non-negative")

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float,
        max_tokens: int,
    ) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": list(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.api_key_env)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(self.url, data=payload, headers=headers, method="POST")
        last_error: Exception | None = None
        value: Any = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    value = json.loads(response.read().decode("utf-8"))
                break
            except (
                urllib.error.URLError,
                TimeoutError,
                json.JSONDecodeError,
            ) as error:
                last_error = error
                if attempt == self.max_retries:
                    raise RuntimeError(f"Chat-completions request failed: {error}") from error
                time.sleep(min(2**attempt, 8))
        if value is None:
            raise RuntimeError(f"Chat-completions request failed: {last_error}")
        try:
            return str(value["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError("Chat-completions response has an unexpected schema") from error


def complete_missing_responses(
    records: list[dict[str, Any]], config: Mapping[str, Any]
) -> list[str]:
    missing = [record for record in records if not str(record.get("response", "")).strip()]
    if not missing:
        return []
    if not bool(config.get("enabled", False)):
        return [str(record["id"]) for record in missing]

    client = OpenAICompatibleClient(config)
    system_prompt = str(
        config.get(
            "system_prompt",
            "Solve the problem carefully. Provide a complete reasoning trace and a concise final answer.",
        )
    )
    for record in missing:
        record["response"] = client.complete(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": str(record["problem"])},
            ],
            temperature=float(config.get("temperature", 0.6)),
            max_tokens=int(config.get("max_tokens", 32_768)),
        )
        record.setdefault("metadata", {})["response_generated"] = True
    return []
