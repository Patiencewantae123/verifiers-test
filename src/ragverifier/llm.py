import hashlib
import json
import os
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


class CachedChatClient:
    def __init__(
        self,
        model_env: str,
        base_url_env: str,
        api_key_env: str,
        cache_path: Path,
        timeout_seconds: float = 120,
    ) -> None:
        self.model = os.getenv(model_env)
        self.api_key = os.getenv(api_key_env)
        self.base_url = os.getenv(base_url_env, "https://api.openai.com/v1").rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.cache_path) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS responses "
                "(cache_key TEXT PRIMARY KEY, response TEXT NOT NULL, usage_json TEXT)"
            )
        self.usage: list[dict[str, Any]] = []
        self.fresh_calls = 0  # requests answered by the server, not the cache (for timing)

    def complete_json(self, system: str, user: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if not self.model or not self.api_key:
            raise RuntimeError(
                "LLM credentials are required: set the configured model and API-key "
                "environment variables before tagging unresolved cases or running the judge."
            )
        request = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        cache_key = hashlib.sha256(
            json.dumps(request, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        with sqlite3.connect(self.cache_path) as connection:
            row = connection.execute(
                "SELECT response, usage_json FROM responses WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row:
            usage = json.loads(row[1]) if row[1] else {}
            self.usage.append(usage)
            return json.loads(row[0]), usage

        payload = json.dumps(request).encode("utf-8")
        http_request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as error:
            raise RuntimeError(f"LLM API request failed: {error}") from error
        try:
            content = body["choices"][0]["message"]["content"]
            result = json.loads(content)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise RuntimeError("LLM API returned an invalid JSON completion.") from error
        usage = body.get("usage", {})
        with sqlite3.connect(self.cache_path) as connection:
            connection.execute(
                "INSERT OR REPLACE INTO responses(cache_key, response, usage_json) "
                "VALUES (?, ?, ?)",
                (cache_key, json.dumps(result), json.dumps(usage)),
            )
        self.usage.append(usage)
        self.fresh_calls += 1
        time.sleep(0.05)
        return result, usage
