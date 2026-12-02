"""Configurable client for the supplied offline mock and optional OpenAI-compatible endpoint."""
import os, time
import requests
import mock_llm

BASE_DELAY = 0.05
MODEL = "openai/gpt-4o-mini"
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"
RECOVERED_RATE_LIMITS = 0
LAST_FINISH_REASON = None


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send a chat request, retrying only HTTP 429 up to three times."""
    global RECOVERED_RATE_LIMITS, LAST_FINISH_REASON
    payload = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    live = os.getenv("LLM_MODE", "mock").lower() == "live"
    key = os.getenv("LLM_API_KEY", "") if live else "offline-mock-token"
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    for retry_number in range(4):
        if live:
            response = requests.post(os.getenv("LLM_URL", LIVE_URL), headers=headers, json=payload, timeout=60)
        else:
            response = mock_llm.post(mock_llm.URL, headers=headers, json=payload)
        if response.status_code == 200:
            body = response.json()
            LAST_FINISH_REASON = body["choices"][0].get("finish_reason")
            return body["choices"][0]["message"]["content"]
        if response.status_code == 429 and retry_number < 3:
            RECOVERED_RATE_LIMITS += 1
            time.sleep(BASE_DELAY * (2 ** retry_number))
            continue
        detail = response.json().get("error", {}).get("message", response.text)
        raise RuntimeError(f"Chat request failed with HTTP {response.status_code}: {detail}")
    raise RuntimeError("Chat request failed after 3 retries for HTTP 429")


def reset_rate_limit_counter():
    """Reset this client's recovered-rate-limit count for a fresh demonstration."""
    global RECOVERED_RATE_LIMITS
    RECOVERED_RATE_LIMITS = 0
