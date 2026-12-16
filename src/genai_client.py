"""Shared Gemini client configuration for bounded, retryable network calls."""

import os


DEFAULT_GEMINI_TIMEOUT_SECONDS = 360
DEFAULT_GEMINI_RETRY_ATTEMPTS = 2


def create_gemini_client(api_key: str):
    if not api_key:
        raise ValueError("A Gemini API key is required.")
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise ImportError("Install the project's `google-genai` dependency.") from exc

    timeout_seconds = float(os.getenv(
        "SCHOLARLENS_GEMINI_TIMEOUT_SECONDS",
        str(DEFAULT_GEMINI_TIMEOUT_SECONDS),
    ))
    retry_attempts = int(os.getenv("SCHOLARLENS_GEMINI_RETRY_ATTEMPTS", str(DEFAULT_GEMINI_RETRY_ATTEMPTS)))
    if timeout_seconds <= 0 or retry_attempts < 1:
        raise ValueError("Gemini timeout must be positive and retry attempts must be at least one.")

    http_options = types.HttpOptions(
        timeout=int(timeout_seconds * 1000),
        retry_options=types.HttpRetryOptions(
            attempts=retry_attempts,
            initial_delay=1.0,
            max_delay=8.0,
            exp_base=2.0,
            jitter=1.0,
            http_status_codes=[429, 500, 502, 503, 504],
        ),
    )
    return genai.Client(api_key=api_key, http_options=http_options)
