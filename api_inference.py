"""Send a prompt to a hosted ModelLab model and return its reply and usage."""

from pathlib import Path
from time import perf_counter

from dotenv import dotenv_values
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, OpenAI


API_MODELS = {
    "luna": {
        "provider": "OpenAI",
        "model_id": "gpt-6-luna",
        "key_name": "OPENAI_API_KEY",
        "base_url": "https://api.openai.com/v1",
    },
    "deepseek": {
        "provider": "DeepSeek",
        "model_id": "deepseek-v4-pro",
        "key_name": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com",
    },
}
ENV_PATH = Path(__file__).resolve().with_name(".env")
TIMEOUT_SECONDS = 30


class APIInferenceError(RuntimeError):
    """A request failure that can be reported without exposing credentials."""


def generate_api_reply(model_name, prompt, max_new_tokens):
    return generate_hosted_reply(API_MODELS[model_name], prompt, max_new_tokens)


def generate_hosted_reply(config, prompt, max_new_tokens):
    """Reuse the same request and error handling for candidates and the judge."""
    provider = config["provider"]
    model_id = config["model_id"]
    key_name = config["key_name"]

    # Use each provider's fields for the same short, direct-answer request.
    if provider == "OpenAI":
        settings = {"max_completion_tokens": max_new_tokens, "reasoning_effort": "none"}
    else:
        settings = {
            "max_tokens": max_new_tokens,
            "extra_body": {"thinking": {"type": "disabled"}},
        }

    key = dotenv_values(ENV_PATH, interpolate=False).get(key_name)
    if not key or not key.strip():
        raise APIInferenceError(f"{provider}: fill in {key_name} in the repo's .env file.")

    # Make only one paid attempt. Time the complete client-observed request
    # and report failures without printing the provider's error body.
    with OpenAI(
        api_key=key.strip(), base_url=config["base_url"], timeout=TIMEOUT_SECONDS, max_retries=0
    ) as client:
        start = perf_counter()
        try:
            response = client.chat.completions.create(
                model=model_id, messages=[{"role": "user", "content": prompt}], **settings
            )
        except APITimeoutError:
            raise APIInferenceError(f"{provider}: request timed out after {TIMEOUT_SECONDS} s.") from None
        except APIConnectionError:
            raise APIInferenceError(f"{provider}: could not connect to the API.") from None
        except APIStatusError as error:
            raise APIInferenceError(f"{provider}: request failed (HTTP {error.status_code}).") from None
        except APIError:
            raise APIInferenceError(f"{provider}: the SDK could not complete the request.") from None
        elapsed = perf_counter() - start

    # Keep provider-specific token and cache fields for later cost analysis.
    choice = response.choices[0] if response.choices else None
    return {
        "provider": provider,
        "requested_model": model_id,
        "returned_model": response.model,
        "prompt": prompt,
        "request_settings": settings,
        "reply": choice.message.content if choice else None,
        "finish_reason": choice.finish_reason if choice else None,
        "elapsed_seconds": elapsed,
        "usage": response.usage.model_dump(exclude_none=True) if response.usage else None,
    }
