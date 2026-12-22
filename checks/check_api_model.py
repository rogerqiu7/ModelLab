"""Send one paid request to the selected hosted model and record the result."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from dotenv import dotenv_values
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, OpenAI


ROOT = Path(__file__).resolve().parents[1]
PROMPT = "Reply with exactly ModelLab OK."
OUTPUT_LIMIT = 32
TIMEOUT_SECONDS = 30


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("luna", "deepseek"), required=True)
    args = parser.parse_args()

    # Both providers use Chat Completions. The output cap and reasoning
    # settings use each provider's own request fields.
    if args.model == "luna":
        provider = "OpenAI"
        model_id = "gpt-6-luna"
        key_name = "OPENAI_API_KEY"
        base_url = "https://api.openai.com/v1"
        settings = {"max_completion_tokens": OUTPUT_LIMIT, "reasoning_effort": "none"}
    else:
        provider = "DeepSeek"
        model_id = "deepseek-v4-pro"
        key_name = "DEEPSEEK_API_KEY"
        base_url = "https://api.deepseek.com"
        settings = {
            "max_tokens": OUTPUT_LIMIT,
            "extra_body": {"thinking": {"type": "disabled"}},
        }

    # Read the repo's .env explicitly so keys stay out of commands and logs.
    key = dotenv_values(ROOT / ".env", interpolate=False).get(key_name)
    if not key or not key.strip():
        raise SystemExit(f"{provider}: fill in {key_name} in the repo's .env file.")

    print(f"Sending one smoke request to {provider} ({model_id})...", flush=True)
    started_at = datetime.now(timezone.utc)
    with OpenAI(
        api_key=key.strip(), base_url=base_url, timeout=TIMEOUT_SECONDS, max_retries=0
    ) as client:
        # Measure the full client-observed request. Surface error type and
        # status without echoing provider error bodies that might contain keys.
        start = perf_counter()
        try:
            response = client.chat.completions.create(
                model=model_id, messages=[{"role": "user", "content": PROMPT}], **settings
            )
        except APITimeoutError:
            raise SystemExit(f"{provider}: request timed out after {TIMEOUT_SECONDS} s.") from None
        except APIConnectionError:
            raise SystemExit(f"{provider}: could not connect to the API.") from None
        except APIStatusError as error:
            raise SystemExit(f"{provider}: request failed (HTTP {error.status_code}).") from None
        except APIError:
            raise SystemExit(f"{provider}: the SDK could not complete the request.") from None
        elapsed = perf_counter() - start

    # Record the actual reply and the provider's usage fields for this run.
    choice = response.choices[0] if response.choices else None
    reply = choice.message.content if choice else None
    usage = response.usage.model_dump(exclude_none=True) if response.usage else None
    passed = bool(reply and reply.strip() and usage)
    run_id = f"{started_at:%Y%m%dT%H%M%S}-{args.model}-{uuid4().hex[:8]}"
    record = {
        "run_id": run_id,
        "started_at_utc": started_at.isoformat(),
        "provider": provider,
        "requested_model": model_id,
        "returned_model": response.model,
        "prompt": PROMPT,
        "request_settings": settings,
        "reply": reply,
        "finish_reason": choice.finish_reason if choice else None,
        "elapsed_seconds": elapsed,
        "usage": usage,
        "passed": passed,
    }
    result_dir = ROOT / "results" / "api_smoke"
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / f"{run_id}.json"
    result_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    print(f"Returned model: {response.model}")
    print(f"Reply: {reply!r}")
    print(f"Elapsed: {elapsed:.3f} s")
    print(f"Token usage: {json.dumps(usage)}")
    print(f"Saved: {result_path.relative_to(ROOT)}")
    if not passed:
        raise SystemExit(f"{provider}: smoke check failed because reply text or usage is missing.")
    print(f"{provider} smoke check: OK")


if __name__ == "__main__":
    main()
