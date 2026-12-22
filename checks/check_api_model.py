"""Send one paid request to the selected hosted model and record the result."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from api_inference import APIInferenceError, API_MODELS, generate_api_reply


ROOT = Path(__file__).resolve().parents[1]
PROMPT = "Reply with exactly ModelLab OK."
OUTPUT_LIMIT = 32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=API_MODELS, required=True)
    args = parser.parse_args()

    config = API_MODELS[args.model]
    provider = config["provider"]
    print(f"Checking {provider} ({config['model_id']})...", flush=True)
    started_at = datetime.now(timezone.utc)
    try:
        result = generate_api_reply(args.model, PROMPT, OUTPUT_LIMIT)
    except APIInferenceError as error:
        raise SystemExit(str(error)) from None

    # This is a connection check. A usable reply and usage are enough to pass.
    reply = result["reply"]
    usage = result["usage"]
    passed = bool(reply and reply.strip() and usage)
    run_id = f"{started_at:%Y%m%dT%H%M%S}-{args.model}-{uuid4().hex[:8]}"
    record = {
        "run_id": run_id,
        "started_at_utc": started_at.isoformat(),
        **result,
        "passed": passed,
    }
    result_dir = ROOT / "results" / "api_smoke"
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / f"{run_id}.json"
    result_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    print(f"Returned model: {result['returned_model']}")
    print(f"Reply: {reply!r}")
    print(f"Elapsed: {result['elapsed_seconds']:.3f} s")
    print(f"Token usage: {json.dumps(usage)}")
    print(f"Saved: {result_path.relative_to(ROOT)}")
    if not passed:
        raise SystemExit(f"{provider}: smoke check failed because reply text or usage is missing.")
    print(f"{provider} smoke check: OK")


if __name__ == "__main__":
    main()
