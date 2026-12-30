"""Smoke-test Sahara fine-tuned Qwen3 through the local Session Manager port."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from time import perf_counter

from openai import OpenAI


MODEL = "e4"
SETTINGS = {"model": MODEL, "temperature": 0, "max_tokens": 128}


def stream_reply(client, prompt, ready):
    # Start both requests together and measure when their text reaches the laptop.
    ready.wait(timeout=5)
    first = last = None
    parts = []
    finish = None
    with client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}], stream=True, **SETTINGS
    ) as stream:
        for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.delta.content:
                last = perf_counter()
                if first is None:
                    first = last
                parts.append(choice.delta.content)
            if choice.finish_reason:
                finish = choice.finish_reason
    if not parts or not finish:
        raise SystemExit("A stream ended without a complete reply.")
    return first, last, "".join(parts), finish


def main():
    # The endpoint is on the tunnel, and the SDK requires a placeholder key.
    with OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local", timeout=60,
                max_retries=0) as client:
        if MODEL not in {model.id for model in client.models.list().data}:
            raise SystemExit("The endpoint did not list the e4 adapter.")
        print("Found model e4.", flush=True)

        response = client.chat.completions.create(
            messages=[{"role": "user", "content": "Reply with exactly ModelLab OK."}],
            **SETTINGS,
        )
        if not response.choices or not (response.choices[0].message.content or "").strip():
            raise SystemExit("The single request returned no text.")
        print(f"Single reply: {response.choices[0].message.content}", flush=True)

        prompts = (
            "List ten fruits, one per line, each with a short description.",
            "List ten vegetables, one per line, each with a short description.",
        )
        ready = Barrier(2)
        with ThreadPoolExecutor(max_workers=2) as pool:
            requests = [pool.submit(stream_reply, client, prompt, ready) for prompt in prompts]
            streams = [request.result() for request in requests]

    for number, (_, _, reply, finish) in enumerate(streams, start=1):
        print(f"\nStream {number} ({finish}):\n{reply}")
    # Require overlap between text chunks, not just between the two HTTP requests.
    overlap = min(last for _, last, _, _ in streams) - max(first for first, _, _, _ in streams)
    if overlap <= 0:
        raise SystemExit("Both streams returned text, but their text chunks did not overlap.")
    print(f"\nTwo streams overlapped for {overlap:.3f} s at the laptop.")


if __name__ == "__main__":
    main()
