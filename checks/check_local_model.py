"""Check local checkpoint metadata and chat formatting before fetching weights."""

import argparse
import sys

from models import MODEL_IDS, chat_inputs, load_metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*MODEL_IDS, "all"], default="smoke")
    args = parser.parse_args()

    # Keep going if a checkpoint is gated or incompatible so the other
    # metadata checks still run. A failure also sets a nonzero exit status.
    names = [args.model]
    if args.model == "all":
        names = [name for name in MODEL_IDS if name != "smoke"]
    failed = []
    for name in names:
        print(f"\n{name}: {MODEL_IDS[name]}", flush=True)
        try:
            config, formatter, _ = load_metadata(name)
            text = config.get_text_config()
            inputs = chat_inputs(formatter, config.model_type, "Say hello.")
        except (OSError, ValueError) as error:
            print(f"Check failed: {error}", file=sys.stderr)
            failed.append(name)
            continue

        print(f"Model type: {config.model_type} | architecture: {config.architectures}")
        print(f"Text layers: {text.num_hidden_layers} | hidden size: {text.hidden_size}")
        print(f"Native chat template: OK | input tokens: {inputs['input_ids'].shape[-1]}")

    if failed:
        raise SystemExit(f"Metadata checks failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
