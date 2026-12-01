"""Render epoch progress from the training command's standard output."""

import argparse
import json
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, required=True)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    print(f"Training target: {args.epochs} epochs", flush=True)
    first = True
    for line in sys.stdin:
        try:
            record = json.loads(line)
            epoch, train, validation = record["epoch"], record["train"], record["validation"]
        except (json.JSONDecodeError, KeyError, TypeError):
            print(line, end="", flush=True)
            continue

        if first or epoch % 10 == 0 or epoch == args.epochs:
            width = 20
            filled = min(width, epoch * width // args.epochs)
            bar = "#" * filled + "-" * (width - filled)
            print(
                f"Epoch {epoch}/{args.epochs} [{bar}] {epoch / args.epochs:.1%}"
                f" | train loss {train['loss']:.4f} | val loss {validation['loss']:.4f}"
                f" | val accuracy {validation['accuracy']:.2%}",
                flush=True,
            )
        first = False


if __name__ == "__main__":
    main()
