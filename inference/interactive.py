"""Minimal interactive autoregressive text-generation CLI."""
from __future__ import annotations

import argparse
import json
import sys

from .generate import generate_from_checkpoint


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Interactive ULTRON-CDFN generation")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--prompt", default=None, help="single prompt; if omitted enter interactive mode")
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    if args.prompt is not None:
        out = generate_from_checkpoint(
            args.checkpoint,
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            greedy=args.greedy,
            seed=args.seed,
        )
        print(out["full_text"])
        return 0
    print("Enter a prompt (blank line to quit). Commands: :temp 0.9  :seed 7  :max 200")
    for line in sys.stdin:
        prompt = line.rstrip("\n")
        if not prompt:
            break
        if prompt.startswith(":seed "):
            args.seed = int(prompt.split()[1])
            continue
        if prompt.startswith(":temp "):
            args.temperature = float(prompt.split()[1])
            continue
        if prompt.startswith(":max "):
            args.max_new_tokens = int(prompt.split()[1])
            continue
        out = generate_from_checkpoint(
            args.checkpoint,
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            greedy=args.greedy,
            seed=args.seed,
        )
        print(out["full_text"])
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
