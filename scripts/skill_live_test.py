#!/usr/bin/env python3
"""Measure a trusted Harvy checkpoint on a separate private Minecraft bridge."""

import argparse
import json
from pathlib import Path

from baseline_runner import BaselineError, evaluate, private_addresses
from common.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Trusted local PPO checkpoint; never load untrusted ZIPs")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--eval-host", default="127.0.0.1")
    parser.add_argument("--eval-port", type=int, required=True)
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path")
    args = parser.parse_args()
    config = load_config(args.config)
    train_port = int(config["environment"].get("port", 9876))
    if not 1 <= args.eval_port <= 65535 or args.eval_port == train_port:
        parser.error("--eval-port must be a valid port different from the configured training port")
    if args.max_steps < 1 or not 0 <= args.seed < 2**32:
        parser.error("--max-steps must be positive and --seed must be in 0..4294967295")
    if not args.model.is_file() or args.output.exists() or not args.output.parent.is_dir():
        parser.error("Use an existing trusted checkpoint and a new output path in an existing directory")
    try:
        host = private_addresses(args.eval_host)[0]
        evaluation, integrity = evaluate(
            ROOT, config, args.model, {"host": host, "port": args.eval_port},
            args.seed, 1, ["gather_8_logs"], "cpu", None,
            max_steps=args.max_steps, capture_steps=True,
        )
        episode = evaluation["gather_8_logs"]["episodes"][0]
        report = {
            "evaluation_endpoint": {"host": host, "port": args.eval_port},
            "checkpoint": integrity, "evaluation": evaluation,
            "scope": "Single collection probe; no training, world reset, or proof of transfer",
        }
        with args.output.open("x", encoding="utf-8") as out:
            out.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (BaselineError, OSError, ValueError) as exc:
        parser.exit(1, f"Collection probe failed: {exc}\n")
    print(f"Collection probe recorded {episode['steps']} steps; target reached: {episode['success']}. Report: {args.output}")


if __name__ == "__main__":
    main()
