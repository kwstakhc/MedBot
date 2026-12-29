"""Backward-compatible entry point for the end-to-end agent evaluator.

Run `python -m src.thesis_benchmark --output benchmark_agent`.
Only implemented NLU routes are exposed; missing model configurations are not
filled with symbolic-parser proxy scores.
"""
import argparse
import json

from src.evaluate_agent import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="benchmark_agent")
    parser.add_argument(
        "--nlu-mode", default="Rule-based",
        choices=("Rule-based", "Hybrid (Gemini cloud)"),
    )
    args = parser.parse_args()
    report = evaluate(args.output, nlu_mode=args.nlu_mode)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
