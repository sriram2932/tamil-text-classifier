"""Command line interface: train the models or predict a topic."""

from __future__ import annotations

import argparse
import sys

from .predict import load_model, predict_topics
from .train import print_results, run_training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tamil-text-classifier",
        description="Classify Tamil sentences by topic.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train both models and save the winner.")
    train_parser.add_argument("data", help="CSV file with text and topic columns.")
    train_parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42).")
    train_parser.add_argument(
        "--output-dir", default="models", help="Where to save the model and results (default models)."
    )

    predict_parser = subparsers.add_parser("predict", help="Predict the topic of Tamil sentences.")
    predict_parser.add_argument("--text", nargs="+", required=True, help="One or more Tamil sentences.")
    predict_parser.add_argument(
        "--model-dir", default="models", help="Directory holding a trained model (default models)."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "train":
        results = run_training(args.data, args.output_dir, seed=args.seed)
        print_results(results)
        print(f"Winner saved to {args.output_dir}/{results['model_file']}")
        return 0
    if args.command == "predict":
        model_bundle = load_model(args.model_dir)
        for text, result in zip(args.text, predict_topics(model_bundle, args.text)):
            print(f"{result['topic']} ({result['confidence']:.2f}): {text}")
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
