#!/usr/bin/env python3
"""Train a shared SentencePiece model and write a single tokenized vocabulary.

All input files are pooled into one training corpus so a single SentencePiece
model is learned across them. Every line from every input file is then
encoded with that shared model and written, in order, to one combined
tokenized vocabulary file.
"""

import argparse
from pathlib import Path

import sentencepiece as spm

DEFAULT_INPUTS = [
    Path("data/raw/vocabulary.en"),
    Path("data/raw/vocabulary.de"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        default=DEFAULT_INPUTS,
        help="Text files to pool and tokenize, one entry per line (default: vocabulary lists)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/interim"),
        help="Directory to write the trained model and tokenized vocabulary to (default: data/interim)",
    )
    parser.add_argument(
        "--name",
        default="vocabulary",
        help="Base name for the trained model and tokenized output file (default: vocabulary)",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=100,
        help="SentencePiece vocabulary size (default: 100)",
    )
    parser.add_argument(
        "--model-type",
        default="unigram",
        choices=["unigram", "bpe", "char", "word"],
        help="SentencePiece model type (default: unigram)",
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model_prefix = output_dir / args.name

    spm.SentencePieceTrainer.train(
        input=",".join(str(path) for path in args.inputs),
        model_prefix=str(model_prefix),
        vocab_size=args.vocab_size,
        model_type=args.model_type,
        hard_vocab_limit=False,
    )

    processor = spm.SentencePieceProcessor(model_file=f"{model_prefix}.model")

    tokenized_path = output_dir / f"{args.name}.tokenized"
    with tokenized_path.open("w", encoding="utf-8") as out_file:
        for input_path in args.inputs:
            for line in input_path.read_text(encoding="utf-8").splitlines():
                pieces = processor.encode(line, out_type=str)
                out_file.write(" ".join(pieces) + "\n")

    print(f"Trained shared model: {model_prefix}.model")
    print(f"Tokenized vocabulary: {tokenized_path}")


if __name__ == "__main__":
    main()
