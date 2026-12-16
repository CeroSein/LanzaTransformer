
from pathlib import Path
import argparse
import json

from tokenizers import Tokenizer, models, trainers
from tokenizers import pre_tokenizers, decoders


# LANZA project directories
ROOT = Path(__file__).resolve().parents[2]

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|unk|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
]

def train_tokenizer(
    corpus_path: Path,
    output_dir: Path,
    vocab_size: int = 16000,
    min_frequency: int = 2,
):
    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Training corpus not found: {corpus_path}"
        )

    if corpus_path.stat().st_size == 0:
        raise ValueError("Training corpus is empty.")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Create a new BPE model with no pretrained vocabulary.
    tokenizer = Tokenizer(
        models.BPE(unk_token="<|unk|>")
    )

    # Split text into byte-level pieces.
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False
    )

    tokenizer.decoder = decoders.ByteLevel()

    # Configure BPE training.
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    print("Starting LANZA tokenizer training...")
    print(f"Corpus: {corpus_path}")
    print(f"Target vocabulary: {vocab_size}")

    tokenizer.train(
        files=[str(corpus_path)],
        trainer=trainer,
    )

    # Save the tokenizer.
    model_path = output_dir / "tokenizer.json"
    tokenizer.save(str(model_path))

    metadata = {
        "name": "LANZA",
        "algorithm": "BPE",
        "pretokenizer": "ByteLevel",
        "vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": SPECIAL_TOKENS,
    }

    metadata_path = output_dir / "config.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    print("\nTraining completed!")
    print("Actual vocabulary:", tokenizer.get_vocab_size())
    print("Saved:", model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=16000,
    )

    args = parser.parse_args()

    train_tokenizer(
        corpus_path=ROOT / "data" / "raw" / "code_corpus.txt",
        output_dir=ROOT / "artifacts" / "tokenizer",
        vocab_size=args.vocab_size,
    )
