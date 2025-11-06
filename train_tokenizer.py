#!/usr/bin/env python3
"""
Marathi BPE Tokenizer - Training Script

Train a Byte Pair Encoding tokenizer on Marathi text corpus.
Supports training from multiple text files in a directory.

Usage:
    python train_tokenizer.py --input-dir ./corpus --output-dir ./tokenizer --num-merges 4000
"""

import os
import json
import argparse
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm

from tokenizer_utils import (
    graphemes,
    runMerges,
    tokenToIdMap,
    calculate_compression_ratio
)


def load_corpus_from_directory(input_dir: str) -> str:
    """
    Load all .txt files from a directory and concatenate them.

    Args:
        input_dir: Path to directory containing .txt files

    Returns:
        Concatenated text from all files
    """
    input_path = Path(input_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    if not input_path.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    # Find all .txt files
    txt_files = sorted(input_path.glob("*.txt"))

    if not txt_files:
        raise ValueError(f"No .txt files found in directory: {input_dir}")

    print(f"Found {len(txt_files)} text file(s) to process:")
    for txt_file in txt_files:
        print(f"  - {txt_file.name}")

    # Load and concatenate all files
    corpus_parts = []
    for txt_file in txt_files:
        with open(txt_file, 'r', encoding='utf-8') as f:
            content = f.read()
            corpus_parts.append(content)
            print(f"  Loaded {len(content)} characters from {txt_file.name}")

    corpus = "\n\n".join(corpus_parts)
    print(f"\nTotal corpus size: {len(corpus)} characters")

    return corpus


def build_vocabulary(text: str) -> tuple[Dict[str, int], Dict[int, str], List[int]]:
    """
    Build initial vocabulary from unique graphemes in text.

    Args:
        text: Training text corpus

    Returns:
        Tuple of (token_to_id, id_to_token, initial_tokens)
    """
    print("\nBuilding vocabulary from graphemes...")

    # Extract all graphemes
    all_graphemes = graphemes(text)
    print(f"Total graphemes: {len(all_graphemes)}")

    # Get unique graphemes for vocabulary
    vocab = sorted(set(all_graphemes))
    print(f"Unique graphemes (base vocabulary): {len(vocab)}")

    # Create bidirectional mappings
    token_to_id = {tok: idx for idx, tok in enumerate(vocab)}
    id_to_token = {idx: tok for tok, idx in token_to_id.items()}

    # Convert text to token IDs
    initial_tokens = tokenToIdMap(token_to_id, all_graphemes)

    return token_to_id, id_to_token, initial_tokens


def train_tokenizer(
    corpus: str,
    num_merges: int,
    output_dir: str
) -> None:
    """
    Train BPE tokenizer and save artifacts.

    Args:
        corpus: Training text
        num_merges: Number of BPE merge operations
        output_dir: Directory to save tokenizer files
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Build initial vocabulary
    token_to_id, id_to_token, initial_tokens = build_vocabulary(corpus)
    vocab_size = len(token_to_id)

    print(f"\nStarting BPE training with {num_merges} merges...")
    print(f"Initial tokens: {len(initial_tokens)}")

    # Run BPE training with progress bar
    merges, final_tokens = runMerges(
        num_merges=num_merges,
        tokens=initial_tokens,
        startFromId=vocab_size
    )

    print(f"\nTraining complete!")
    print(f"Total merges performed: {len(merges)}")
    print(f"Final tokens: {len(final_tokens)}")

    # Add merged tokens to vocabulary
    for pair, idx in merges.items():
        # Reconstruct merged token string
        token1 = id_to_token[pair[0]]
        token2 = id_to_token[pair[1]]
        merged_token = token1 + token2
        id_to_token[idx] = merged_token
        token_to_id[merged_token] = idx

    final_vocab_size = len(id_to_token)
    print(f"Final vocabulary size: {final_vocab_size} (base: {vocab_size}, added: {final_vocab_size - vocab_size})")

    # Calculate compression statistics
    stats = calculate_compression_ratio(corpus, final_tokens)
    print(f"\nCompression Statistics:")
    print(f"  Grapheme compression: {stats['grapheme_compression']:.2f}x")
    print(f"  Byte compression: {stats['byte_compression']:.2f}x")
    print(f"  Original graphemes: {stats['grapheme_count']}")
    print(f"  Original bytes: {stats['byte_count']}")
    print(f"  Final tokens: {stats['token_count']}")

    # Save artifacts
    print(f"\nSaving tokenizer artifacts to {output_dir}/")

    # Save vocabulary (token_string -> id)
    vocab_file = output_path / "vocab.json"
    with open(vocab_file, 'w', encoding='utf-8') as f:
        json.dump(token_to_id, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Saved {vocab_file.name}")

    # Save merges (convert tuple keys to string for JSON)
    merges_serializable = {f"{k[0]},{k[1]}": v for k, v in merges.items()}
    merges_file = output_path / "merges.json"
    with open(merges_file, 'w', encoding='utf-8') as f:
        json.dump(merges_serializable, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Saved {merges_file.name}")

    # Save id_to_token mapping (for decoding)
    id_to_token_serializable = {str(k): v for k, v in id_to_token.items()}
    id_to_token_file = output_path / "id_to_token.json"
    with open(id_to_token_file, 'w', encoding='utf-8') as f:
        json.dump(id_to_token_serializable, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Saved {id_to_token_file.name}")

    # Save tokenizer configuration
    config = {
        "model_type": "BPE",
        "language": "Marathi (mr)",
        "script": "Devanagari",
        "num_merges": len(merges),
        "vocab_size": final_vocab_size,
        "base_vocab_size": vocab_size,
        "compression_ratio_grapheme": stats['grapheme_compression'],
        "compression_ratio_byte": stats['byte_compression'],
        "training_corpus_size": len(corpus)
    }
    config_file = output_path / "tokenizer_config.json"
    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    print(f"  ✓ Saved {config_file.name}")

    print(f"\n✅ Tokenizer training complete! Artifacts saved to: {output_dir}/")


def main():
    parser = argparse.ArgumentParser(
        description="Train a BPE tokenizer for Marathi text",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train with default 4000 merges
  python train_tokenizer.py --input-dir ./corpus --output-dir ./tokenizer

  # Train with custom merge count
  python train_tokenizer.py --input-dir ./data --output-dir ./my_tokenizer --num-merges 5000

  # Train on single file (create directory first)
  mkdir temp_corpus && cp myfile.txt temp_corpus/
  python train_tokenizer.py --input-dir ./temp_corpus --output-dir ./tokenizer
        """
    )

    parser.add_argument(
        '--input-dir',
        type=str,
        required=True,
        help='Directory containing .txt files with Marathi training text'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        required=True,
        help='Directory to save trained tokenizer artifacts'
    )

    parser.add_argument(
        '--num-merges',
        type=int,
        default=4000,
        help='Number of BPE merge operations to perform (default: 4000)'
    )

    args = parser.parse_args()

    print("=" * 70)
    print("Marathi BPE Tokenizer - Training Script")
    print("=" * 70)

    # Load corpus
    corpus = load_corpus_from_directory(args.input_dir)

    # Train tokenizer
    train_tokenizer(
        corpus=corpus,
        num_merges=args.num_merges,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()
