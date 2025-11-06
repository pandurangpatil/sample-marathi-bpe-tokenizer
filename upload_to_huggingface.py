#!/usr/bin/env python3
"""
Marathi BPE Tokenizer - HuggingFace Upload Script

Upload trained tokenizer to HuggingFace Hub with proper formatting.

Usage:
    python upload_to_huggingface.py --tokenizer-dir ./tokenizer --repo-name username/marathi-bpe --hf-token YOUR_TOKEN
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List

from huggingface_hub import HfApi, create_repo, upload_file


def load_tokenizer_artifacts(tokenizer_dir: str) -> Dict:
    """
    Load trained tokenizer artifacts from directory.

    Args:
        tokenizer_dir: Directory containing tokenizer files

    Returns:
        Dictionary with all tokenizer components
    """
    tokenizer_path = Path(tokenizer_dir)

    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer directory not found: {tokenizer_dir}")

    print(f"Loading tokenizer artifacts from {tokenizer_dir}/")

    # Load vocabulary
    vocab_file = tokenizer_path / "vocab.json"
    with open(vocab_file, 'r', encoding='utf-8') as f:
        vocab = json.load(f)
    print(f"  ✓ Loaded vocab.json ({len(vocab)} tokens)")

    # Load merges
    merges_file = tokenizer_path / "merges.json"
    with open(merges_file, 'r', encoding='utf-8') as f:
        merges_dict = json.load(f)
    print(f"  ✓ Loaded merges.json ({len(merges_dict)} merges)")

    # Load id_to_token mapping
    id_to_token_file = tokenizer_path / "id_to_token.json"
    with open(id_to_token_file, 'r', encoding='utf-8') as f:
        id_to_token = json.load(f)
    print(f"  ✓ Loaded id_to_token.json ({len(id_to_token)} mappings)")

    # Load config
    config_file = tokenizer_path / "tokenizer_config.json"
    with open(config_file, 'r', encoding='utf-8') as f:
        config = json.load(f)
    print(f"  ✓ Loaded tokenizer_config.json")

    return {
        "vocab": vocab,
        "merges": merges_dict,
        "id_to_token": id_to_token,
        "config": config
    }


def convert_to_huggingface_format(artifacts: Dict) -> Dict:
    """
    Convert tokenizer artifacts to HuggingFace tokenizers format.

    Args:
        artifacts: Loaded tokenizer artifacts

    Returns:
        HuggingFace-compatible tokenizer.json structure
    """
    print("\nConverting to HuggingFace format...")

    # Convert merges dict to list of merge pairs
    merges_list = []
    for pair_str, idx in sorted(artifacts["merges"].items(), key=lambda x: x[1]):
        id1, id2 = pair_str.split(',')
        token1 = artifacts["id_to_token"][id1]
        token2 = artifacts["id_to_token"][id2]
        merged_token = token1 + token2
        merges_list.append(f"{token1} {token2}")

    # Create HuggingFace tokenizer.json format
    hf_tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": {
            "type": "NFC"
        },
        "pre_tokenizer": {
            "type": "Metaspace",
            "replacement": "▁",
            "add_prefix_space": False,
            "prepend_scheme": "first"
        },
        "post_processor": None,
        "decoder": {
            "type": "Metaspace",
            "replacement": "▁",
            "add_prefix_space": False,
            "prepend_scheme": "first"
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": artifacts["vocab"],
            "merges": merges_list
        }
    }

    print(f"  ✓ Created HuggingFace tokenizer.json")
    print(f"    - Vocabulary size: {len(artifacts['vocab'])}")
    print(f"    - Merge operations: {len(merges_list)}")

    return hf_tokenizer


def create_model_card(config: Dict, repo_name: str) -> str:
    """
    Generate README.md model card for HuggingFace Hub.

    Args:
        config: Tokenizer configuration
        repo_name: Repository name

    Returns:
        Markdown content for model card
    """
    model_card = f"""---
language:
- mr
license: mit
tags:
- tokenizer
- bpe
- marathi
- devanagari
library_name: tokenizers
---

# Marathi BPE Tokenizer

A Byte Pair Encoding (BPE) tokenizer trained on Marathi text using the Devanagari script.

## Model Details

- **Model Type:** BPE Tokenizer
- **Language:** Marathi (mr)
- **Script:** Devanagari
- **Vocabulary Size:** {config['vocab_size']} tokens
- **Base Vocabulary:** {config['base_vocab_size']} graphemes
- **Merge Operations:** {config['num_merges']}
- **License:** MIT

## Training Details

The tokenizer was trained using a custom Byte Pair Encoding implementation optimized for Devanagari script:

- **Starting Unit:** Unicode extended grapheme clusters (not bytes)
- **Training Corpus Size:** {config['training_corpus_size']:,} characters
- **Compression Ratio (Grapheme):** {config['compression_ratio_grapheme']:.2f}x
- **Compression Ratio (Byte):** {config['compression_ratio_byte']:.2f}x

## Usage

```python
from tokenizers import Tokenizer

# Load the tokenizer
tokenizer = Tokenizer.from_pretrained("{repo_name}")

# Encode text
text = "नमस्कार! हे एक मराठी टोकनायझर आहे."
encoded = tokenizer.encode(text)
print(f"Token IDs: {{encoded.ids}}")
print(f"Tokens: {{encoded.tokens}}")

# Decode back to text
decoded = tokenizer.decode(encoded.ids)
print(f"Decoded: {{decoded}}")
```

### Using with Custom Scripts

If you want to use the raw artifacts:

```python
import json
from tokenizer_utils import encode, decode

# Load artifacts
with open('vocab.json', 'r', encoding='utf-8') as f:
    token_to_id = json.load(f)

with open('merges.json', 'r', encoding='utf-8') as f:
    merges_str = json.load(f)
    merges = {{tuple(map(int, k.split(','))): v for k, v in merges_str.items()}}

with open('id_to_token.json', 'r', encoding='utf-8') as f:
    id_to_token = {{int(k): v for k, v in json.load(f).items()}}

# Encode and decode
text = "मराठी मजकूर"
token_ids = encode(merges, token_to_id, text)
reconstructed = decode(id_to_token, token_ids)
```

## Grapheme-based Approach

Unlike traditional byte-level BPE, this tokenizer:
- Starts with **Unicode grapheme clusters** as base units
- Properly handles Devanagari combining characters (matras, virama)
- Maintains linguistic meaning at the subword level
- Achieves better compression for Devanagari text

Example of grapheme segmentation:
- नमस्कार → [न, म, स्, का, र] (graphemes)
- Each grapheme preserves visual/phonetic integrity

## Limitations

- Trained on a limited corpus size
- May not generalize well to domains outside training data
- Does not include special tokens for ML models (PAD, UNK, BOS, EOS)
- Designed for tokenization research and experimentation

## Citation

```bibtex
@misc{{marathi-bpe-tokenizer,
  author = {{Your Name}},
  title = {{Marathi BPE Tokenizer}},
  year = {{2025}},
  publisher = {{HuggingFace}},
  url = {{https://huggingface.co/{repo_name}}}
}}
```

## License

MIT License - see LICENSE file for details.
"""
    return model_card


def upload_to_hub(
    tokenizer_dir: str,
    repo_name: str,
    hf_token: str,
    private: bool = False
) -> None:
    """
    Upload tokenizer to HuggingFace Hub.

    Args:
        tokenizer_dir: Directory containing tokenizer artifacts
        repo_name: Repository name (format: username/model-name)
        hf_token: HuggingFace API token
        private: Whether to create a private repository
    """
    print("=" * 70)
    print("Uploading to HuggingFace Hub")
    print("=" * 70)

    # Load artifacts
    artifacts = load_tokenizer_artifacts(tokenizer_dir)

    # Convert to HuggingFace format
    hf_tokenizer = convert_to_huggingface_format(artifacts)

    # Create temporary directory for HF-formatted files
    temp_dir = Path(tokenizer_dir) / "hf_format"
    temp_dir.mkdir(exist_ok=True)

    # Save HuggingFace tokenizer.json
    tokenizer_json_path = temp_dir / "tokenizer.json"
    with open(tokenizer_json_path, 'w', encoding='utf-8') as f:
        json.dump(hf_tokenizer, f, ensure_ascii=False, indent=2)
    print(f"\n✓ Saved tokenizer.json to {tokenizer_json_path}")

    # Save tokenizer_config.json (HF Hub expects this)
    hf_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": 512,
        "clean_up_tokenization_spaces": True
    }
    config_path = temp_dir / "tokenizer_config.json"
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(hf_config, f, ensure_ascii=False, indent=2)
    print(f"✓ Saved tokenizer_config.json to {config_path}")

    # Generate model card
    model_card = create_model_card(artifacts["config"], repo_name)
    readme_path = temp_dir / "README.md"
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(model_card)
    print(f"✓ Saved README.md to {readme_path}")

    # Initialize HuggingFace API
    api = HfApi(token=hf_token)

    # Create repository
    print(f"\n Creating repository: {repo_name}")
    try:
        create_repo(
            repo_id=repo_name,
            token=hf_token,
            private=private,
            exist_ok=True,
            repo_type="model"
        )
        print(f"✓ Repository created/verified: https://huggingface.co/{repo_name}")
    except Exception as e:
        print(f"⚠ Repository creation: {e}")

    # Upload files
    print(f"\nUploading files to {repo_name}...")

    files_to_upload = [
        ("tokenizer.json", tokenizer_json_path),
        ("tokenizer_config.json", config_path),
        ("README.md", readme_path),
        ("vocab.json", Path(tokenizer_dir) / "vocab.json"),
        ("merges.json", Path(tokenizer_dir) / "merges.json"),
        ("id_to_token.json", Path(tokenizer_dir) / "id_to_token.json"),
    ]

    for file_name, file_path in files_to_upload:
        try:
            api.upload_file(
                path_or_fileobj=str(file_path),
                path_in_repo=file_name,
                repo_id=repo_name,
                token=hf_token
            )
            print(f"  ✓ Uploaded {file_name}")
        except Exception as e:
            print(f"  ✗ Failed to upload {file_name}: {e}")

    print(f"\n✅ Upload complete!")
    print(f"🔗 View your tokenizer: https://huggingface.co/{repo_name}")


def main():
    parser = argparse.ArgumentParser(
        description="Upload trained Marathi BPE tokenizer to HuggingFace Hub",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Upload tokenizer
  python upload_to_huggingface.py \\
    --tokenizer-dir ./tokenizer \\
    --repo-name username/marathi-bpe \\
    --hf-token hf_xxxxxxxxxxxxx

  # Create private repository
  python upload_to_huggingface.py \\
    --tokenizer-dir ./my_tokenizer \\
    --repo-name username/marathi-tokenizer-private \\
    --hf-token hf_xxxxxxxxxxxxx \\
    --private

Note: Get your HuggingFace token from https://huggingface.co/settings/tokens
        """
    )

    parser.add_argument(
        '--tokenizer-dir',
        type=str,
        required=True,
        help='Directory containing trained tokenizer artifacts'
    )

    parser.add_argument(
        '--repo-name',
        type=str,
        required=True,
        help='HuggingFace repository name (format: username/model-name)'
    )

    parser.add_argument(
        '--hf-token',
        type=str,
        required=True,
        help='HuggingFace API token (get from https://huggingface.co/settings/tokens)'
    )

    parser.add_argument(
        '--private',
        action='store_true',
        help='Create a private repository (default: public)'
    )

    args = parser.parse_args()

    # Validate repo name format
    if '/' not in args.repo_name:
        parser.error("--repo-name must be in format 'username/model-name'")

    # Upload to HuggingFace
    upload_to_hub(
        tokenizer_dir=args.tokenizer_dir,
        repo_name=args.repo_name,
        hf_token=args.hf_token,
        private=args.private
    )


if __name__ == "__main__":
    main()
