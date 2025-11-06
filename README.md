# Marathi BPE Tokenizer

A custom Byte Pair Encoding (BPE) tokenizer specifically designed for Marathi text using the Devanagari script. Unlike traditional byte-level BPE, this implementation uses **Unicode grapheme clusters** as base units, making it more linguistically appropriate for Devanagari text.

## Features

- **Grapheme-based BPE**: Starts with Unicode extended grapheme clusters instead of bytes
- **Devanagari-optimized**: Properly handles combining characters (matras, virama, nasals)
- **High compression**: Achieves 2-12x compression ratios on Marathi text
- **HuggingFace integration**: Easy upload to HuggingFace Hub
- **Interactive demo**: Gradio-based web interface with visualizations

## Project Structure

```
.
├── tokenizer_utils.py          # Core BPE functions (encode, decode, merge)
├── train_tokenizer.py          # Training script
├── upload_to_huggingface.py    # HuggingFace upload script
├── app.py                      # Gradio demo interface
├── requirements.txt            # Python dependencies
├── Tokenization.ipynb          # Original research notebook
└── README.md                   # This file
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/marathi-bpe-tokenizer.git
cd marathi-bpe-tokenizer

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Training a Tokenizer

Prepare your training data as `.txt` files in a directory, then run:

```bash
# Create a corpus directory with your Marathi text files
mkdir corpus
# Add your .txt files to the corpus directory

# Train the tokenizer
python train_tokenizer.py \
  --input-dir ./corpus \
  --output-dir ./tokenizer \
  --num-merges 4000
```

**Arguments:**
- `--input-dir`: Directory containing `.txt` files with Marathi training text
- `--output-dir`: Directory to save trained tokenizer artifacts
- `--num-merges`: Number of BPE merge operations (default: 4000)

**Output files:**
- `vocab.json`: Token-to-ID mapping
- `merges.json`: BPE merge operations
- `id_to_token.json`: ID-to-token mapping
- `tokenizer_config.json`: Metadata and configuration

### 2. Uploading to HuggingFace

After training, upload your tokenizer to HuggingFace Hub:

```bash
python upload_to_huggingface.py \
  --tokenizer-dir ./tokenizer \
  --repo-name yourusername/marathi-bpe \
  --hf-token hf_xxxxxxxxxxxxx
```

**Arguments:**
- `--tokenizer-dir`: Directory containing trained tokenizer artifacts
- `--repo-name`: HuggingFace repository name (format: `username/model-name`)
- `--hf-token`: HuggingFace API token (get from https://huggingface.co/settings/tokens)
- `--private`: (Optional) Create a private repository

**Note:** The tokenizer will be uploaded with an MIT License by default.

### 3. Testing with Gradio Interface

Launch the interactive demo locally:

```bash
# Test locally
python app.py --tokenizer-dir ./tokenizer

# Create a shareable public link
python app.py --tokenizer-dir ./tokenizer --share

# Use custom port
python app.py --tokenizer-dir ./tokenizer --port 8080
```

The interface includes:
- **Encode Tab**: Tokenize Marathi text with visualizations
  - Token boundaries with color coding
  - Grapheme cluster visualization
  - Compression statistics
  - Token IDs and decoded output
- **Decode Tab**: Convert token IDs back to text

### 4. Using in Python Code

```python
import json
from tokenizer_utils import encode, decode, graphemes

# Load tokenizer artifacts
with open('tokenizer/vocab.json', 'r', encoding='utf-8') as f:
    token_to_id = json.load(f)

with open('tokenizer/merges.json', 'r', encoding='utf-8') as f:
    merges_str = json.load(f)
    merges = {tuple(map(int, k.split(','))): v for k, v in merges_str.items()}

with open('tokenizer/id_to_token.json', 'r', encoding='utf-8') as f:
    id_to_token = {int(k): v for k, v in json.load(f).items()}

# Encode text
text = "नमस्कार! मराठी भाषा खूप सुंदर आहे."
token_ids = encode(merges, token_to_id, text)
print(f"Token IDs: {token_ids}")

# Decode back to text
reconstructed = decode(id_to_token, token_ids)
print(f"Decoded: {reconstructed}")

# Get grapheme clusters
graph_list = graphemes(text)
print(f"Graphemes: {graph_list}")
```

## Deploying to HuggingFace Spaces

1. Create a new Space on HuggingFace (select Gradio as SDK)

2. Push your tokenizer files and app:
   ```bash
   git clone https://huggingface.co/spaces/yourusername/marathi-tokenizer-demo
   cd marathi-tokenizer-demo

   # Copy required files
   cp /path/to/tokenizer_utils.py .
   cp /path/to/app.py .
   cp /path/to/requirements.txt .
   cp -r /path/to/tokenizer/* .

   # Create app.py as the main file
   git add .
   git commit -m "Add Marathi BPE tokenizer demo"
   git push
   ```

3. Your Space will automatically build and deploy!

## Algorithm Overview

### How Grapheme-based BPE Works

1. **Grapheme Segmentation**: Text is split into Unicode extended grapheme clusters
   - Example: "नमस्कार" → ["न", "म", "स्", "का", "र"]
   - Each grapheme preserves visual/phonetic integrity

2. **Initial Vocabulary**: Create base vocabulary from unique graphemes

3. **BPE Training**:
   - Count frequency of all consecutive token pairs
   - Merge the most frequent pair into a new token
   - Repeat for N iterations (default: 4000)

4. **Encoding**: Apply learned merges in priority order to convert text to token IDs

5. **Decoding**: Reconstruct text by mapping token IDs back to strings

### Why Grapheme-based?

Traditional byte-level BPE splits characters into UTF-8 bytes, which can break Devanagari characters:
- Byte-level: "न" → [224, 164, 168] (3 bytes, loses meaning)
- Grapheme-level: "न" → "न" (1 grapheme, preserves character)

This results in:
- Better linguistic coherence
- Higher compression ratios
- More interpretable tokens

## Example Results

Training on ~56KB of Marathi text (4000 merges):
- **Base vocabulary**: 844 graphemes
- **Final vocabulary**: 4,844 tokens
- **Grapheme compression**: 2.84x
- **Byte compression**: 12.30x

## Directory Structure After Training

```
tokenizer/
├── vocab.json                  # Token → ID mapping (4844 tokens)
├── merges.json                 # BPE merge operations (4000 merges)
├── id_to_token.json            # ID → Token mapping
├── tokenizer_config.json       # Metadata
└── hf_format/                  # HuggingFace-compatible files
    ├── tokenizer.json
    ├── tokenizer_config.json
    └── README.md
```

## Requirements

- Python 3.8+
- regex (for grapheme segmentation)
- tqdm (for progress bars)
- gradio (for demo interface)
- huggingface-hub (for model upload)

See `requirements.txt` for specific versions.

## Limitations

- Trained on limited corpus size
- May not generalize to all Marathi domains
- No special tokens (PAD, UNK, BOS, EOS) for ML models
- Designed for research and experimentation

## Contributing

Contributions are welcome! Areas for improvement:
- Larger training corpus
- Support for mixed language text (Marathi + English)
- Pre-tokenization strategies
- Special token handling
- Integration with transformer models

## License

MIT License - see LICENSE file for details.

## Citation

If you use this tokenizer in your research, please cite:

```bibtex
@misc{marathi-bpe-tokenizer,
  author = {Your Name},
  title = {Marathi BPE Tokenizer: Grapheme-based Byte Pair Encoding for Devanagari Script},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/yourusername/marathi-bpe-tokenizer}
}
```

## References

- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) (Sennrich et al., 2016)
- [Unicode Text Segmentation (UAX #29)](https://www.unicode.org/reports/tr29/)
- [HuggingFace Tokenizers Documentation](https://huggingface.co/docs/tokenizers/)

## Support

For questions, issues, or feature requests, please open an issue on GitHub.

---

Built with ❤️ for the Marathi NLP community
