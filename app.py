#!/usr/bin/env python3
"""
Marathi BPE Tokenizer - Gradio Interactive Demo

Interactive web interface for testing the Marathi BPE tokenizer.
Includes visualizations for token boundaries, compression stats, and grapheme analysis.

Usage:
    # Local testing
    python app.py --tokenizer-dir ./tokenizer

    # For HuggingFace Spaces, place tokenizer files in same directory
    python app.py
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import html

import gradio as gr

from tokenizer_utils import (
    graphemes,
    encode,
    decode,
    calculate_compression_ratio
)


class MarathiTokenizer:
    """Wrapper class for loaded tokenizer artifacts."""

    def __init__(self, tokenizer_dir: str):
        """
        Load tokenizer from directory.

        Args:
            tokenizer_dir: Directory containing tokenizer artifacts
        """
        self.tokenizer_dir = Path(tokenizer_dir)

        # Load vocabulary
        with open(self.tokenizer_dir / "vocab.json", 'r', encoding='utf-8') as f:
            self.token_to_id = json.load(f)

        # Load merges
        with open(self.tokenizer_dir / "merges.json", 'r', encoding='utf-8') as f:
            merges_str = json.load(f)
            # Convert string keys back to tuple of ints
            self.merges = {tuple(map(int, k.split(','))): v for k, v in merges_str.items()}

        # Load id_to_token mapping
        with open(self.tokenizer_dir / "id_to_token.json", 'r', encoding='utf-8') as f:
            id_to_token_str = json.load(f)
            # Convert string keys to ints
            self.id_to_token = {int(k): v for k, v in id_to_token_str.items()}

        # Load config
        with open(self.tokenizer_dir / "tokenizer_config.json", 'r', encoding='utf-8') as f:
            self.config = json.load(f)

    def encode_text(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        return encode(self.merges, self.token_to_id, text)

    def decode_ids(self, ids: List[int]) -> str:
        """Decode token IDs to text."""
        return decode(self.id_to_token, ids)

    def get_tokens(self, ids: List[int]) -> List[str]:
        """
        Get token strings from IDs.

        Raises:
            KeyError: If any token ID is not in vocabulary
        """
        result = []
        for idx in ids:
            if idx not in self.id_to_token:
                raise KeyError(f"Token ID {idx} not found in vocabulary")
            result.append(self.id_to_token[idx])
        return result


def create_token_visualization(text: str, token_ids: List[int], tokens: List[str]) -> str:
    """
    Create HTML visualization of tokens with color-coded boundaries.

    Args:
        text: Original text
        token_ids: Encoded token IDs
        tokens: Token strings

    Returns:
        HTML string with styled tokens
    """
    # Color palette for tokens
    colors = [
        "#FFE5E5", "#E5F3FF", "#E5FFE5", "#FFF5E5", "#F5E5FF",
        "#FFE5F5", "#E5FFFF", "#FFFFE5", "#FFE5CC", "#E5CCFF"
    ]

    html_parts = ['<div style="font-family: \'Noto Sans Devanagari\', sans-serif; font-size: 18px; line-height: 2.5;">']

    for idx, (token_id, token) in enumerate(zip(token_ids, tokens)):
        color = colors[idx % len(colors)]
        escaped_token = html.escape(token)

        html_parts.append(
            f'<span style="background-color: {color}; padding: 4px 6px; margin: 2px; '
            f'border-radius: 4px; border: 1px solid #ccc; display: inline-block;" '
            f'title="Token ID: {token_id}&#10;Token: {escaped_token}">'
            f'{escaped_token}</span>'
        )

    html_parts.append('</div>')
    return ''.join(html_parts)


def create_grapheme_visualization(text: str) -> str:
    """
    Create HTML visualization of grapheme boundaries.

    Args:
        text: Input text

    Returns:
        HTML string with grapheme boundaries
    """
    graph_list = graphemes(text)

    html_parts = ['<div style="font-family: \'Noto Sans Devanagari\', sans-serif; font-size: 18px; line-height: 2.5;">']

    for idx, graph in enumerate(graph_list):
        escaped = html.escape(graph)
        # Alternate colors for better visibility
        color = "#E3F2FD" if idx % 2 == 0 else "#FFF3E0"

        html_parts.append(
            f'<span style="background-color: {color}; padding: 4px 6px; margin: 2px; '
            f'border-radius: 4px; border: 1px solid #ccc; display: inline-block;" '
            f'title="Grapheme {idx + 1}: {escaped}">'
            f'{escaped}</span>'
        )

    html_parts.append('</div>')
    return ''.join(html_parts)


def tokenize_and_visualize(
    text: str,
    tokenizer: MarathiTokenizer
) -> Tuple[str, str, str, str, str]:
    """
    Tokenize text and generate all visualizations.

    Args:
        text: Input text
        tokenizer: Loaded tokenizer instance

    Returns:
        Tuple of (token_viz, grapheme_viz, stats_html, token_ids_str, decoded_text)
    """
    if not text.strip():
        return (
            "<p style='color: #666;'>No input text</p>",
            "<p style='color: #666;'>No input text</p>",
            "<p style='color: #666;'>No statistics available</p>",
            "",
            ""
        )

    # Try to encode text with error handling
    try:
        token_ids = tokenizer.encode_text(text)
    except (ValueError, KeyError) as e:
        error_msg = f"""
        <div style='color: #d32f2f; font-weight: bold; padding: 16px; background-color: #ffebee;
                    border-left: 4px solid #d32f2f; border-radius: 4px; font-family: system-ui;'>
            <div style='font-size: 16px; margin-bottom: 8px;'>⚠️ Encoding Error</div>
            <div style='font-size: 14px; font-weight: normal;'>{html.escape(str(e))}</div>
        </div>
        """
        return (error_msg, error_msg, error_msg, "", "")

    # Try to get token strings with error handling
    try:
        tokens = tokenizer.get_tokens(token_ids)
    except KeyError as e:
        error_msg = f"""
        <div style='color: #d32f2f; font-weight: bold; padding: 16px; background-color: #ffebee;
                    border-left: 4px solid #d32f2f; border-radius: 4px; font-family: system-ui;'>
            <div style='font-size: 16px; margin-bottom: 8px;'>⚠️ Token Lookup Error</div>
            <div style='font-size: 14px; font-weight: normal;'>{html.escape(str(e))}</div>
        </div>
        """
        return (error_msg, error_msg, error_msg, "", "")

    # Try to decode back to text with error handling
    try:
        decoded_text = tokenizer.decode_ids(token_ids)
    except KeyError as e:
        error_msg = f"""
        <div style='color: #d32f2f; font-weight: bold; padding: 16px; background-color: #ffebee;
                    border-left: 4px solid #d32f2f; border-radius: 4px; font-family: system-ui;'>
            <div style='font-size: 16px; margin-bottom: 8px;'>⚠️ Decoding Error</div>
            <div style='font-size: 14px; font-weight: normal;'>{html.escape(str(e))}</div>
        </div>
        """
        # Still show visualizations if we got this far
        token_viz = create_token_visualization(text, token_ids, tokens)
        grapheme_viz = create_grapheme_visualization(text)
        stats = calculate_compression_ratio(text, token_ids)
        stats_html = f"<p style='color: #ff9800;'>Partial success - statistics available but decoding failed</p>"
        token_ids_str = ", ".join(map(str, token_ids))
        return (token_viz, grapheme_viz, stats_html, token_ids_str, error_msg)

    # Calculate statistics
    stats = calculate_compression_ratio(text, token_ids)
    graph_list = graphemes(text)

    # Create visualizations
    token_viz = create_token_visualization(text, token_ids, tokens)
    grapheme_viz = create_grapheme_visualization(text)

    # Create statistics HTML
    stats_html = f"""
    <div style="font-family: system-ui, -apple-system, sans-serif;">
        <table style="width: 100%; border-collapse: collapse;">
            <tr style="background-color: #f5f5f5;">
                <td style="padding: 12px; border: 1px solid #ddd; font-weight: bold;">Metric</td>
                <td style="padding: 12px; border: 1px solid #ddd; font-weight: bold;">Value</td>
            </tr>
            <tr>
                <td style="padding: 10px; border: 1px solid #ddd;">Original Text Length</td>
                <td style="padding: 10px; border: 1px solid #ddd;">{len(text)} characters</td>
            </tr>
            <tr style="background-color: #fafafa;">
                <td style="padding: 10px; border: 1px solid #ddd;">Grapheme Count</td>
                <td style="padding: 10px; border: 1px solid #ddd;">{stats['grapheme_count']}</td>
            </tr>
            <tr>
                <td style="padding: 10px; border: 1px solid #ddd;">UTF-8 Byte Count</td>
                <td style="padding: 10px; border: 1px solid #ddd;">{stats['byte_count']} bytes</td>
            </tr>
            <tr style="background-color: #fafafa;">
                <td style="padding: 10px; border: 1px solid #ddd;">Token Count</td>
                <td style="padding: 10px; border: 1px solid #ddd; font-weight: bold; color: #2196F3;">{stats['token_count']} tokens</td>
            </tr>
            <tr style="background-color: #e8f5e9;">
                <td style="padding: 10px; border: 1px solid #ddd; font-weight: bold;">Grapheme Compression Ratio</td>
                <td style="padding: 10px; border: 1px solid #ddd; font-weight: bold; color: #4CAF50;">{stats['grapheme_compression']:.2f}x</td>
            </tr>
            <tr style="background-color: #e3f2fd;">
                <td style="padding: 10px; border: 1px solid #ddd; font-weight: bold;">Byte Compression Ratio</td>
                <td style="padding: 10px; border: 1px solid #ddd; font-weight: bold; color: #2196F3;">{stats['byte_compression']:.2f}x</td>
            </tr>
        </table>
    </div>
    """

    # Format token IDs as comma-separated string
    token_ids_str = ", ".join(map(str, token_ids))

    return token_viz, grapheme_viz, stats_html, token_ids_str, decoded_text


def decode_from_ids(ids_text: str, tokenizer: MarathiTokenizer) -> str:
    """
    Decode token IDs back to text.

    Args:
        ids_text: Comma-separated token IDs
        tokenizer: Loaded tokenizer instance

    Returns:
        Decoded text
    """
    if not ids_text.strip():
        return ""

    try:
        # Parse comma-separated IDs
        ids = [int(x.strip()) for x in ids_text.split(',') if x.strip()]

        # Decode
        decoded = tokenizer.decode_ids(ids)
        return decoded
    except ValueError as e:
        return f"Error: Invalid token IDs. Please provide comma-separated integers. ({e})"
    except KeyError as e:
        return f"Error: Unknown token ID {e}. Please check your input."


def safe_tokenize_wrapper(text: str, tokenizer: MarathiTokenizer) -> Tuple[str, str, str, str, str]:
    """
    Safe wrapper for tokenize_and_visualize that catches any unexpected errors.

    This ensures Gradio's .change() event always gets a valid response,
    preventing silent failures and UI corruption.

    Args:
        text: Input text
        tokenizer: Loaded tokenizer instance

    Returns:
        Tuple of (token_viz, grapheme_viz, stats_html, token_ids_str, decoded_text)
    """
    try:
        return tokenize_and_visualize(text, tokenizer)
    except Exception as e:
        # Catch-all for any unexpected errors
        error_msg = f"""
        <div style='color: #d32f2f; font-weight: bold; padding: 16px; background-color: #ffebee;
                    border-left: 4px solid #d32f2f; border-radius: 4px; font-family: system-ui;'>
            <div style='font-size: 16px; margin-bottom: 8px;'>⚠️ Unexpected Error</div>
            <div style='font-size: 14px; font-weight: normal;'>{html.escape(str(e))}</div>
            <div style='font-size: 12px; margin-top: 8px; color: #666;'>
                Error type: {type(e).__name__}
            </div>
        </div>
        """
        return (error_msg, error_msg, error_msg, "", "")


def create_gradio_interface(tokenizer: MarathiTokenizer) -> gr.Blocks:
    """
    Create Gradio interface for the tokenizer.

    Args:
        tokenizer: Loaded tokenizer instance

    Returns:
        Gradio Blocks interface
    """
    # Example texts
    examples = [
        "नमस्कार! मराठी भाषा अतिशय सुंदर आहे.",
        "आज मी शाळेत गेलो आणि माझ्या मित्रांना भेटलो.",
        "महाराष्ट्र हे भारतातील एक महत्त्वाचे राज्य आहे.",
        "मला वाचन, लेखन आणि संगीत आवडते.",
    ]

    with gr.Blocks(title="Marathi BPE Tokenizer Demo", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # 🔤 Marathi BPE Tokenizer - Interactive Demo

            This is a Byte Pair Encoding (BPE) tokenizer specifically trained for Marathi text.
            It uses **Unicode grapheme clusters** as the base unit, making it ideal for Devanagari script.
            """
        )

        with gr.Tab("Encode Text"):
            gr.Markdown("Enter Marathi text below - results update automatically as you type!")

            # Main row: Input on left, Visualizations on right (side-by-side)
            with gr.Row(equal_height=True):
                # Left column: Input
                with gr.Column(scale=1):
                    input_text = gr.Textbox(
                        label="Input Text (Marathi)",
                        placeholder="मराठी मजकूर येथे टाइप करा...",
                        lines=12
                    )

                # Right column: Tabbed visualizations
                with gr.Column(scale=1):
                    with gr.Tabs():
                        with gr.Tab("🎨 Token Visualization"):
                            token_viz_html = gr.HTML(label="Tokens with Boundaries")

                        with gr.Tab("📊 Statistics"):
                            stats_html = gr.HTML(label="Compression Statistics")

                        with gr.Tab("🔍 Grapheme Clusters"):
                            gr.Markdown("Base Unicode grapheme units before BPE merging:")
                            grapheme_viz_html = gr.HTML(label="Grapheme Boundaries")

            # Second row: Token IDs and Decoded Text
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### 🔢 Token IDs")
                    token_ids_output = gr.Textbox(
                        label="Encoded Token IDs",
                        lines=3,
                        interactive=False
                    )

                with gr.Column():
                    gr.Markdown("### ↩️ Decoded Text")
                    decoded_output = gr.Textbox(
                        label="Reconstructed Text",
                        lines=3,
                        interactive=False
                    )

            # Connect real-time updates with safe error handling
            input_text.change(
                fn=lambda text: safe_tokenize_wrapper(text, tokenizer),
                inputs=[input_text],
                outputs=[token_viz_html, grapheme_viz_html, stats_html, token_ids_output, decoded_output],
                show_progress="hidden"
            )

            # Examples
            gr.Markdown("### 💡 Examples")
            gr.Examples(
                examples=examples,
                inputs=[input_text],
                outputs=[token_viz_html, grapheme_viz_html, stats_html, token_ids_output, decoded_output],
                fn=lambda text: safe_tokenize_wrapper(text, tokenizer),
                cache_examples=False
            )

        with gr.Tab("Decode Token IDs"):
            gr.Markdown("Enter comma-separated token IDs to decode back to text:")

            with gr.Row():
                ids_input = gr.Textbox(
                    label="Token IDs (comma-separated)",
                    placeholder="0, 15, 23, 45, 67...",
                    lines=3
                )

            decode_btn = gr.Button("🔄 Decode", variant="primary", size="lg")

            decoded_text_output = gr.Textbox(
                label="Decoded Text",
                lines=5,
                interactive=False
            )

            # Connect decode button
            decode_btn.click(
                fn=lambda ids: decode_from_ids(ids, tokenizer),
                inputs=[ids_input],
                outputs=[decoded_text_output]
            )

        # Tokenizer statistics moved to bottom
        gr.Markdown("---")
        gr.Markdown("## 📊 Tokenizer Statistics")
        config_md = f"""
        - **Vocabulary Size:** {tokenizer.config['vocab_size']:,} tokens
        - **Base Vocabulary:** {tokenizer.config['base_vocab_size']} graphemes
        - **Merge Operations:** {tokenizer.config['num_merges']:,}
        - **Training Compression (Grapheme):** {tokenizer.config['compression_ratio_grapheme']:.2f}x
        - **Training Compression (Byte):** {tokenizer.config['compression_ratio_byte']:.2f}x
        """
        gr.Markdown(config_md)

    return demo


def main():
    parser = argparse.ArgumentParser(
        description="Launch Gradio demo for Marathi BPE tokenizer"
    )

    parser.add_argument(
        '--tokenizer-dir',
        type=str,
        default='.',
        help='Directory containing tokenizer artifacts (default: current directory)'
    )

    parser.add_argument(
        '--share',
        action='store_true',
        help='Create a public shareable link'
    )

    parser.add_argument(
        '--port',
        type=int,
        default=7860,
        help='Port to run the server on (default: 7860)'
    )

    args = parser.parse_args()

    print("=" * 70)
    print("Marathi BPE Tokenizer - Gradio Demo")
    print("=" * 70)

    # Load tokenizer
    print(f"\nLoading tokenizer from {args.tokenizer_dir}/")
    tokenizer = MarathiTokenizer(args.tokenizer_dir)
    print("✓ Tokenizer loaded successfully")

    # Create and launch interface
    print("\nLaunching Gradio interface...")
    demo = create_gradio_interface(tokenizer)

    demo.launch(
        share=args.share,
        server_port=args.port,
        server_name="0.0.0.0"  # Allow external connections
    )


if __name__ == "__main__":
    main()
