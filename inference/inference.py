#!/usr/bin/env python3
"""Interactive CLI & Python inference for Liberian English / Kolokwa G2P.

Usage:
    python inference.py "da man dey go drink cold water"
    python inference.py --word water
"""
import sys, argparse
from pathlib import Path
from phonemize import Phonemizer

def main():
    parser = argparse.ArgumentParser(description="Liberian English / Kolokwa G2P Inference")
    parser.add_argument("text", nargs="*", default=["da man dey go drink cold water"], help="Text or sentence to phonemize")
    parser.add_argument("--model", default="best_model.pt", help="Path to best_model.pt checkpoint")
    parser.add_argument("--lang", default="en_lr", help="Language code (default: en_lr)")
    args = parser.parse_args()

    input_text = " ".join(args.text) if isinstance(args.text, list) else args.text

    model_path = Path(args.model)
    if not model_path.exists():
        # Fallback to local directory
        model_path = Path(__file__).parent / "best_model.pt"

    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {model_path}. Download from Hugging Face: michsethowusu/kolokwa-g2p")

    phonemizer = Phonemizer.from_checkpoint(str(model_path))
    ipa_result = phonemizer(input_text, lang=args.lang)

    print(f"Input : {input_text}")
    print(f"IPA   : {ipa_result}")

if __name__ == "__main__":
    main()
