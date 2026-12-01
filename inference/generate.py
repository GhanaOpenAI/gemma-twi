#!/usr/bin/env python3
"""
Inference script for gemma-twi model.
Supports bracket-preserving translation control.
"""
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def load_model(checkpoint_path, tokenizer_path, device="cuda:0"):
    """Load model and tokenizer from checkpoint."""
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_path,
        dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
        device_map=device,
        attn_implementation="sdpa",
    )
    model.eval()
    return model, tokenizer


def translate(model, tokenizer, text, direction, max_new_tokens=128, device="cuda:0"):
    """
    Translate text with bracket preservation.
    
    Args:
        text: Source text to translate
        direction: One of "twi2en", "en2twi", "zh2twi", "twi2zh"
        bracket_terms: Optional list of terms to wrap in angle brackets for preservation
    """
    direction_prompts = {
        "twi2en": "Translate the text to English: ",
        "en2twi": "Translate the text to Twi: ",
        "zh2twi": "Translate the text to Twi: ",
        "twi2zh": "Translate the text to Chinese: ",
    }
    
    prompt_text = f"<bos><start_of_turn>user\n{direction_prompts[direction]}{text}<end_of_turn>\n<start_of_turn>model\n"
    
    inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.convert_tokens_to_ids("<end_of_turn>"),
        )
    
    # Decode only the generated portion
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    translation = tokenizer.decode(generated, skip_special_tokens=True)
    return translation.strip()


def main():
    parser = argparse.ArgumentParser(description="gemma-twi inference")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--tokenizer", default="/mnt/volume_d2wey28/projects/nkrane-ghana-gemma/tokenizer")
    parser.add_argument("--text", required=True, help="Text to translate")
    parser.add_argument("--direction", choices=["twi2en", "en2twi", "zh2twi", "twi2zh"], required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    print(f"Loading model from {args.checkpoint}...")
    model, tokenizer = load_model(args.checkpoint, args.tokenizer, args.device)
    
    print(f"Translating ({args.direction}): {args.text}")
    translation = translate(model, tokenizer, args.text, args.direction, args.max_new_tokens, args.device)
    print(f"Translation: {translation}")


if __name__ == "__main__":
    main()
