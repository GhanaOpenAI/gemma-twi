# gemma-twi

Twi-focused Gemma-3-1B finetuning for English↔Twi translation with bracket-preserving terminology control.

## Model
- **Base**: `AfriSpeech/gemma-3-1b-translate-sft-best`
- **Name**: `gemma-twi`
- **HF Repo**: `ghanaopenai/gemma-3-1b-ghana-mt-twi`

## Data Sources (All Human-Generated)
- **Jehovah's Witness publications** (JW.org) - parallel texts in Twi/English/Chinese
- **Bible translations** - multiple Twi/English/Chinese Bible versions
- All data is human-translated, high-quality parallel corpora

## Training
- **Data**: Twi subset from Ghana MT corpus (tiny scale with coverage selection)
  - Train: 615,094 examples
  - Val: 122,289 examples
  - Directions: `twi2en`, `en2twi`, `zh2twi`, `twi2zh`
- **Coverage**: Separate instruction/response word coverage (near-minimal set cover)
- **Tokenizer**: Expanded Gemma tokenizer with Twi vocabulary
- **Hardware**: NVIDIA H200 (140GB VRAM), bfloat16 + TF32
- **Epochs**: 20 (192,200 steps), early stopping patience 1 epoch
- **Batch**: 16 × 4 grad accum = 64 effective
- **Optimizer**: AdamW, lr=3e-5, warmup 500 steps, cosine decay

## Structure
```
training/       # Training loop, checkpointing, metrics
data_prep/      # Coverage selection, multiscale building, bracketing
inference/      # Generation utilities
scripts/        # Training runner, push, verification
config/         # Training hyperparameters
```

## Quick Start
```bash
# Training
./scripts/run_twi_train.sh

# Inference
python inference/generate.py --checkpoint checkpoints_twi/step_5000 --text "Translate to Twi: Hello world"
```

## License
Data: CC-BY-NC-4.0 (JW.org / Bible sources)
Code: MIT
