# QuantLoRA: Instruction-Tuning Qwen2.5-1.5B

Supervised fine-tuning (SFT) of `Qwen/Qwen2.5-1.5B` using LoRA and 4-bit quantization on a subset of Databricks' Dolly-15k instruction dataset, run on Google Colab.

## Overview

This project fine-tunes a 1.5B-parameter causal language model to follow instructions, using parameter-efficient techniques to make training feasible on a free-tier Colab GPU. The pipeline covers data preparation, tokenization with instruction-masked labels, LoRA training, held-out evaluation, and inference.

## Setup

- **Base model:** `Qwen/Qwen2.5-1.5B`
- **Dataset:** [Databricks Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) — 1,000 training examples / 200 evaluation examples, sampled and split with a fixed seed
- **Fine-tuning method:** LoRA (`r=8`, `alpha=64`, dropout `0.05`) applied to attention and MLP projection layers
- **Quantization:** 4-bit NF4 (`bitsandbytes`), with `bfloat16` compute dtype
- **Training:** Hugging Face `Trainer`, `bf16` precision, `paged_adamw_8bit` optimizer, gradient checkpointing enabled
- **Environment:** Google Colab (free-tier GPU)

## Data format

Each example is formatted as an instruction/response pair, with an optional context block for examples that require it:

```
### Instruction:
<instruction>

### Context:
<context, if present>

### Response:
<response><EOS>
```

Loss is computed only on the response portion — the instruction (and context, if present) is masked out of the labels (`-100`), so the model is trained to generate responses, not to reproduce prompts. The end-of-sequence token is explicitly appended and included in the labels so the model learns where a response should stop.

## Evaluation

The dataset was split into training and held-out evaluation sets, with evaluation run after each epoch (`eval_strategy="epoch"`) to track validation loss alongside training loss.

| Epoch | Training Loss | Validation Loss |
|-------|---------------|------------------|
| 1     | 1.748         | 1.785            |
| 2     | 1.405         | 1.844            |

Validation loss increased between epoch 1 and epoch 2 despite training loss continuing to fall — a sign the model began overfitting in the second epoch. Based on this, the epoch 1 checkpoint was selected as the better-generalizing model rather than defaulting to the final checkpoint.

## Example output

**Instruction:** *"Explain what photosynthesis is in simple terms."*

**Response:**
> Photosynthesis is the process by which plants and some other organisms use sunlight to turn carbon dioxide and water into food.

Generated using standard sampling (`temperature=0.8`, `top_p=0.9`) with no repetition-penalty workarounds — the model reliably stops on its own due to the explicit EOS training.

## Key implementation details

- **Token length filtering:** dataset token lengths were profiled (min/max/percentiles) before choosing a `max_length` for tokenization, based on the actual distribution rather than a default guess.
- **Precision consistency:** quantization compute dtype (`bfloat16`) matches training precision (`bf16=True`) to avoid numerical instability.
- **Checkpoint selection by evaluation, not by default:** rather than assuming the final epoch is best, checkpoint choice was driven by comparing validation loss across epochs.

## What I'd improve next

- Save checkpoints to persistent storage (Google Drive) during training rather than local Colab disk, to avoid losing checkpoints on session disconnect
- Filter out the small fraction (~5%) of training examples exceeding the chosen `max_length`, removing any truncation risk for outlier-length examples
- Expand the evaluation set for a more reliable validation loss signal
- Extend to a reward model / preference-based training stage on top of this SFT model

## Tech stack

`transformers`, `peft`, `bitsandbytes`, `datasets`, PyTorch, Google Colab
