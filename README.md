# QUEEN ENGINE

**QUEEN** is an independent, from-scratch language-model research project intended to become the reasoning and generation engine behind KRONIX.

## Non-negotiable project rule

QUEEN will not bundle or disguise GPT, Claude, Gemini, Qwen, Llama, or another pretrained model as its own. Its model architecture, tokenizer, training pipeline, inference runtime, and model weights are developed as this project's own work.

## Current status

The repository contains an original decoder-only Transformer with a complete next-token forward and backward path. Model::train_step updates token embeddings, positional embeddings, final RMSNorm, and every attention and SwiGLU feed-forward parameter using clipped SGD. The model can save and restore all those weights, its configuration, and its training-step count through a versioned binary checkpoint with corruption checks.

QUEEN also contains a separate trainable byte-level bigram baseline and explicit correction memory. The bigram model is a tiny next-byte statistical baseline, not a capable conversational AI. The Transformer is trainable from random initialization, but it has not yet been trained on a large, curated language corpus and must not be presented as a capable assistant.

## Planned components

- **QUEEN Core** — model lifecycle, configuration, and runtime orchestration.
- **QUEEN Neural** — the original decoder-only Transformer architecture and inference.
- **QUEEN Tokenizer** — a reversible UTF-8 byte tokenizer; a learned subword vocabulary remains future work.
- **QUEEN Trainer** — full-model Transformer SGD training and checkpointing are implemented; AdamW, batching, corpus-scale training, and held-out evaluation remain future work.
- **QUEEN Memory** — conversation history and user-approved persistent facts, kept separate from learned weights.
- **QUEEN Tools** — explicit tool interfaces for browser and application integrations.
- **QUEEN Android** — a future mobile inference adapter for KRONIX.

## Development principles

1. Reproducible experiments and versioned model configurations.
2. No hidden network calls or external model fallback.
3. Clear separation between the engine, trained weights, and application UI.
4. Tests for tensor operations, tokenization, serialization, and inference.
5. Honest capability reporting: untrained checkpoints are never presented as a trained assistant.

## Initial milestone

Create a dependency-light C++20 core that builds on desktop and Android NDK, then implement and test the tokenizer, tensor primitives, model, and training pipeline incrementally.

See [docs/ROADMAP.md](docs/ROADMAP.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/TRANSFORMER_GRADIENTS.md](docs/TRANSFORMER_GRADIENTS.md), and [docs/TRAINING_BASELINE.md](docs/TRAINING_BASELINE.md).
