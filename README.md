# QUEEN ENGINE

**QUEEN** is an independent, from-scratch language-model research project intended to become the reasoning and generation engine behind KRONIX.

## Non-negotiable project rule

QUEEN will not bundle or disguise GPT, Claude, Gemini, Qwen, Llama, or another pretrained model as its own. Its model architecture, tokenizer, training pipeline, inference runtime, and model weights are developed as this project's own work.

## Current status

This repository is the initial engineering foundation, **not yet a capable conversational AI**. No pretrained weights are included. A randomly initialized network cannot produce useful language until it is trained on a suitable dataset.

## Planned components

- **QUEEN Core** — model lifecycle, configuration, and runtime orchestration.
- **QUEEN Neural** — an original decoder-only neural network architecture.
- **QUEEN Tokenizer** — an original tokenizer and vocabulary format.
- **QUEEN Trainer** — data preparation, training, checkpointing, and evaluation.
- **QUEEN Memory** — conversation context and persistent memory, kept separate from learned weights.
- **QUEEN Tools** — explicit tool interfaces for browser and application integrations.
- **QUEEN Android** — a mobile inference adapter for KRONIX.

## Development principles

1. Reproducible experiments and versioned model configurations.
2. No hidden network calls or external model fallback.
3. Clear separation between the engine, trained weights, and application UI.
4. Tests for tensor operations, tokenization, serialization, and inference.
5. Honest capability reporting: untrained checkpoints are never presented as a trained assistant.

## Initial milestone

Create a dependency-light C++20 core that builds on desktop and Android NDK, then implement and test the tokenizer, tensor primitives, model, and training pipeline incrementally.

See [docs/ROADMAP.md](docs/ROADMAP.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
