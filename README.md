# QUEEN ENGINE

**QUEEN** is an independent, from-scratch language-model research project intended to become the reasoning and generation engine behind KRONIX.

## Non-negotiable project rule

QUEEN will not bundle or disguise GPT, Claude, Gemini, Qwen, Llama, or another pretrained model as its own. Its model architecture, tokenizer, training pipeline, inference runtime, and model weights are developed as this project's own work.

## Current status

The repository now contains an original decoder-only Transformer forward pass, explicit correction memory, and a genuinely trainable byte-level bigram baseline. The bigram baseline can update its own weights from approved corrections and save/load checkpoints. It is a tiny next-byte statistical model, **not a capable conversational AI**. The Transformer is still randomly initialized and does not yet have backpropagation.

## Planned components

- **QUEEN Core** — model lifecycle, configuration, and runtime orchestration.
- **QUEEN Neural** — an original decoder-only neural network architecture.
- **QUEEN Tokenizer** — an original tokenizer and vocabulary format.
- **QUEEN Trainer** — currently includes stable softmax cross-entropy, online SGD, loss evaluation, and checkpointing for the bigram baseline; Transformer training is still under development.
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

See [docs/ROADMAP.md](docs/ROADMAP.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and [docs/TRAINING_BASELINE.md](docs/TRAINING_BASELINE.md).
