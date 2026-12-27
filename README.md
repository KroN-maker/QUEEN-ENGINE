# QUEEN ENGINE

**QUEEN** is an independent, from-scratch language-model research project intended to become the reasoning and generation engine behind KRONIX.

## Non-negotiable project rule

QUEEN will not bundle or disguise GPT, Claude, Gemini, Qwen, Llama, or another pretrained model as its own. Its model architecture, tokenizer, training pipeline, inference runtime, and model weights are developed as this project's own work.

## Current status

The repository contains an original decoder-only Transformer with a complete next-token forward and backward path. Model::train_step updates token embeddings, positional embeddings, final RMSNorm, and every attention and SwiGLU feed-forward parameter using clipped SGD. The model can save and restore all those weights, its configuration, and its training-step count through a versioned binary checkpoint with corruption checks.

QUEEN Transformer Trainer 1.0 reads UTF-8 byte corpora in context-sized windows, reserves the final 10% for validation, reports training and validation loss after each epoch, saves checkpoints periodically and at epoch boundaries, and loads an existing checkpoint to continue updating its weights. The corpus is streamed from disk; the complete file is not loaded into RAM by the trainer.

QUEEN also contains a separate trainable byte-level bigram baseline and explicit correction memory. The bigram model is a tiny next-byte statistical baseline, not a capable conversational AI. The Transformer is trainable from random initialization, but it has not yet been trained on a large, curated language corpus and must not be presented as a capable assistant.

## Transformer training

Build with CMake and run:

    cmake -S . -B build -DQUEEN_BUILD_TESTS=ON -DQUEEN_BUILD_TOOLS=ON
    cmake --build build --parallel

Then train or resume:

    ./build/queen_transformer_train <corpus.txt> <weights.ckpt> [epochs] [learning_rate] [checkpoint_every_steps]

Defaults are 1 additional epoch, learning rate 0.01, and a checkpoint every 1000 update steps. Use checkpoint_every_steps=0 to disable interval saves; a checkpoint is still written before training and after each epoch. If the checkpoint path already exists, the trainer restores it and continues from its weights and recorded training-step count.

The final 10% of the corpus is a contiguous validation holdout. The trainer reports token-weighted mean next-byte cross-entropy for the training and validation partitions. It does not silently mix validation bytes into training.

Use tools/prepare_corpus.py for smaller corpora when exact-line deduplication and a provenance manifest are useful. That preparation tool is not a license checker, and it currently reads the source file into memory. For very large corpora, prepare and verify the source separately before passing the resulting UTF-8 text file to the streaming trainer. Check data rights and provenance before training.

## Cloud training from GitHub

The **QUEEN Cloud Trainer** workflow can build and run the C++ trainer on a GitHub-hosted runner directly from the Actions tab, including on a phone. It accepts a committed UTF-8 corpus path, epoch count, learning rate, checkpoint interval, and resume option. Successful runs publish a downloadable checkpoint artifact and the next run can restore the latest successful checkpoint.

See [docs/QUEEN_CLOUD_TRAINER.md](docs/QUEEN_CLOUD_TRAINER.md) for phone-friendly setup steps, artifact retention, and resume limitations. The workflow does not provide training data: a suitable corpus must be added to the repository, and its rights and provenance must be checked before training.

## Planned components

- **QUEEN Core** — model lifecycle, configuration, and runtime orchestration.
- **QUEEN Neural** — the original decoder-only Transformer architecture and inference.
- **QUEEN Tokenizer** — a reversible UTF-8 byte tokenizer; a learned subword vocabulary remains future work.
- **QUEEN Trainer** — full-model Transformer SGD training, loss evaluation, and checkpointing are implemented; AdamW, optimizer-state checkpointing, more sophisticated batching, and corpus-scale quality evaluations remain future work.
- **QUEEN Memory** — conversation history and user-approved persistent facts, kept separate from learned weights.
- **QUEEN Tools** — explicit tool interfaces for browser and application integrations.
- **QUEEN Android** — a future mobile inference adapter for KRONIX.

## Development principles

1. Reproducible experiments and versioned model configurations.
2. No hidden network calls or external model fallback.
3. Clear separation between the engine, trained weights, and application UI.
4. Tests for tensor operations, tokenization, serialization, and inference.
5. Honest capability reporting: untrained checkpoints are never presented as a trained assistant.

See [docs/ROADMAP.md](docs/ROADMAP.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/TRANSFORMER_GRADIENTS.md](docs/TRANSFORMER_GRADIENTS.md), [docs/TRANSFORMER_TRAINER.md](docs/TRANSFORMER_TRAINER.md), and [docs/TRAINING_BASELINE.md](docs/TRAINING_BASELINE.md).
