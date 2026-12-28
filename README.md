# QUEEN ENGINE

**QUEEN** is an independent, from-scratch language-model research project intended to become the reasoning and generation engine behind KRONIX.

## Non-negotiable project rule

QUEEN will not bundle or disguise GPT, Claude, Gemini, Qwen, Llama, or another pretrained model as its own. Its model architecture, tokenizer, training pipeline, inference runtime, and model weights are developed as this project's own work.

## Current status

The repository contains an original decoder-only Transformer with a complete next-token forward and backward path. The model supports clipped SGD and decoupled AdamW updates, with global gradient clipping. AdamW moments, its step counter, and its fixed hyperparameters are stored in versioned checkpoint v2; checkpoint v3 additionally stores the exact training corpus identity, epoch, and next byte cursor in the same atomic file. The loader remains compatible with checkpoint v1 and v2 files.

QUEEN Transformer Exact Resume Trainer 4.0 reads UTF-8 byte corpora in context-sized windows, reserves the final 10% for validation, reports metrics after each completed epoch, and atomically saves model weights, AdamW state, and the next training cursor after every completed mini-batch. It accumulates token-weighted gradients from up to 128 independent windows (default 4) and applies one clipped AdamW update per batch. The corpus is streamed from disk; the complete file is not loaded into RAM by the trainer.

**Knowledge Pipeline 5.0** adds an auditable source manifest, explicit license allow-list, streaming UTF-8 validation, Unicode NFC normalization, exact document deduplication, deterministic whole-document train/validation splitting, SHA-256 provenance, and a phone-friendly GitHub Actions workflow. It produces separate `train.txt` and `validation.txt` artifacts plus an index and report. This data-preparation step does not itself train the model.

QUEEN also contains a separate trainable byte-level bigram baseline and explicit correction memory. The bigram model is a tiny next-byte statistical baseline, not a capable conversational AI. The Transformer is trainable from random initialization, but it has not yet been trained on a large, curated language corpus and must not be presented as a capable assistant.

The inference path now uses top-k/temperature sampling and a no-repeat n-gram constraint in the KRONIX Android adapter. This can reduce greedy-generation loops, but it does not add knowledge or fix weak model weights. See [docs/GENERATION.md](docs/GENERATION.md).

## Transformer training

Build with CMake and run:

    cmake -S . -B build -DQUEEN_BUILD_TESTS=ON -DQUEEN_BUILD_TOOLS=ON
    cmake --build build --parallel

Then train or resume:

    ./build/queen_transformer_train <corpus.txt> <weights.ckpt> [epochs] [learning_rate] [checkpoint_every_steps] [beta1] [beta2] [epsilon] [weight_decay] [mini_batch_size] [max_updates_per_run]

Defaults are 1 additional epoch, learning rate 0.001, checkpoint interval 1000 steps, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01, and mini_batch_size=4. `checkpoint_every_steps` controls periodic progress log messages; the trainer saves an atomic checkpoint after every completed batch. When a checkpoint exists, the trainer restores its model weights, AdamW moments, epoch, and exact next corpus byte offset. The corpus content, context length, and mini-batch size must match the saved cursor; learning rate may change between runs, while beta1, beta2, epsilon, and weight_decay must match the saved optimizer configuration. Set `max_updates_per_run` to a positive number to pause cleanly after that many updates; 0 means unlimited.

The current trainer still reserves the final 10% of its single input corpus by byte offset. It does not yet accept the Knowledge Pipeline's separate document-level train and validation files. That explicit integration is the next trainer milestone; do not concatenate the prepared files and assume the document-level validation split is being honored.

## Prepare knowledge data from GitHub

The **QUEEN Knowledge Pipeline** workflow can be started from the GitHub Actions tab on a phone. Commit text sources and a JSON manifest with an explicit approved license for every source, then run the workflow. It validates and streams the files, removes exact duplicate documents, creates deterministic document-level partitions, and uploads an artifact containing:

- `train.txt` and `validation.txt`;
- `documents.jsonl` with source and partition for each document;
- `report.json` with provenance, counts, and SHA-256 hashes.

See [docs/QUEEN_KNOWLEDGE_PIPELINE.md](docs/QUEEN_KNOWLEDGE_PIPELINE.md) for the manifest format, accepted license declarations, and phone-friendly steps. The pipeline does not independently verify a license claim, verify factual correctness, or update model weights. Only add material you have the right to use; never commit private conversations, personal data, or secrets.

## Cloud training from GitHub

The **QUEEN Cloud Trainer** workflow can build and run the C++ trainer on a GitHub-hosted runner directly from the Actions tab. It accepts a committed UTF-8 corpus path, epoch count, learning rate, AdamW coefficients, mini-batch size, bounded-run limit, and resume option. Runs publish a downloadable checkpoint artifact, including a cleanly paused training cursor; the next run can restore the newest available artifact from a recent run on the same branch.

See [docs/QUEEN_CLOUD_TRAINER.md](docs/QUEEN_CLOUD_TRAINER.md) for setup steps, artifact retention, and resume limitations. The workflow does not provide training data: a suitable corpus must be prepared and checked before training.

## Planned components

- **QUEEN Core** — model lifecycle, configuration, and runtime orchestration.
- **QUEEN Neural** — the original decoder-only Transformer architecture and inference.
- **QUEEN Tokenizer** — a reversible UTF-8 byte tokenizer; a learned subword vocabulary remains future work.
- **QUEEN Trainer** — full-model Transformer SGD and AdamW training, token-weighted mini-batch accumulation, streaming corpus handling, and exact interrupted-run cursor restoration are implemented; separate document-level validation input, data shuffling, and corpus-scale quality evaluations remain future work.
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
