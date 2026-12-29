# QUEEN ENGINE

**QUEEN** is an independent, from-scratch language-model research project intended to become the reasoning and generation engine behind KRONIX.

## Non-negotiable project rule

QUEEN will not bundle or disguise GPT, Claude, Gemini, Qwen, Llama, or another pretrained model as its own. Its model architecture, tokenizer, training pipeline, inference runtime, and model weights are developed as this project's own work.

## Current status

The repository contains an original decoder-only Transformer with a complete next-token forward and backward path. The model supports clipped SGD and decoupled AdamW updates, with global gradient clipping. AdamW moments, its step counter, and its fixed hyperparameters are stored in versioned checkpoint v2; checkpoint v3 additionally stores the exact training corpus identity, epoch, and next byte cursor in the same atomic file. The loader remains compatible with checkpoint v1 and v2 files.

QUEEN Transformer Exact Resume Trainer 4.0 remains the legacy byte-level training path: it reads UTF-8 corpora as byte IDs, reserves the final 10% for validation, reports metrics after each completed epoch, and atomically saves model weights, AdamW state, and the next training cursor after every completed mini-batch. The original 256-byte model and its checkpoint are retained unchanged. It accumulates token-weighted gradients from up to 128 independent windows (default 4) and applies one clipped AdamW update per batch. The corpus is streamed from disk; the complete file is not loaded into RAM by the trainer.

**Knowledge Pipeline 5.0** adds an auditable source manifest, explicit license allow-list, streaming UTF-8 validation, Unicode NFC normalization, exact document deduplication, deterministic whole-document train/validation splitting, SHA-256 provenance, and a phone-friendly GitHub Actions workflow. It produces separate `train.txt` and `validation.txt` artifacts plus an index and report. This data-preparation step does not itself train the model.

QUEEN also contains a separate trainable byte-level bigram baseline and explicit correction memory. The bigram model is a tiny next-byte statistical baseline, not a capable conversational AI. The Transformer is trainable from random initialization, but it has not yet been trained on a large, curated language corpus and must not be presented as a capable assistant.

The new BPE path adds a reversible, bilingual byte-fallback tokenizer with an 8,192-ID model capacity. It learns up to 7,936 merge rules from the training partition only; when a corpus supports fewer merges, unused IDs remain reserved and are masked from generation. The separate BPE Transformer uses its own 8,192-row embedding/output vocabulary and a new checkpoint path, so the existing 256-byte checkpoint is never resized or overwritten. The tokenizer file and matching checkpoint are restored and published together.

The KRONIX Android JNI runtime can now load the BPE checkpoint and its matching .bpe tokenizer as a pair. It encodes prompts and decodes generated subword tokens with the same merge table, masks reserved IDs during sampling, and restores the selected pair on app restart. The legacy 256-byte model import remains supported. In Settings → Brain, choose “Import BPE model 8192”, then select the matching checkpoint and tokenizer from one training artifact.

The inference path now uses top-k/temperature sampling and a no-repeat n-gram constraint in the KRONIX Android adapter. This can reduce generation loops, but it does not add knowledge or fix weak model weights. See [docs/GENERATION.md](docs/GENERATION.md).

## Transformer training

Build with CMake and run:

    cmake -S . -B build -DQUEEN_BUILD_TESTS=ON -DQUEEN_BUILD_TOOLS=ON
    cmake --build build --parallel

Then train or resume:

    ./build/queen_transformer_train <corpus.txt> <weights.ckpt> [epochs] [learning_rate] [checkpoint_every_steps] [beta1] [beta2] [epsilon] [weight_decay] [mini_batch_size] [max_updates_per_run]

Defaults are 1 additional epoch, learning rate 0.001, checkpoint interval 1000 steps, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01, and mini_batch_size=4. `checkpoint_every_steps` controls periodic progress log messages; the trainer saves an atomic checkpoint after every completed batch. When a checkpoint exists, the trainer restores its model weights, AdamW moments, epoch, and exact next corpus byte offset. The corpus content, context length, and mini-batch size must match the saved cursor; learning rate may change between runs, while beta1, beta2, epsilon, and weight_decay must match the saved optimizer configuration. Set `max_updates_per_run` to a positive number to pause cleanly after that many updates; 0 means unlimited.

The current trainer still reserves the final 10% of its single input corpus by byte offset. It does not yet accept the Knowledge Pipeline's separate document-level train and validation files. That explicit integration is the next trainer milestone; do not concatenate the prepared files and assume the document-level validation split is being honored.

## Bilingual BPE 8192 training

The **QUEEN BPE 8192 Trainer** is a separate workflow and model line. It learns byte-pair merges from the training partition, keeps the full 256-byte fallback for unseen Russian/English text, and writes uint32 token streams for the C++ Transformer trainer. For a single corpus, the final 10% is held out before tokenizer training. For separate train/validation files, the tokenizer is learned from the training file only.

For a local run:

    python3 tools/queen_bpe_pipeline.py --single corpus.txt \
      --tokenizer-out build/queen_bpe_8192.bpe \
      --train-out build/train.qtk \
      --validation-out build/validation.qtk \
      --manifest-out build/bpe-manifest.json

    ./build/queen_bpe_transformer_train build/train.qtk build/validation.qtk \
      build/queen_bpe_8192.bpe weights/queen_bpe_8192.ckpt 1 0.001 4 0 false

    ./build/queen_bpe_model_exam weights/queen_bpe_8192.ckpt \
      build/queen_bpe_8192.bpe

To continue training, reuse the exact tokenizer file and checkpoint together. If the tokenized corpus changes, the trainer rejects the resume unless reset_cursor_on_corpus_change=true; that option preserves learned weights and AdamW moments while restarting the cursor. The BPE artifact contains queen_bpe_8192.ckpt and queen_bpe_8192.bpe as a matched pair. The old byte checkpoint remains separate.

See [docs/BPE_TOKENIZER.md](docs/BPE_TOKENIZER.md) for the file formats, tokenizer behavior, and migration details. The larger vocabulary does not by itself make QUEEN conversational: model quality still depends on corpus size, dialogue structure, training time, and measured validation/exam results.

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
- **QUEEN Tokenizer** — legacy reversible byte tokenizer plus a new byte-fallback BPE tokenizer with 8,192-ID model capacity and English/Russian support.
- **QUEEN Trainer** — the legacy byte trainer and the separate BPE/8192 AdamW trainer are implemented with validation metrics, token-weighted mini-batches, checkpointed optimizer state, and resumable cursors; broader corpus-scale and behavioral evaluations remain necessary.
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


## QUEEN BPE 16K

A separate 16,384-token BPE model line is available through [Actions → QUEEN BPE 16K Trainer](https://github.com/KroN-maker/QUEEN-ENGINE/actions/workflows/queen-bpe-16k-trainer.yml). It uses its own `queen_bpe_16384.ckpt` and `.bpe` files; the existing 8K checkpoint and trainer remain separate. KRONIX accepts both checkpoint sizes and requires the matching tokenizer file when importing a BPE model.
