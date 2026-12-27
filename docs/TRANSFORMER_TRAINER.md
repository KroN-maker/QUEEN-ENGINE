# QUEEN Transformer AdamW Trainer 2.0

## Build

    cmake -S . -B build -DQUEEN_BUILD_TESTS=ON -DQUEEN_BUILD_TOOLS=ON
    cmake --build build --parallel

## Run

    ./build/queen_transformer_train <corpus.txt> <checkpoint.ckpt> [epochs] [learning_rate] [checkpoint_every_steps] [beta1] [beta2] [epsilon] [weight_decay]

Arguments:

- **corpus.txt** — UTF-8 text file. The trainer reads raw UTF-8 bytes because QUEEN currently uses a 256-token byte vocabulary.
- **checkpoint.ckpt** — output checkpoint. If this file already exists, the model and any saved AdamW optimizer state are restored.
- **epochs** — number of additional passes, default 1.
- **learning_rate** — per-update AdamW learning rate in (0, 1], default 0.001. It can be changed between runs without resetting the moments.
- **checkpoint_every_steps** — save interval in update steps, default 1000. Set to 0 to disable interval saves. An initial checkpoint and an end-of-epoch checkpoint are always written.
- **beta1** — first-moment coefficient in [0, 1), default 0.9.
- **beta2** — second-moment coefficient in [0, 1), default 0.999.
- **epsilon** — numerical-stability constant in (0, 1], default 1e-8.
- **weight_decay** — decoupled weight-decay coefficient in [0, 1], default 0.01.

When resuming an AdamW checkpoint, beta1, beta2, epsilon, and weight_decay must match the values saved in that checkpoint. The trainer rejects a mismatch instead of silently reinterpreting existing moment estimates. To start from fresh weights and fresh optimizer state, use a new checkpoint path or remove the old checkpoint.

## Optimizer behavior

The model computes gradients for all Transformer parameters and globally clips the gradient norm to 1.0 before passing gradients to AdamW. The optimizer uses bias-corrected first and second moments and decoupled weight decay.

Weight decay is applied to embedding and linear weight matrices. Bias vectors and RMSNorm scale vectors are excluded, following a common Transformer-training convention. The current trainer makes one optimizer update per context-sized corpus window; gradient accumulation and larger mini-batches are not implemented yet.

The existing `Model::train_step` SGD API remains available for tests and experiments. Switching from AdamW to SGD clears the saved AdamW moments so stale optimizer state cannot be reused later.

## Checkpoint format and compatibility

Checkpoint version 2 stores:
- model configuration and all Transformer weights;
- the total model training-step count;
- whether AdamW state is present;
- AdamW step count and beta1, beta2, epsilon, weight_decay;
- flattened first- and second-moment arrays in the same deterministic parameter order as the model weights;
- the existing FNV-1a 64-bit corruption checksum.

The loader continues to accept version 1 checkpoints. A v1 file restores model weights and the model step count; because it has no AdamW moments, the first AdamW update initializes fresh moment vectors. FNV-1a detects accidental corruption and is not a cryptographic integrity mechanism.

## Data handling

The trainer uses file offsets and reads at most context_length + 1 bytes at a time. It does not hold the complete corpus in memory. It reserves the last 10% of file bytes as validation data and uses the first 90% for training. Both partitions are processed in sequential windows. Each window predicts the next byte at each position; the last target byte becomes the first input byte of the next window, so no adjacent-byte transition inside a partition is skipped.

A NUL byte is rejected. The trainer assumes a UTF-8 text corpus, but tokenizes its bytes directly; run tools/prepare_corpus.py when you need strict UTF-8 decoding checks, exact-line deduplication, and a manifest. That preparation script currently reads the full source file in memory and is not designed for very large corpora. Neither tool verifies copyright or licenses. Review data rights and provenance before training.

## Metrics

At the end of each epoch the program prints:
- **train_loss** — token-weighted mean training cross-entropy measured on the predictions immediately before each update.
- **validation_loss** — token-weighted mean cross-entropy on the held-out tail; no weights are updated during validation.
- Training/validation byte counts, number of update windows, total model training steps, AdamW optimizer steps, and checkpoint path.

A falling training loss alone does not demonstrate general language ability. Compare validation loss across epochs and later evaluate on separate, curated tasks.

## Resume behavior and current limitations

A checkpoint restores model weights, model configuration, the total training-step count, and AdamW moments/configuration when present. The trainer resumes from the restored weights but starts reading the chosen corpus from its beginning on each invocation; exact epoch and byte cursor persistence is planned. It uses sequential windows and a constant learning rate within each invocation. Mini-batch accumulation, data shuffling, learned tokenization beyond bytes, and exact interrupted-run cursor restoration remain future work.
