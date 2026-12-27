# QUEEN Transformer Exact Resume Trainer 4.0

## Build

    cmake -S . -B build -DQUEEN_BUILD_TESTS=ON -DQUEEN_BUILD_TOOLS=ON
    cmake --build build --parallel

## Run

    ./build/queen_transformer_train <corpus.txt> <checkpoint.ckpt> [epochs] [learning_rate] [checkpoint_every_steps] [beta1] [beta2] [epsilon] [weight_decay] [mini_batch_size] [max_updates_per_run]

Arguments:

- **corpus.txt** — UTF-8 text file. The trainer reads raw UTF-8 bytes because QUEEN currently uses a 256-token byte vocabulary.
- **checkpoint.ckpt** — output checkpoint. If this file already exists, the model and any saved AdamW optimizer state are restored.
- **epochs** — number of additional passes, default 1.
- **learning_rate** — per-update AdamW learning rate in (0, 1], default 0.001. It can be changed between runs without resetting the moments.
- **checkpoint_every_steps** — retained as a periodic checkpoint log interval for CLI compatibility, default 1000. The checkpoint itself is now saved after every completed mini-batch, regardless of this value, so the exact cursor is never intentionally left behind the latest saved update.
- **beta1** — first-moment coefficient in [0, 1), default 0.9.
- **beta2** — second-moment coefficient in [0, 1), default 0.999.
- **epsilon** — numerical-stability constant in (0, 1], default 1e-8.
- **weight_decay** — decoupled weight-decay coefficient in [0, 1], default 0.01.
- **mini_batch_size** — number of independent context windows accumulated before one optimizer update, from 1 to 128, default 4. It must remain unchanged when resuming an exact cursor.
- **max_updates_per_run** — maximum optimizer updates in this invocation, default 0 (unlimited). A positive value pauses successfully after a complete batch checkpoint, allowing another invocation to continue at the saved byte cursor.

When resuming an AdamW checkpoint, beta1, beta2, epsilon, and weight_decay must match the values saved in that checkpoint. The trainer rejects a mismatch instead of silently reinterpreting existing moment estimates. The learning rate can be changed between runs. The corpus bytes, context length, and mini-batch size must match the saved training progress, because changing any of them would invalidate the exact cursor. To start from fresh weights and fresh optimizer state, use a new checkpoint path or remove the old checkpoint.

## Mini-batch accumulation

The trainer reads each context-sized window into a `TrainingExample` and collects up to `mini_batch_size` examples. The model performs forward/backward for each example, accumulates its gradients weighted by the number of target bytes in that example, and divides by the total number of target bytes in the batch. It then applies global gradient clipping once to the averaged batch gradient and performs exactly one AdamW update.

This token-weighted averaging also handles a shorter final window correctly; a short window does not receive the same weight as a full context window. The final incomplete batch is flushed at the end of the training partition, so no training examples are discarded. Validation still evaluates one window at a time and never updates weights.

The model computes gradients for all Transformer parameters. AdamW uses bias-corrected first and second moments and decoupled weight decay. Weight decay is applied to embedding and linear weight matrices. Bias vectors and RMSNorm scale vectors are excluded, following a common Transformer-training convention.

Each training window contains at most context_length next-byte examples. Mini-batch size counts windows, not tokens. The maximum accepted batch size is 128 to bound input buffering. The model processes examples sequentially during backpropagation, so it does not retain every example's full activation cache at once.

The existing `Model::train_step` SGD and `Model::train_step_adamw` single-window APIs remain available. `Model::train_batch_adamw` performs one token-weighted accumulated update. Switching from AdamW to SGD clears the saved AdamW moments so stale optimizer state cannot be reused later.

## Checkpoint format and compatibility

Checkpoint version 3 stores the following training-resume metadata in the same checksummed file as the model and optimizer:
- corpus content fingerprint and byte size;
- training partition size and context length;
- mini-batch size;
- next epoch index and next unread byte offset.

Checkpoint version 2 stores:
- model configuration and all Transformer weights;
- the total optimizer-update count;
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
- **train_loss** — token-weighted mean training cross-entropy measured on the predictions immediately before each batch update.
- **validation_loss** — token-weighted mean cross-entropy on the held-out tail; no weights are updated during validation.
- Training/validation byte counts, number of optimizer update batches, total model training steps, AdamW optimizer steps, mini-batch size, and checkpoint path.

A falling training loss alone does not demonstrate general language ability. Compare validation loss across epochs and later evaluate on separate, curated tasks.

## Exact resume behavior and current limitations

A v3 checkpoint restores model weights, model configuration, the total optimizer-update count, AdamW moments/configuration, corpus fingerprint, epoch, and exact next byte offset. Each completed mini-batch advances the cursor and atomically replaces the single checkpoint file. A process stopped between updates can therefore resume from the last fully saved batch; an update that had not yet been checkpointed is never represented as completed. A bounded run (`max_updates_per_run`) pauses only after such a complete batch.

The trainer rejects a changed corpus, context length, or mini-batch size rather than silently applying a stale cursor. Legacy v1/v2 checkpoints load, but do not contain a cursor; the first v4 trainer run upgrades them by beginning at the start of the selected corpus. The corpus fingerprint uses FNV-1a as an accidental-change detector, not as a cryptographic integrity guarantee. The trainer still uses sequential windows, byte-level tokenization, and a constant learning rate within each invocation. Data shuffling, learned tokenization beyond bytes, and corpus-scale quality evaluations remain future work.
