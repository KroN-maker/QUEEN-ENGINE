# QUEEN Transformer Trainer 1.0

## Build

    cmake -S . -B build -DQUEEN_BUILD_TESTS=ON -DQUEEN_BUILD_TOOLS=ON
    cmake --build build --parallel

## Run

    ./build/queen_transformer_train <corpus.txt> <checkpoint.ckpt> [epochs] [learning_rate] [checkpoint_every_steps]

Arguments:

- **corpus.txt** — UTF-8 text file. The trainer reads raw UTF-8 bytes, because QUEEN currently uses a 256-token byte vocabulary.
- **checkpoint.ckpt** — output checkpoint. If this file already exists, the model is loaded and its weights/training-step counter are restored.
- **epochs** — number of additional passes, default 1.
- **learning_rate** — constant SGD learning rate in (0, 1], default 0.01.
- **checkpoint_every_steps** — save interval in update steps, default 1000. Set to 0 to disable interval saves. An initial checkpoint and an end-of-epoch checkpoint are always written.

## Data handling

The trainer uses file offsets and reads at most context_length + 1 bytes at a time. It does not hold the complete corpus in memory. It reserves the last 10% of file bytes as validation data and uses the first 90% for training. Both partitions are processed in sequential windows. Each window predicts the next byte at each position; the last target byte becomes the first input byte of the next window, so no adjacent-byte transition inside a partition is skipped.

A NUL byte is rejected. The trainer assumes a UTF-8 text corpus, but tokenizes its bytes directly; run tools/prepare_corpus.py when you need strict UTF-8 decoding checks, exact-line deduplication, and a manifest. That preparation script currently reads the full source file in memory and is not designed for very large corpora. Neither tool verifies copyright or licenses. Review data rights and provenance before training.

## Metrics

At the end of each epoch the program prints:
- **train_loss** — token-weighted mean training cross-entropy measured on the predictions immediately before each update.
- **validation_loss** — token-weighted mean cross-entropy on the held-out tail; no weights are updated during validation.
- Training/validation byte counts, number of update windows, total model training steps, and checkpoint path.

A falling training loss alone does not demonstrate general language ability. Compare validation loss across epochs and later evaluate on separate, curated tasks.

## Resume behavior and current limitations

A checkpoint restores all Transformer weights, model configuration, and the training-step counter. The current optimizer is clipped SGD and has no momentum buffers. The trainer resumes from the restored weights but starts reading the chosen corpus from its beginning on each invocation; exact epoch and byte cursor persistence is planned. The trainer uses sequential windows and a constant learning rate. AdamW, mini-batches, data shuffling, tokenization beyond bytes, and exact interrupted-run cursor restoration are future work.
