# QUEEN BPE tokenizer: 8K and 16K model lines

## Why this is a separate model

The original tokenizer maps each UTF-8 byte to one of 256 IDs. The original model and its 256-row embedding table remain supported as the legacy byte model.

The BPE path supports independent 8,192-ID and 16,384-ID model lines. The default trainer remains 8K; the dedicated `queen-bpe-16k-trainer.yml` workflow builds the 16K line. IDs 0–255 always represent raw bytes. IDs 256 through the selected vocabulary limit minus one are reserved for merge products learned from the training partition. The tokenizer may learn fewer than 7,936 merges for 8K or 16,128 merges for 16K when the corpus does not contain enough repeated pairs; unused IDs stay reserved and are never sampled. This avoids pretending that an untrained ID is a learned wordpiece.

The BPE path creates a new Transformer checkpoint with vocabulary_size=8192 or 16384. Do not point the legacy byte trainer at this checkpoint, or point the BPE trainer at the legacy 256-token checkpoint.

## Tokenizer training

tools/queen_bpe_pipeline.py is implemented with Python's standard library only. It:

1. validates strict UTF-8 and rejects NUL bytes;
2. starts with byte fallback IDs 0–255;
3. learns pair merges from repeated whitespace-delimited UTF-8 segments;
4. trains merges on the training partition only;
5. encodes training and validation text to little-endian uint32 token streams;
6. writes a manifest with target/active vocabulary sizes and token counts.

For one corpus, use --single; the final 10% is held out before tokenizer training. For separate train/validation files, use --train and --validation. To keep token IDs stable across runs, pass --tokenizer-in with the existing tokenizer model. The pipeline then reuses that merge table rather than retraining it.

## File formats

The tokenizer model is a compact binary file:

- 8-byte magic: QNBPE01 followed by a NUL byte;
- uint32 target vocabulary size (8,192 or 16,384);
- uint32 merge count;
- for each merge, uint32 left token ID and uint32 right token ID.

The new token stream format is:

- 8-byte magic: QNTOK01 followed by a NUL byte;
- uint32 target vocabulary size;
- uint32 active vocabulary size;
- uint64 token count;
- token_count little-endian uint32 token IDs.

The C++ loader verifies file length, magic, token ranges, vocabulary size, and merge ordering. The C++ tokenizer can decode all active token IDs back to the original UTF-8 byte sequence.

## Training and resume

Build using CMake and run the Python pipeline, then:

    ./build/queen_bpe_transformer_train train.qtk validation.qtk \
      queen_bpe_8192.bpe weights/queen_bpe_8192.ckpt 1 0.001 4 0 false

Arguments after the checkpoint are: additional epochs, learning rate, mini-batch windows, maximum updates per run, and whether to reset the cursor if tokenized data changes.

The BPE trainer saves a checkpoint after every completed optimizer batch. Checkpoint version 3 already stores model dimensions, trainable weights, AdamW moments, and the trainer cursor. The exact tokenizer-file FNV-1a fingerprint is also stored in the model initialization-seed field; the trainer, exam, and Android loader compare it before accepting a checkpoint/tokenizer pair. This fingerprint detects accidental mix-ups but is not a cryptographic security proof. The BPE workflow stores the tokenizer and checkpoint together as one artifact named queen-bpe-checkpoint.

To resume, restore both files. The tokenizer is reused exactly, and the token-stream fingerprint is checked. If only the training corpus has changed, set reset_cursor_on_corpus_change=true to preserve weights and optimizer moments while restarting the cursor. If the tokenizer changes, the safest migration is a new checkpoint path and a new training run.

## Generation

Run:

    ./build/queen_bpe_model_exam weights/queen_bpe_8192.ckpt queen_bpe_8192.bpe

The exam loads the model and matching tokenizer, checks Russian and English encode/decode round trips, and samples only IDs below active_vocabulary_size. Reserved output rows are therefore not emitted as unknown text.

A tokenizer exam is not a language-understanding exam. A checkpoint that loads and generates text has not necessarily learned correct answers, dialogue structure, or memory. Use held-out loss/perplexity and separate behavioral tests before describing QUEEN as conversational.

## KRONIX Android runtime

The Android native runtime links the same BPE tokenizer source as the desktop trainer and accepts both 8K and 16K checkpoints. In Settings → Brain, choose **Import BPE model 8K / 16K**. Select the matching .ckpt first, then the .bpe tokenizer from the same training artifact. The app validates both before storing the active pair in its private app files and SharedPreferences.

On the next launch, KRONIX restores that saved checkpoint/tokenizer pair automatically. During generation it BPE-encodes the user prompt, runs the matching 8,192- or 16,384-row Transformer, masks reserved (not yet learned) IDs from sampling, and decodes generated IDs through the matching tokenizer. The legacy one-file 256-byte .ckpt import remains available and continues to use the byte tokenizer.

Never mix a checkpoint from one training run with a tokenizer from another run: token IDs are defined by the exact merge table saved in the .bpe file. The app now rejects mismatched pairs using the stored tokenizer fingerprint, even when both files advertise an 8,192- or 16,384-ID vocabulary.

## Limitations

BPE reduces the number of model positions needed to represent common text pieces; it does not add knowledge by itself. The current model dimensions remain small (context 128, embedding 64, two Transformer layers). The size and quality of the bilingual corpus, the dialogue format, the number of updates, and measured validation behavior remain major limits. The BPE model begins with fresh random weights; the old byte-model weights are not resized or copied into it.


## Building the 16K line

Run **Actions → QUEEN BPE 16K Trainer → Run workflow**. This workflow uses `--vocab-size 16384`, stores its checkpoint/tokenizer under `queen_bpe_16384.*`, and uploads a separate `queen-bpe-16k-checkpoint` artifact. It never restores or overwrites the 8K checkpoint. A 16K checkpoint starts from fresh weights and must be imported together with its matching `.bpe` file.
