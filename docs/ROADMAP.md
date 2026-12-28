# QUEEN roadmap

## Milestone 0 — project foundation
- [x] Independent repository and project rules.
- [x] Dependency-light C++20 build skeleton and CI.

## Milestone 1 — deterministic foundations
- [x] Reversible UTF-8 byte tokenizer and tests.
- [x] Deterministic model configuration and seeded initialization.
- [x] Original decoder-only Transformer forward pass.
- [x] Forward shape, finite-logit, deterministic-seed, context-bound, token-bound, and causal-mask tests.
- [x] Tensor primitives with numerical gradient checks.
- [x] Versioned Transformer checkpoint format with complete weight save/load and round-trip tests.

## Milestone 2 — learning from feedback
- [x] Explicit correction memory with local save/load.
- [x] Exact normalized lookup to prevent unsafe fuzzy correction reuse.
- [ ] Review/approve correction examples before they enter training.
- [ ] Android app-private persistence and inspect/delete controls.

## Milestone 3 — first actual training
- [x] Trainable byte-level bigram baseline from random initialization.
- [x] Stable softmax cross-entropy and exact SGD gradient.
- [x] Training-step tracking and versioned checkpoint save/load for the bigram model.
- [x] Tests that verify loss decreases and learned predictions survive reload.
- [x] Full Transformer backpropagation through embeddings, RMSNorm, attention, SwiGLU, and residual paths.
- [x] End-to-end Transformer SGD update with gradient clipping and a loss-decrease test.
- [x] Streaming Transformer corpus trainer with epoch loop, holdout validation, interval checkpoints, and resume-from-weights.
- [x] Manually triggered GitHub Actions Cloud Trainer with corpus validation, checkpoint artifacts, and automatic checkpoint restore.
- [x] Clipped AdamW updates with bias correction, decoupled weight decay, and model-wide gradient clipping.
- [x] Versioned checkpoint v2 saves/restores AdamW moments and configuration while retaining v1 compatibility.
- [x] Token-weighted mini-batch gradient accumulation with one clipped AdamW update per batch and no discarded partial batch.
- [x] Checkpoint v3 saves/restores the exact corpus fingerprint, epoch, and next byte cursor atomically with model and optimizer state.
- [x] Cloud Trainer can pause after a bounded number of updates and resume from a cleanly saved cursor.
- [x] Knowledge Pipeline 5.0: explicit source/license manifest, streaming UTF-8 validation, Unicode NFC, exact document deduplication, deterministic document-level split, provenance index, hashes, and CI tests.
- [x] Phone-friendly GitHub Actions workflow to prepare and download the separate train/validation data artifacts.
- [x] Integrate external train and validation files into the C++ trainer with exact-resume fingerprints for both partitions.
- [x] Report token-weighted validation loss and byte-level validation perplexity; label resumed-run training loss scope clearly.
- [ ] Train and publish validation loss/perplexity curves on a documented, rights-reviewed corpus.

## Milestone 4 — useful assistant behavior
- [ ] Curated instruction examples with rights/provenance checks.
- [ ] Conversation templates, context management, stop conditions.
- [x] Configurable top-k/temperature sampling with no-repeat n-gram protection in C++ and Android inference.
- [ ] Tool calling with explicit schemas and permission boundaries.
- [ ] Safety and reliability evaluations.

## Milestone 5 — KRONIX integration
- [ ] Android NDK inference backend and JNI adapter.
- [ ] Store model and feedback memory separately in app-private storage.
- [ ] Benchmark RAM, storage, latency, and thermal behavior on target phones.
- [ ] Replace the temporary KRONIX inference adapter only after parity tests.

**Reality check:** QUEEN has an original trainable Transformer, optimizer/checkpoint machinery, an exact-resume trainer, and a reproducible corpus-preparation pipeline. It remains an untrained research baseline until a suitable corpus is supplied, the prepared partitions are connected to the trainer, training is completed, and held-out language-quality evaluations demonstrate useful behavior. The byte-level bigram baseline is separate and is not conversational.

- [x] Add an original, deterministic Russian mathematics curriculum generator for grades 1-10 to the cloud training corpus.
- [ ] Run math-focused training and measure exact-answer accuracy on a separate held-out benchmark before publishing a model.
