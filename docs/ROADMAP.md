# QUEEN roadmap

## Milestone 0 — project foundation
- [x] Independent repository and project rules.
- [x] Dependency-light C++20 build skeleton and CI.

## Milestone 1 — deterministic foundations
- [x] Reversible UTF-8 byte tokenizer and tests.
- [x] Deterministic model configuration and seeded initialization.
- [x] Original decoder-only Transformer forward pass.
- [x] Forward shape, finite-logit, deterministic-seed, context-bound, token-bound, and causal-mask tests.
- [ ] Tensor kernels with numerical gradient checks.
- [ ] Transformer checkpoint format.

## Milestone 2 — learning from feedback
- [x] Explicit correction memory with local save/load.
- [x] Exact normalized lookup to prevent unsafe fuzzy correction reuse.
- [ ] Review/approve correction examples before they enter training.
- [ ] Android app-private persistence and inspect/delete controls.

## Milestone 3 — first actual training
- [x] Trainable byte-level bigram baseline from random initialization.
- [x] Stable softmax cross-entropy and exact SGD gradient.
- [x] Training-step tracking and versioned checkpoint save/load.
- [x] Tests that verify loss decreases and learned predictions survive reload.
- [ ] Mini-batch accumulation and AdamW.
- [ ] Corpus loader, provenance manifest, deduplication, and held-out split.
- [ ] Train and publish validation loss/perplexity curves.
- [ ] Backpropagate through Transformer embeddings, RMSNorm, attention, SwiGLU, and residual paths.

## Milestone 4 — useful assistant behavior
- [ ] Curated instruction examples with rights/provenance checks.
- [ ] Conversation templates, context management, stop conditions.
- [ ] Tool calling with explicit schemas and permission boundaries.
- [ ] Safety and reliability evaluations.

## Milestone 5 — KRONIX integration
- [ ] Android NDK inference backend and JNI adapter.
- [ ] Store model and feedback memory separately in app-private storage.
- [ ] Benchmark RAM, storage, latency, and thermal behavior on target phones.
- [ ] Replace the temporary KRONIX inference adapter only after parity tests.

**Reality check:** the bigram baseline is trainable but not conversational. The Transformer forward pass is not yet trainable. QUEEN must pass gradient checks and train on a documented corpus before it can be described as a useful language model.
