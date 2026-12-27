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
- [ ] Mini-batch accumulation and AdamW (including optimizer-state checkpointing).
- [ ] Transformer corpus trainer, provenance manifest integration, and held-out evaluation.
- [ ] Train and publish validation loss/perplexity curves on a documented corpus.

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

**Reality check:** QUEEN now has a trainable Transformer and can persist its weights, but the model is still an untrained research baseline until it is trained on a suitable corpus and passes held-out language-quality evaluations. The byte-level bigram baseline is separate and is not conversational.
