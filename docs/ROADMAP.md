# QUEEN roadmap

## Milestone 0 — project foundation
- [x] Create independent repository and project rules.
- [x] Add dependency-light C++20 build skeleton and CI.

## Milestone 1 — deterministic foundations
- [x] Reversible UTF-8 byte tokenizer and tests.
- [x] Deterministic model configuration and seeded initialization.
- [x] Original decoder-only Transformer forward pass.
- [x] Forward shape, finite-logit, deterministic-seed, context-bound, token-bound, and causal-mask tests.
- [ ] Tensor kernels with numerical gradient checks.
- [ ] Versioned model checkpoint format.

## Milestone 2 — learning from feedback
- [x] Explicit correction memory with local save/load.
- [x] Exact normalized lookup to prevent unsafe fuzzy correction reuse.
- [ ] Review/approve correction examples before they enter training.
- [ ] Add Android app-private persistence and inspect/delete controls.

## Milestone 3 — train the neural model
- [ ] Implement cross-entropy next-token loss with stable log-sum-exp.
- [ ] Implement analytical gradients and finite-difference gradient checks.
- [ ] Backpropagate through embeddings, RMSNorm, attention, SwiGLU, and residual paths.
- [ ] Add AdamW (or a simpler verified optimizer first), gradient clipping, and deterministic mini-batches.
- [ ] Add checkpoint save/resume including optimizer state and training step.
- [ ] Add corpus loader, provenance manifest, deduplication, and held-out split.
- [ ] Train a small baseline from random initialization and publish loss/perplexity curves.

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

**Reality check:** feedback memory is not neural training. A randomly initialized Transformer is still not a capable language model. QUEEN must pass gradient checks and train on a documented corpus before it can be described as trained.
