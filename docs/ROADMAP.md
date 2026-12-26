# QUEEN roadmap

## Milestone 0 — project foundation
- [x] Create independent repository.
- [x] Establish project rules and module boundaries.
- [x] Add a dependency-light C++20 build skeleton.
- [ ] Add continuous integration on Linux and Android NDK.

## Milestone 1 — deterministic foundations
- [ ] Byte tokenizer with UTF-8 byte preservation and tests.
- [ ] Tensor and numerical kernels with shape and bounds checks.
- [ ] Model configuration and checkpoint format.
- [ ] Deterministic seeded initialization.

## Milestone 2 — original neural model
- [ ] Implement a decoder-only Transformer in QUEEN source.
- [ ] Implement causal attention, normalization, MLP, residual paths.
- [ ] Add forward-pass tests and numerical gradient checks.
- [ ] Implement loss and backpropagation.

## Milestone 3 — training
- [ ] Dataset ingestion and documented data provenance.
- [ ] Mini-batch training, optimizer, checkpoint/resume.
- [ ] Evaluation suite for next-token prediction and held-out data.
- [ ] Train a small baseline model from random initialization.

## Milestone 4 — useful assistant behavior
- [ ] Curated instruction-tuning dataset with rights/provenance checks.
- [ ] Conversation templates, context management, stop conditions.
- [ ] Tool calling with explicit schemas and permission boundaries.
- [ ] Safety and reliability evaluations.

## Milestone 5 — KRONIX integration
- [ ] Android NDK inference backend.
- [ ] Memory and model files stored separately.
- [ ] Benchmark RAM, storage, latency, and thermal behavior on target phones.
- [ ] Replace the temporary KRONIX inference adapter only after parity tests.

**Reality check:** a small model trained from scratch will initially be much less capable than commercial assistants. Quality comes from architecture work, data, compute, training time, and evaluation—not from the engine's name or version number.
