# QUEEN generation and decoding

QUEEN currently uses one token per UTF-8 byte. During generation, the model produces a logit for each of the 256 byte values. The Android adapter uses the same sampling implementation as the C++ engine.

## Android defaults

- **Temperature: 0.8** scales logits before sampling. Lower values are more conservative; higher values increase variation.
- **Top-k: 24** samples only from the 24 highest-scoring finite logits.
- **No-repeat n-gram: 5 bytes** temporarily blocks a continuation when it would repeat a five-byte sequence already present in the prompt/generated history.
- **Fallback:** if the constraint blocks every finite candidate, it is relaxed for that one step so generation can continue.
- **Randomness:** Android uses a process-local random generator. The saved-model exam uses fixed seeds for reproducibility.

The context remains limited by the checkpoint's configured context length. The sampler does not create an end-of-turn token, improve factual knowledge, or teach reasoning. It is an inference safeguard that can reduce repetitive loops; genuine quality improvements still require better data, training, and held-out evaluation.

## Build and test

The `queen_sampling_test` CTest target checks n-gram blocking, top-k behavior, deterministic seeded sampling, all-candidates-blocked fallback, and invalid settings. The Android CMake target compiles the same sampler into KRONIX's JNI library.
