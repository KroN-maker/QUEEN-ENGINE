# First trainable QUEEN model

## Bigram baseline

`neural::BigramLanguageModel` is the first model in this repository whose parameters are actually updated by a training algorithm. It starts with zero logits (no pretrained weights) and learns the conditional distribution:

`P(next byte | previous byte)`

Training uses numerically stable softmax cross-entropy and the exact gradient `probability - one_hot(target)`, followed by online stochastic gradient descent. The model exposes evaluation loss, training-step count, greedy next-token prediction, and a versioned checkpoint save/load path.

## Train from a text corpus

Build the project, then run:

```sh
cmake -S . -B build
cmake --build build --parallel
./build/queen_train path/to/your_corpus.txt queen.ckpt 20 0.1
```

Arguments are: UTF-8 text file, output checkpoint path, optional epochs (default 20), and optional learning rate (default 0.1). The tool reserves the final 10% of the byte stream for a simple validation-loss report. It prints train/validation loss before and after training and saves the trained checkpoint. The included `data/demo_corpus.txt` is an original smoke-test corpus, not a quality training dataset.

## Preparing an auditable corpus\n\n`tools/prepare_corpus.py input.txt cleaned.txt manifest.json` validates strict UTF-8, rejects NUL bytes, removes blank lines, and removes exact duplicate lines after whitespace collapsing and Unicode case-folding. It preserves the first retained line's original spelling and writes a JSON manifest with SHA-256 hashes, byte/line counts, and a `license_reviewed: false` marker. This is conservative line-level cleanup only: it does not detect paraphrases, assess content quality, or verify copyright/licensing. CMake registers a demo preparation test when Python 3 is available.\n\n## Learning from corrections

The engine can turn explicitly saved corrections into byte sequences and train the same baseline:

`Engine::train_from_feedback(epochs, learning_rate)`

This updates the bigram model's weights. It does not update the decoder-only Transformer's weights yet. Corrections should be reviewed before being stored; the current exact-match feedback memory is not a truth-verification system.

## Important limitations

- It sees only the immediately previous byte; it has no sentence, word, or long-range context.
- It is a training and checkpointing proof, not a conversational assistant.
- It is separate from the decoder-only Transformer. Transformer backpropagation is still required before that model's weights can be trained.
- The demo corpus is tiny and only validates the pipeline; it is not sufficient for useful language generation.

## Next steps

1. Add mini-batch accumulation and AdamW.
2. Add a robust corpus manifest, provenance, deduplication, and train/validation splits.
3. Train and report held-out loss/perplexity on a documented corpus with appropriate usage rights.
4. Implement analytical backpropagation for the Transformer and compare gradients against finite differences.
5. Turn reviewed user corrections into supervised prompt/completion examples; do not silently treat every unverified claim as ground truth.
