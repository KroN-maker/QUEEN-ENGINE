# First trainable QUEEN model

## Bigram baseline

`neural::BigramLanguageModel` is the first model in this repository whose parameters are actually updated by a training algorithm. It starts with zero logits (no pretrained weights) and learns the conditional distribution:

`P(next byte | previous byte)`

Training uses numerically stable softmax cross-entropy and the exact gradient `probability - one_hot(target)`, followed by online stochastic gradient descent. The model exposes evaluation loss, training-step count, greedy next-token prediction, and a versioned checkpoint save/load path.

## Important limitations

- It sees only the immediately previous byte; it has no sentence, word, or long-range context.
- It is a training and checkpointing proof, not a conversational assistant.
- It is separate from the decoder-only Transformer. Transformer backpropagation is still required before that model's weights can be trained.
- The baseline must not be used to claim natural-language understanding.

## Reproducible smoke experiment

The test trains on an alternating synthetic byte sequence. It verifies that cross-entropy falls, next-byte predictions match the repeated pattern, and a saved checkpoint restores the learned parameters. This validates the training loop mechanically; it does not measure language quality.

## Next steps

1. Add mini-batch accumulation and AdamW.
2. Add a UTF-8 byte-corpus loader with provenance and train/validation splits.
3. Train and report held-out loss/perplexity on a documented corpus.
4. Implement analytical backpropagation for the Transformer and compare gradients against finite differences.
5. Turn reviewed user corrections into supervised prompt/completion examples; do not silently treat every unverified claim as ground truth.
