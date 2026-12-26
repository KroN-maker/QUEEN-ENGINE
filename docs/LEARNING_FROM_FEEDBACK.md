# Learning from mistakes

QUEEN now has a first, deliberately limited feedback-learning component.

## What it does

1. The host application receives an explicit correction from the user: the original question, the previous answer, and the corrected answer.
2. `FeedbackMemory::learn` stores that example.
3. `FeedbackMemory::recall` can retrieve it when the same question is asked again (case and repeated whitespace are normalized).
4. The memory can be saved to and loaded from a local UTF-8 file.

The store replaces an older correction for the same normalized question. It uses exact normalized matching rather than fuzzy matching, to avoid confidently applying an unrelated correction.

## What it does not do yet

- It does not modify Transformer weights.
- It does not train the neural network or guarantee that QUEEN understands a paraphrase.
- It does not automatically decide that a user correction is true.
- It does not upload feedback anywhere.

This is an inspectable example/retrieval memory, not neural fine-tuning. The next training milestone is a real differentiable training path: cross-entropy loss, gradient computation/backpropagation, optimizer, mini-batches, checkpoint save/resume, and held-out evaluation. Corrections can later be exported as reviewed supervised examples for that trainer.

## Integration contract

The app should only call `learn` after the user explicitly marks an answer as incorrect and supplies or confirms the corrected answer. Provide controls to inspect and delete stored examples before wiring this into KRONIX. Store the file in app-private storage on Android.
