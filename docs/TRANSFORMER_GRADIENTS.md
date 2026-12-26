# Transformer gradient work

## Current milestone: output-logit objective

`neural::causal_cross_entropy` computes mean next-token softmax cross-entropy
from the existing Transformer's per-position logits. It uses a max-shifted
log-sum-exp calculation and returns the analytical derivative of the mean
objective with respect to every logit:

`(softmax(logits) - one_hot(target)) / sequence_length`

The dedicated `queen_cross_entropy_gradient_test` compares every analytical
logit derivative against a central finite-difference estimate. This validates
the objective's output gradient only.

## Explicitly not implemented yet

- Backpropagation through the tied output projection and final RMSNorm.
- Gradients for attention, causal softmax, SwiGLU, residual paths, embeddings,
  or any Transformer parameter.
- Optimizer integration or updates to Transformer weights.

The Transformer therefore remains randomly initialized and untrained. The
cross-entropy utility is a small, independently testable prerequisite for full
backpropagation, not evidence that Transformer training is available.

## Next engineering steps

1. Derive and finite-difference-check the tied output-projection and final
   RMSNorm gradients.
2. Add backward passes for the feed-forward and attention blocks, validating
   each primitive before composing the full layer.
3. Add end-to-end parameter-gradient checks on a tiny deterministic model.
4. Only after gradient checks pass, introduce an optimizer and a controlled
   training step.
