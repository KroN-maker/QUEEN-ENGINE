# Transformer gradient work

## Completed: output-logit objective

`neural::causal_cross_entropy` computes mean next-token softmax cross-entropy
from the Transformer's per-position logits. It uses a max-shifted log-sum-exp
calculation and returns the analytical derivative of the mean objective with
respect to every logit. `queen_cross_entropy_gradient_test` compares every
logit derivative against a central finite-difference estimate.

## Completed: tied output projection

The model reuses its token embedding matrix for the output projection:
`logits[position][token] = dot(hidden[position], token_embedding[token])`.
`neural::tied_output_projection_backward` computes derivatives for both
hidden states and the shared embedding matrix. The embedding derivative sums
contributions across every sequence position, as required for tied weights.

`queen_tied_projection_gradient_test` independently perturbs every hidden
component and every embedding component, then compares central finite
differences of the composed cross-entropy objective with the analytical
backward results.

These are isolated mathematical components. They are not yet wired into
`Model::forward` and do not update model parameters.

## Still not implemented

- Backpropagation through final RMSNorm.
- Gradients for attention, causal attention softmax, SwiGLU, residual paths,
  layer projections, positional embeddings, and complete model parameters.
- Optimizer integration or updates to Transformer weights.

The Transformer remains randomly initialized and untrained. The existing
trainable bigram baseline is a separate model and does not train this
Transformer.

## Next engineering steps

1. Implement and finite-difference-check final RMSNorm backward.
2. Add backward passes for SwiGLU and residual/linear components.
3. Derive and check causal attention gradients, including masking and softmax.
4. Compose the full backward pass and compare selected model-parameter
   gradients end-to-end on a tiny deterministic model.
5. Only after these checks pass, introduce an optimizer and a controlled
   Transformer training step.
