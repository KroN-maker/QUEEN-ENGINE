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

## Completed: RMSNorm backward primitive

`neural::rms_norm_backward` computes gradients with respect to the input
matrix and the shared per-channel scale vector for row-wise RMSNorm. It
accumulates scale gradients across rows and validates dimensions and epsilon.
`queen_rms_norm_gradient_test` checks every input and scale derivative against
central finite differences of a scalar objective built from the RMSNorm output.

This is a standalone mathematical primitive. It is not yet wired into
`Model::forward`'s execution tape and does not update Transformer parameters.

## Still not implemented

- Wiring RMSNorm forward caches and backward calls into the Transformer.
- Gradients for attention, causal attention softmax, SwiGLU, residual paths,
  layer projections, positional embeddings, and complete model parameters.
- Optimizer integration or updates to Transformer weights.

The Transformer remains randomly initialized and untrained. The existing
trainable bigram baseline is a separate model and does not train this
Transformer.

## Next engineering steps

1. Add and finite-difference-check linear and SwiGLU backward primitives.
2. Add backward passes for residual paths and compose them with RMSNorm.
3. Derive and check causal attention gradients, including masking and softmax.
4. Compose the full backward pass and compare selected model-parameter
   gradients end-to-end on a tiny deterministic model.
5. Only after these checks pass, introduce an optimizer and a controlled
   Transformer training step.
