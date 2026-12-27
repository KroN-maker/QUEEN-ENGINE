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

## Completed: linear backward primitive

`neural::linear_backward` computes gradients for the input matrix, weight
matrix, and bias vector of `y = x * W^T + b`. The weight and bias gradients
accumulate contributions across all sequence rows.
`queen_linear_gradient_test` checks every input, weight, and bias component
against central finite differences.

## Completed: SwiGLU backward primitive

`neural::swiglu_backward` differentiates
`SwiGLU(gate, up) = SiLU(gate) * up` and returns gradients for both branches.
`queen_swiglu_gradient_test` checks every component in both branches against
central finite differences.

## Completed: residual addition backward primitive

`neural::residual_add_backward` differentiates the residual merge
`y = skip + branch`. Since both partial derivatives are the identity, it
routes the upstream gradient unchanged to both the skip path and the residual
branch. The primitive validates non-empty, rectangular, shape-compatible
matrices. `queen_residual_gradient_test` checks both gradient paths against
central finite differences.

## Completed: composed feed-forward residual block

`neural::feed_forward_block_forward` and
`neural::feed_forward_block_backward` compose the pre-norm feed-forward path:

`output = input + down(SiLU(gate(RMSNorm(input))) * up(RMSNorm(input)))`.

The forward result owns an explicit cache for the normalized inputs, both
linear pre-activations, the SwiGLU output, and the residual branch output.
Backward propagation composes the residual, down Linear, SwiGLU, gate/up
Linear, and RMSNorm derivatives. It returns gradients for the block input,
RMSNorm scale, and all three Linear weight and bias sets.
`queen_feed_forward_block_gradient_test` compares every input and parameter
gradient against central finite differences on a deterministic small block.

## Completed: causal multi-head attention residual block

`neural::attention_block_forward` and
`neural::attention_block_backward` compose the pre-norm causal attention
residual path used by the Transformer. The block includes RMSNorm, separate
Q/K/V linear projections, scaled dot-product attention for each head, the
output projection, and the residual connection. All projection biases are
included in the backward result.

The backward pass differentiates the context/value product, the row-wise
softmax, and the scaled Q/K score product. It then composes the Q/K/V and
output-projection Linear gradients with RMSNorm and residual gradients.
Future key positions are excluded in both forward and backward loops.

`queen_attention_block_gradient_test` compares every input, norm-scale,
projection-weight, and projection-bias derivative against central finite
differences. It also checks that future-token probabilities are exactly zero,
that changing a future token cannot alter earlier outputs, and that a future
position receives no gradient when its own output is excluded from the loss.

This is a standalone, fully differentiable attention residual block. It is not
yet wired into `Model::forward`'s execution tape and does not update the
model's Transformer parameters.

## Completed: composed Transformer layer backward

`neural::transformer_layer_block_forward` composes the causal attention
residual block followed by the SwiGLU feed-forward residual block, preserving
both forward caches in an owning layer cache.

`neural::transformer_layer_block_backward` reverses that order: it first
backpropagates through the feed-forward block, then passes the resulting
gradient with respect to the attention output into the attention backward
pass. It returns the input gradient and all attention and feed-forward
parameter gradients.

`queen_transformer_layer_block_gradient_test` compares every input, norm
scale, projection weight, and projection bias gradient from the composed layer
against central finite differences on a deterministic small Transformer layer.
This verifies that the chain rule is correctly carried across the attention
and FFN residual boundary, not just within each block independently.

## Integration status

The attention block, feed-forward block, and their composed Transformer
layer now have independently tested backward paths. They are not yet wired
into `Model::forward`'s execution tape and do not update Transformer parameters.

## Still not implemented

- Backpropagation for positional embeddings and complete Transformer parameters.
- An end-to-end backward pass that connects the model output objective to every
  Transformer parameter.
- Optimizer integration or updates to Transformer weights.

The Transformer remains randomly initialized and untrained. The existing
trainable bigram baseline is a separate model and does not train this
Transformer.

## Next engineering steps

1. Wire the composed layer into the actual model execution path and retain
   per-layer caches for backward propagation.
2. Add backward propagation for positional embeddings and the tied output
   projection so gradients reach every model parameter.
3. Build an end-to-end gradient check for a tiny deterministic Transformer.
4. Only after the complete gradient check passes, introduce an optimizer and
   a controlled Transformer training step.
