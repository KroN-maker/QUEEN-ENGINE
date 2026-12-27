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

The attention block has its own exhaustive gradient test and is now reused by
the composed Transformer layer in `Model::forward` and `Model::train_step`.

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

## Completed: full-model training path

`Model::forward` now uses the same tested composed Transformer layer
implementation as the standalone gradient tests. The model retains a cache
for every layer during a training pass.

`Model::train_step(token_ids, targets, learning_rate)` now performs one
complete next-token training step:
1. Run the full decoder Transformer and tied output projection.
2. Compute mean softmax cross-entropy and logit gradients.
3. Backpropagate through the tied output projection and final RMSNorm.
4. Backpropagate through every Transformer layer in reverse order.
5. Accumulate gradients into token embeddings (including the tied output
   projection contribution) and positional embeddings.
6. Apply global gradient-norm clipping at 1.0 and update every parameter with
   SGD.

`Model::evaluate_loss` measures the same objective without changing weights.
`ModelTrainingResult` reports pre-update loss, the unclipped global gradient
norm, and the completed update count. Invalid learning rates, invalid token
IDs, mismatched targets, and non-finite gradients are rejected.

`queen_model_training_test` trains a deterministic tiny Transformer on a
repeated next-token sequence, verifies nonzero finite gradients and parameter
changes, and confirms that the full-model loss decreases after 100 updates.

This is the end-to-end training path for the Transformer itself. It remains a
research baseline: plain SGD, tiny test data, and no claim of useful
conversational quality. Training on a large, curated corpus and measuring
held-out perplexity remain necessary.

## Integration status

The composed Transformer layer is now used by `Model::forward`, and
`Model::train_step` backpropagates through all layers and updates model
parameters, including tied token embeddings and positional embeddings.

## Completed: Transformer checkpoint save/load

Model::save(path) writes the model configuration, training-step counter, and
every trainable float parameter: token and positional embeddings, final
RMSNorm scale, and all attention and SwiGLU feed-forward weights and biases in
every layer. The tied output projection is represented by the same token
embedding matrix; it is saved once, not duplicated.

The binary format is versioned, little-endian, and stores IEEE-754 float32
values. A 64-bit FNV-1a checksum detects accidental file corruption. Saving
writes a temporary file in the destination directory and then renames it into
place. Loading validates the magic and format version, dimensions, expected
parameter count, exact file length, checksum, finite values, and absence of
extra payload bytes before returning a model. Files above the 1 GiB safety
limit are rejected. The checksum is for corruption detection, not security or
authentication.

queen_model_checkpoint_test verifies that a trained model's configuration,
step count, loss, and logits survive a save/load round trip exactly. It then
checks that the reloaded model produces the same next training update as the
original and that corrupted and truncated files are rejected. The current SGD
optimizer has no hidden optimizer state; when QUEEN adopts AdamW, its moment
state will also need to be checkpointed for exact training resumption.

## Still not implemented

- More advanced optimizers (for example AdamW), learning-rate schedules, and
  gradient accumulation for larger batches.
- A production corpus pipeline, held-out perplexity evaluation, and quality tests.

The Transformer is now trainable, but a newly initialized instance remains
random until trained. The existing trainable bigram baseline is a separate
model and does not train this Transformer.

## Next engineering steps

1. Add AdamW, learning-rate scheduling, and mini-batch/gradient accumulation.
2. Build the Transformer corpus trainer around the versioned checkpoint API.
3. Prepare licensed, deduplicated training and validation corpora and measure
   held-out loss/perplexity.


## Completed: first Transformer corpus trainer

queen_transformer_train is a streaming command-line trainer for UTF-8 byte corpora. It reserves the last 10% of file bytes as a contiguous validation holdout and streams both partitions in windows of at most the model's configured context length plus one target byte. It does not load the complete corpus into memory.

Each training window performs one complete Model::train_step; validation windows call Model::evaluate_loss without updating parameters. Per-epoch metrics are token-weighted mean next-byte cross-entropy. The trainer writes an initial checkpoint, saves after each configured number of training steps, and saves again at every epoch boundary. An existing checkpoint is loaded automatically, preserving all model weights and its training-step counter.

The integration tests run one training invocation and then a second invocation against the same checkpoint to verify that the resume path remains usable. This is a first practical corpus pipeline, not yet a high-throughput distributed trainer: it uses sequential windows and the current clipped-SGD optimizer. A restarted run begins the selected corpus again from its beginning; exact corpus cursor/epoch resume metadata is a future improvement. The final 10% holdout is useful for basic loss monitoring, but it is not a substitute for a curated, independently sourced evaluation set.
