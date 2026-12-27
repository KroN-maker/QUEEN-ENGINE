# QUEEN Cloud Trainer

QUEEN Cloud Trainer runs the existing C++ Transformer trainer on a GitHub-hosted Linux runner. It is designed to be started from the GitHub website on a phone; no local computer or Android build environment is required.

This workflow does **not** download a pretrained model. It trains QUEEN's own randomly initialized Transformer (or resumes an earlier QUEEN checkpoint) using the corpus selected by the user.

## 1. Add your corpus to the repository

Upload a plain UTF-8 text file to the repository. For example:

    data/training_corpus.txt

The file must be committed to the branch from which the workflow is started. In the GitHub mobile website, open the repository, use **Add file** / **Upload files**, select the corpus file, and commit it.

The corpus must contain at least 20 bytes, valid UTF-8, and no NUL bytes. The workflow streams through the file for validation and the C++ trainer reads it in context-sized windows. When using a single corpus, the final 10% is held out. The preferred Tatoeba mode downloads separately prepared `train.txt` and `validation.txt` files; the validation file is never used for weight updates.

Only upload material you have the right to use for model training. Check its provenance and license yourself. Do not upload secrets, private conversations, personal data, or other sensitive material. Repository visibility controls who can access the corpus.

## 2. Start training from a phone

1. Open the repository on GitHub.
2. Open the **Actions** tab.
3. Select **QUEEN Cloud Trainer**.
4. Tap **Run workflow** and select the branch containing your corpus (normally **main**).
5. Leave **Use Tatoeba CC0** enabled (the default). The training workflow downloads the official CC0 export, extracts English and Russian, prepares independent train/validation partitions, and starts training in the same run. Alternatively, disable it and enter a single corpus path such as **data/training_corpus.txt**.
6. Choose the number of additional epochs, learning rate, AdamW settings, mini-batch size (1–128 windows per update), and max_updates_per_run. Set max_updates_per_run to 0 for an unrestricted run, or a positive number to end cleanly after that many batch updates and create a resumable checkpoint. Keep beta1, beta2, epsilon, and weight_decay unchanged when continuing from an existing checkpoint.
7. Leave **Resume** enabled to continue from the newest available QUEEN Cloud Trainer checkpoint artifact on the same branch, or disable it to start from random weights. Keep beta1, beta2, epsilon, and weight_decay unchanged when resuming; the learning rate may be adjusted.
8. Start the workflow and open its run to follow the build and training logs.

The initial suggested values are 1 epoch, a learning rate of 0.001, and mini-batch size 4. AdamW defaults are beta1=0.9, beta2=0.999, epsilon=1e-8, and weight_decay=0.01. These are starting settings, not a promise of good model quality. Compare both training and validation loss before changing them.

## 3. Checkpoint and resume behavior

After each completed mini-batch the C++ trainer atomically saves weights, AdamW moments, and exact trainer progress to one checkpoint file. The workflow uploads an artifact named **queen-checkpoint** containing the most recently saved checkpoint and:

- **queen_transformer.ckpt** — the model checkpoint;
- **training.log** — the trainer output and loss metrics.

With **Resume** enabled, the next run searches recent QUEEN Cloud Trainer runs on the **same branch** for the newest available checkpoint artifact, downloads it, and continues from its exact epoch and corpus byte cursor. If no earlier QUEEN Cloud Trainer run exists, training starts from fresh random weights. If earlier runs exist but none of their checkpoint artifacts can be downloaded, the workflow stops rather than silently discarding prior training.

Artifacts are retained for 30 days by this workflow. Download and keep a copy of important checkpoints if you need long-term storage. A run whose artifact has expired cannot be used for automatic resume.

The v3 checkpoint stores a combined corpus fingerprint, training partition byte count, total byte count, context length, mini-batch size, next epoch, and next unread training byte offset. In separate-file mode the fingerprint covers both train and validation files, so changing either file rejects resume. The validation file is read only for loss evaluation and never advances the training cursor. The cursor is advanced only after a complete batch update and is saved atomically with the model. A bounded run can therefore stop after any complete batch and continue at the next window on the following run. Legacy v1/v2 checkpoints have no cursor and are upgraded by starting at the beginning of the selected corpus.

## 4. What the metrics mean

At the end of each completed epoch the log reports **train_loss_this_run**, **validation_loss**, and **validation_perplexity**. Training loss is explicitly scoped to the windows processed in the current run (important after an exact-resume pause); it must not be mistaken for a full-epoch aggregate when training resumed mid-epoch. Validation loss is token-weighted cross-entropy, and byte-level perplexity is calculated as **exp(validation_loss)** because the tokenizer currently represents UTF-8 as individual bytes. This is a byte-token metric, not word perplexity. Compare validation loss/perplexity across runs using the same validation corpus and tokenizer. A lower number alone does not prove that QUEEN understands language or can hold a conversation; independent held-out evaluations and carefully curated instruction data are still required.

The training workflow prepares the Tatoeba corpus on the same GitHub-hosted runner before training; you do not need to launch the separate preparation workflow first. This workflow uses a GitHub-hosted CPU runner, not your Redmi phone. The job has a six-hour timeout. Large corpora and long training runs can consume substantial GitHub Actions time and storage.

## 5. Current training limitations

The current trainer supports separate train/validation files with exact-resume protection for both files, while preserving the legacy single-file 90/10 split. It uses clipped AdamW with bias-corrected first/second moments and decoupled weight decay. Optimizer moments, optimizer step count, beta1/beta2/epsilon/weight_decay, and exact trainer progress are stored in checkpoint v3; v1 and v2 checkpoints remain loadable. The learning rate may be changed between runs, but the other AdamW settings must match the saved state. The trainer accumulates token-weighted gradients from the selected number of context windows and performs one AdamW update per batch. It still uses sequential windows and does not yet support data shuffling or large-scale held-out quality evaluation. The cloud workflow makes existing training accessible from a phone; it does not remove these model/trainer limitations.


## Russian mathematics curriculum (grades 1-10)

When **Use Tatoeba CC0** is enabled, the workflow also generates a deterministic
project-authored Russian mathematics curriculum before the knowledge pipeline runs.
It includes worked examples and concise concept explanations covering counting,
arithmetic, fractions, decimals, percentages, negative numbers, powers, linear
equations, proportions, quadratic equations, functions, geometry, probability and
introductory trigonometry. Examples are generated from exact integer relationships
and are deduplicated and split at document level with the other sources. The generated
curriculum is dedicated under CC0-1.0.

This adds mathematics training material; it does not guarantee that the small
Transformer will reliably solve arbitrary grade-10 problems. That must be measured
with a separate held-out mathematics evaluation set after training.
