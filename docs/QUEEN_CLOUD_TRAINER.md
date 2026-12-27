# QUEEN Cloud Trainer

QUEEN Cloud Trainer runs the existing C++ Transformer trainer on a GitHub-hosted Linux runner. It is designed to be started from the GitHub website on a phone; no local computer or Android build environment is required.

This workflow does **not** download a pretrained model. It trains QUEEN's own randomly initialized Transformer (or resumes an earlier QUEEN checkpoint) using the corpus selected by the user.

## 1. Add your corpus to the repository

Upload a plain UTF-8 text file to the repository. For example:

    data/training_corpus.txt

The file must be committed to the branch from which the workflow is started. In the GitHub mobile website, open the repository, use **Add file** / **Upload files**, select the corpus file, and commit it.

The corpus must contain at least 20 bytes, valid UTF-8, and no NUL bytes. The workflow streams through the file for validation and the C++ trainer reads it in context-sized windows. The final 10% of the file is held out for validation; it is not used for weight updates.

Only upload material you have the right to use for model training. Check its provenance and license yourself. Do not upload secrets, private conversations, personal data, or other sensitive material. Repository visibility controls who can access the corpus.

## 2. Start training from a phone

1. Open the repository on GitHub.
2. Open the **Actions** tab.
3. Select **QUEEN Cloud Trainer**.
4. Tap **Run workflow** and select the branch containing your corpus (normally **main**).
5. Enter the corpus path, for example **data/training_corpus.txt**.
6. Choose the number of additional epochs, learning rate, AdamW settings, and mini-batch size (1–128 windows per update). Start with mini-batch size 4. Keep beta1, beta2, epsilon, and weight_decay unchanged when continuing from an existing checkpoint.
7. Leave **Resume** enabled to continue from the latest successful QUEEN Cloud Trainer checkpoint, or disable it to start from random weights. Keep beta1, beta2, epsilon, and weight_decay unchanged when resuming; the learning rate may be adjusted.
8. Start the workflow and open its run to follow the build and training logs.

The initial suggested values are 1 epoch, a learning rate of 0.001, and mini-batch size 4. AdamW defaults are beta1=0.9, beta2=0.999, epsilon=1e-8, and weight_decay=0.01. These are starting settings, not a promise of good model quality. Compare both training and validation loss before changing them.

## 3. Checkpoint and resume behavior

On completion, the workflow uploads an artifact named **queen-checkpoint** containing:

- **queen_transformer.ckpt** — the model checkpoint;
- **training.log** — the trainer output and loss metrics.

With **Resume** enabled, the next run searches for the latest successful QUEEN Cloud Trainer run on the **same branch**, downloads its checkpoint, and continues training from those weights. If no earlier successful run exists, training starts from fresh random weights. If a previous successful run exists but its checkpoint cannot be downloaded, the workflow stops rather than silently discarding that checkpoint.

Artifacts are retained for 30 days by this workflow. Download and keep a copy of important checkpoints if you need long-term storage. A run whose artifact has expired cannot be used for automatic resume.

Important current limitation: the C++ trainer restores model weights and its training-step count, but starts reading the chosen corpus from its beginning on each run. It does not yet restore an exact corpus byte offset or epoch cursor. Resuming therefore means continuing from the saved weights while replaying the selected corpus from the start for the requested additional epochs.

## 4. What the metrics mean

At the end of each epoch the log reports token-weighted **train_loss** and **validation_loss**. A lower training loss by itself does not prove that QUEEN understands language or can hold a conversation. Validation loss should be tracked across runs, and the model still needs independent held-out evaluations and carefully curated instruction data.

This workflow uses a GitHub-hosted CPU runner, not your Redmi phone. The job has a six-hour timeout. Large corpora and long training runs can consume substantial GitHub Actions time and storage.

## 5. Current training limitations

The current trainer uses clipped AdamW with bias-corrected first/second moments and decoupled weight decay. Optimizer moments, optimizer step count, and beta1/beta2/epsilon/weight_decay are saved in checkpoint v2; v1 checkpoints remain loadable. The learning rate may be changed between runs, but the other AdamW settings must match the saved state. The trainer accumulates token-weighted gradients from the selected number of context windows and performs one AdamW update per batch. It still uses sequential windows and does not yet support data shuffling or exact interrupted-run cursor restoration. The cloud workflow makes existing training accessible from a phone; it does not remove these model/trainer limitations.
