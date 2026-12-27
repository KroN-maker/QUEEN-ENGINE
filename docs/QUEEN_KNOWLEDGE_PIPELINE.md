# QUEEN Knowledge Pipeline 5.0

The Knowledge Pipeline converts explicitly licensed UTF-8 text sources into a reproducible pair of document-level datasets. It is a data-preparation stage, not model training: running it does not change QUEEN's weights.

## 1. Prepare source files and their manifest

Keep source files and the JSON manifest in the repository. For example:

\`\`\`text
data/
  queen_sources.json
  raw/
    science.txt
    history.txt
\`\`\`

Example \`data/queen_sources.json\`:

\`\`\`json
{
  "version": 1,
  "split_seed": "queen-knowledge-v1",
  "validation_fraction": 0.1,
  "sources": [
    {
      "path": "raw/science.txt",
      "license": "CC-BY-4.0",
      "attribution": "Author or organization name",
      "source_url": "https://example.org/source"
    },
    {
      "path": "raw/history.txt",
      "license": "CC0-1.0",
      "attribution": "",
      "source_url": "https://example.org/another-source"
    }
  ]
}
\`\`\`

Paths are relative to the manifest's directory. The tool rejects absolute paths, \`..\` path traversal, and symlinks that resolve outside that directory. Sources are processed in sorted path order for reproducibility.

Only these explicitly declared license identifiers are accepted by default: \`CC0-1.0\`, \`CC-BY-4.0\`, \`CC-BY-SA-4.0\`, and \`Public-Domain\`. \`CC-BY-4.0\` and \`CC-BY-SA-4.0\` entries must include both attribution and an HTTPS source URL. Unknown or missing licenses are rejected rather than guessed. The manifest is a declaration by the dataset maintainer; the tool does not independently verify that a license claim is true or that a license permits every intended use. Review source terms and attribution requirements yourself. Do not include private conversations, personal data, secrets, or material you do not have permission to use.

## 2. Run from GitHub on a phone

1. Commit the source text files and \`data/queen_sources.json\` to your branch.
2. Open the repository's **Actions** tab.
3. Select **QUEEN Knowledge Pipeline** and tap **Run workflow**.
4. Keep \`manifest_path\` as \`data/queen_sources.json\`, unless your manifest is elsewhere.
5. Start the workflow. On success, download the \`queen-prepared-corpus\` artifact.

The artifact contains:

- \`train.txt\` — training documents;
- \`validation.txt\` — held-out validation documents;
- \`documents.jsonl\` — per-document SHA-256, source path, byte size, and split assignment;
- \`report.json\` — source provenance, counts, output hashes, and split configuration;
- \`knowledge-pipeline.log\` — workflow output.

Artifacts are retained for 30 days. Keep an external copy of important prepared datasets and reports.

## 3. What is cleaned and checked

The tool streams source files line by line and holds at most one bounded document in memory at a time. It validates UTF-8 strictly; rejects NUL and unsupported control characters; normalizes Unicode to NFC and line endings to LF; preserves paragraph boundaries; and removes exact duplicate documents after normalization. A document is limited to 8 MiB by default, configurable from 1 to 128 MiB.

It does not perform fuzzy/semantic deduplication, factual verification, quality ranking, or automatic license verification. Similar but non-identical documents may remain. Review the report and source index before training.

The train/validation split is based on whole documents, ranked deterministically from the configured seed and each document's SHA-256. Identical documents cannot leak across partitions because exact duplicates are removed before splitting. At least two unique documents are required. The exact train and validation sizes are recorded in \`report.json\`.

## 4. Important trainer integration status

The current Cloud Trainer still accepts one corpus file and creates its own contiguous byte-level 90/10 validation holdout. It does **not yet** accept \`train.txt\` and \`validation.txt\` as two independent inputs. Do not concatenate the two prepared files or pretend the pipeline's document-level validation set is being used by the current trainer. The next integration step must teach the C++ trainer and its resumable checkpoint to consume the external validation file explicitly, while preserving exact-resume safety.

This pipeline therefore creates and audits the data partitions; it does not yet start a real training run or update model weights. QUEEN remains untrained on a curated knowledge corpus until that trainer integration is completed and an actual run is performed.
