# thesis-bert

[Reproduce the thesis results](evaluation/README.md)

## Intent input size

`POST /infer` accepts a complete request up to the loaded BERT checkpoint’s positional limit. The current model allows 512 tokens including the initial and final special tokens. An overlong request returns HTTP 422 with detail `intent input exceeds model token limit`. Ask the user to shorten the request before trying again. Classifying only the first part could lose a qualification or a change of destination.

## Reviewed training examples

The authenticated `POST /training-examples` route records an unreviewed example. Each input consists of the trimmed prompt. The six supported labels cover Jira, GitHub and Calendar with a separate context and action intent for each provider. The timestamp columns use UTC. Naive times are read as UTC and offset times are converted before storage.

A new example returns 201. Resubmission with the same target returns the original ID and status 200. A conflicting target returns 409 and invalid input returns 422. A transaction-scoped PostgreSQL advisory lock covers concurrent calls through this route. Direct table imports bypass that lock. The private review tool checks duplicates and conflicts again when exporting existing rows. No production table migration is needed.

Use the thesis workspace's `evaluation/round4/feedback/review.py` with service name `bert` to collect a private batch, review decisions and export the approved snapshot. Keep the collection, decision record, approved file and its SHA-256 outside this repository. The digest verifies file identity. It does not authenticate the reviewer. Protect write access to the snapshot and the trusted digest independently.

Set `REVIEWED_DATASET` to the approved file and `REVIEWED_SHA256` to the digest recorded at review. From the training directory run `python scripts/train_intents.py` in its isolated environment. The trainer validates the snapshot and records the digest in its model manifest. There is no fallback to unreviewed PostgreSQL rows. Training stays local by default. Add `--upload` to the training command only when the reviewed model files should go to object storage. Model upload omits local reports, logs and intermediate checkpoints. Keep private feedback and all training outputs outside the API image build context.
