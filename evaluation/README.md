# Intent classification

## Test the models with fresh predictions

With Git and Python 3.12 installed, start in an empty directory on macOS or Linux. Run each line in the same terminal.

```sh
git clone -b thesis-v2 https://github.com/CoetBoet68/thesis-bert.git
cd thesis-bert
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r evaluation/requirements-inference.txt
python -B evaluation/inference.py --out fresh
```

The [inference dependencies](requirements-inference.txt) include the packages used to repeat the calculations. The runner downloads the [model files](https://github.com/CoetBoet68/thesis-bert/releases/tag/thesis-v2) and verifies the [SHA-256 digests](checkpoints.json) before loading them. Use `--download-only` instead of `--out fresh` to prepare the cache. Add `--offline` to a later run to require cached weights. The default cache is `~/.cache/it-assistant/thesis-v2/`. Use a new output directory each time.

The trained [BERT-medium](https://huggingface.co/prajjwal1/bert-medium) classifier and two [Arctic Embed XS](https://huggingface.co/Snowflake/snowflake-arctic-embed-xs) models include the six-class heads. See the [MIT](LICENSE-MIT.txt) and [Apache 2.0](LICENSE-Apache-2.0.txt) licences. Allow about 350 MB for the three checkpoints, in addition to Python and the installed libraries.

The command refits the linear SVM, runs the keyword baseline, loads all three networks on CPU and classifies 1,200 requests. Compare `fresh/intent.jsonl`, `fresh/classification.json` and `fresh/differences.json`. The latter lists changed request identifiers for each method. The reference BERT result is 1,135 correct and macro F1 of 0.9460. The output file can be used as input to the mapper.

Differences from the reference run are reported after generation. The stored predictions are never substituted for new model outputs. Hardware and library differences can change predictions. Report the new counts and retain the output directory.

## Repeat the calculations on the saved outputs

Use Git and Python 3.12 with pip and venv. Run these commands in a terminal on macOS or Linux. If you have already checked out `thesis-v2`, start at the third command in the repository root.

```sh
git clone -b thesis-v2 https://github.com/CoetBoet68/thesis-bert.git
cd thesis-bert
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r evaluation/requirements-test.txt
python -B evaluation/reproduce.py
```

[The dependency list](requirements-test.txt) applies to these checks only. After installation the check runs locally on the saved observations. No other repository, provider account, model download or running service is required. The script verifies [the checksums](SHA256SUMS) before scoring. A successful run ends with `All checks passed.` This means the calculations agree with the recorded results. Individual methods may still miss a performance target.

## Check the results

[The 1,200 requests](holdout/holdout.jsonl) cover six intents. The script regenerates the cases, matches their identifiers to [the predictions](holdout/predictions/intent.jsonl) and recalculates macro F1 and confidence intervals for each classifier. The deployed model classified 1,135 requests correctly. Its macro F1 was 0.9460 (95% interval 0.9221–0.9674).

Table 24 uses a different set of 384 requests. It gives 352 correct and a macro F1 of 0.916. See [training comparisons](round4/intent/evidence/) and the [feedback experiment](round3/methods/feedback.py) for the effect of adding examples. The latter refits the linear classifier. The BERT scores use saved predictions.
