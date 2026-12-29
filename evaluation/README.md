# Intent classification

## Repeat the calculations

Use Git and Python 3.12 with pip and venv. Run these commands in a terminal on macOS or Linux. If you have already checked out `thesis-v1`, start at the third command in the repository root.

```sh
git clone -b thesis-v1 https://github.com/CoetBoet68/thesis-bert.git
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
