# Incident Atlas

[Open the interactive demo](https://nguyencbao97.github.io/incident-atlas/) · [See the evaluation data](docs/evaluation.json) · [Check the test runs](https://github.com/nguyencbao97/incident-atlas/actions/workflows/verify.yml)

“Outlook keeps asking me to sign in.” Would you start with the mail team or the identity team?

I built Incident Atlas to see how much five service metrics could add to a short Microsoft 365 ticket. It ranks five support teams and flags uncertain cases for a person to review. The trained model runs in your browser. All tickets, service readings and case notes are fictional.

**Try this first.** Pick **Stale files**. The model suggests Collaboration when 24% of file syncs fail. Click **Use typical values** and it asks for human review, even though the ticket still says exactly the same thing. Reset the sample and open **Review criteria** to see why. The **Model results** tab shows every misclassification by team.

![Accuracy on 300 synthetic test tickets. The combined neural network ranked the intended team first on 292 tickets and combined logistic regression got 290 right.](docs/benchmark.svg)

## What the experiment showed

The text-only model got 286 of 300 right. Adding service metrics to logistic regression got four more right. Switching to a neural network added two. That last difference is small enough that I would keep the linear model in the comparison before deciding what to deploy.

| Test result | Count | What it measures |
| --- | ---: | --- |
| Intended team ranked first | 292 / 300 | Includes tickets later held for review |
| Team suggested | 235 / 300 | Passed every review check |
| Correct among those suggestions | 233 / 235 | Two incorrect suggestions still got through |
| Held for review | 65 / 300 | A person would choose the next step |

**Where it fell short.** The candidate sets included the intended team on 77.7% of the test tickets, below the 90% calibration target. The examples reuse language within each split and reserve different symptom templates for testing. That makes the usual exchangeability assumption questionable. A high ranking score alone is a poor reason to assign a ticket.

On a [separately written challenge](tests/challenge.json), 24 of 25 supported cases had the right team first. The tool suggested teams for 19, all correct, and deferred all five unrelated requests. Five unrelated examples are far too few to establish how it handles unfamiliar issues.

## How it works

1. **Generate and split.** [The generator](ml/data.py) assigns 150 symptom templates to training, calibration or testing before producing ten variations of each. There are 900 training tickets, 300 for calibration and 300 for testing. The five labels are Identity, Messaging, Endpoint, Collaboration and Network.
2. **Train.** [The Python pipeline](ml/train.py) learns a TF-IDF vocabulary of words and word pairs from training text. It log-transforms and standardizes five percentages covering failed sign-ins, delayed mail, noncompliant devices, failed file syncs and packet loss. A 1,010-input network with 32 and 16 hidden units learns 32,965 parameters. Three logistic regression models provide comparisons.
3. **Decide when to defer.** For each team, take the 55th smallest value of `1 − score for the correct team` among its 60 calibration tickets. At inference, include each team that clears its own [split conformal](https://arxiv.org/abs/2107.07511) cutoff. Suggest the leader only if it is the sole candidate, its score is at least 50%, its lead is at least 15 percentage points and the vocabulary recognizes at least two distinct content words covering 18% or more of those words.
4. **Inspect a prediction.** [The browser engine](docs/engine.js) removes one word or restores one service metric at a time, then recomputes the original top two teams’ raw score gap. These changes show sensitivity. They overlap and cannot establish cause.
5. **Find comparable incidents.** A separate index ranks [25 fictional cases](ml/cases.json) with 75% text cosine similarity and 25% similarity of service metrics. The three closest cases provide context. Changing the case library does not change the classifier.

## Run it locally

The demo needs only a static file server. There is no account setup, API key or inference server.

```sh
git clone https://github.com/nguyencbao97/incident-atlas.git
cd incident-atlas
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [localhost on port 8000](http://127.0.0.1:8000/). Once the page loads, you can use the lab offline. Keep inputs fictional. No ticket is created or assigned, and the app has no connection to a Microsoft tenant.

## Retrain and verify

Use Python 3.12 and Node.js 24 from the repository root. The commands below use a POSIX shell.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p 'test_*.py'
node --test tests/engine.test.cjs
python ml/train.py --out .retrained
ATLAS_ARTIFACTS=.retrained node --test tests/engine.test.cjs
```

The export includes model weights, vocabulary, normalization values, thresholds, evaluation results and 42 reference predictions. The JavaScript tests compare scores to Python within 0.000001 and require identical candidate sets and decisions. Running `python ml/train.py` without an output option replaces the three generated files under `docs/`. Update the chart, evaluation text and expected results if you change the experiment.

The [verification workflow](.github/workflows/verify.yml) also runs an offline interaction test in Chrome at six viewport widths. With Chrome installed locally, run `python -m pip install playwright==1.62.0` and `python tests/browser_smoke.py`.

## Limits

The generator uses balanced teams, related English phrasing and a shared model of service behavior. Its labels represent a reasonable first team in that simulation. The scores do not measure diagnostic certainty or production performance. For a real pilot, I would use an approved, de-identified time split, group tickets from the same outage, recalibrate on recent examples and track both wrong assignments and review workload per team.
