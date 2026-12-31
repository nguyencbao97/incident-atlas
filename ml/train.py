"""Fit, calibrate and export Incident Atlas. No network calls or user data."""
import argparse
import json
import math
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier

from data import LABELS, generate

ROOT = Path(__file__).resolve().parents[1]
SIGNALS = ["Failed sign-ins", "Delayed mail", "Noncompliant devices", "Failed file syncs", "Packet loss"]
NORMAL = [2, 1, 4, 2, 0.5]
ALPHA = .1
MIN_MARGIN = .15
MIN_SCORE = .50
MIN_COVERAGE = .18
SEED = 41


def encode(rows):
    return np.array([LABELS.index(row["label"]) if row["label"] in LABELS else -1 for row in rows])


def words(rows):
    return [row["text"] for row in rows]


def logs(rows):
    values = np.asarray([row["metrics"] for row in rows], dtype=float)
    if values.shape != (len(rows), 5) or not np.all((values >= 0) & (values <= 100)):
        raise ValueError("Expected five finite percentages between 0 and 100.")
    return np.log1p(values)


def thresholds(scores, truth, alpha=ALPHA):
    """Class-conditional split conformal with 1 - true class score."""
    quantiles = []
    for k in range(scores.shape[1]):
        errors = np.sort(1 - scores[truth == k, k])
        rank = math.ceil((len(errors) + 1) * (1 - alpha))
        if not len(errors):
            raise ValueError("Every class needs calibration examples.")
        quantiles.append(float(errors[rank - 1]) if rank <= len(errors) else 1.)
    return quantiles


def decisions(scores, text, vectorizer, q):
    sets = 1 - scores <= np.array(q)
    best = scores.argmax(axis=1)
    order = np.sort(scores, axis=1)
    accepted = ((sets.sum(axis=1) == 1) & sets[np.arange(len(best)), best]
                & (order[:, -1] >= MIN_SCORE) & (order[:, -1] - order[:, -2] >= MIN_MARGIN))
    tokenizer = vectorizer.build_tokenizer()
    for i, sentence in enumerate(text):
        terms = set(tokenizer(sentence.lower())) - vectorizer.get_stop_words()
        known = sum(token in vectorizer.vocabulary_ for token in terms)
        if known < 2 or known / max(1, len(terms)) < MIN_COVERAGE:
            accepted[i] = False
    return sets, accepted


def quality(truth, predicted):
    return {"accuracy": float(np.mean(truth == predicted)),
            "macroF1": float(f1_score(truth, predicted, average="macro", zero_division=0))}


def evaluate(rows, scores, vec, q):
    y = encode(rows)
    inscope = y >= 0
    indices = np.where(inscope)[0]
    top = scores.argmax(axis=1)
    sets, accepted = decisions(scores, words(rows), vec, q)
    suggested = accepted & inscope
    return {
        **quality(y[inscope], top[inscope]),
        "count": int(inscope.sum()),
        "correct": int((top[inscope] == y[inscope]).sum()),
        "setCoverage": float(sets[indices, y[inscope]].mean()),
        "setSize": float(sets[inscope].sum(axis=1).mean()),
        "suggested": int(suggested.sum()),
        "suggestedCorrect": int(((top == y) & suggested).sum()),
        "outOfScope": int((~inscope).sum()),
        "outOfScopeReviewed": int(((~inscope) & ~accepted).sum()),
        "confusion": confusion_matrix(y[inscope], top[inscope], labels=range(5)).tolist()
    }


def fit():
    rows = generate(seed=SEED)
    train, cal, test = [[r for r in rows if r["split"] == key] for key in ("train", "calibration", "test")]
    assert len({r['text'].lower() for r in rows}) == len(rows), "Duplicate tickets"
    vec = TfidfVectorizer(token_pattern=r"[a-z0-9]{2,}", lowercase=True, stop_words="english",
                          min_df=2, ngram_range=(1, 2), max_features=1200, sublinear_tf=True)
    vec.fit(words(train))
    mean = logs(train).mean(axis=0)
    scale = np.maximum(logs(train).std(axis=0), .1)
    text_weight, metric_weight = 3., .55

    def features(items):
        language = vec.transform(words(items)).toarray() * text_weight
        metrics = np.clip((logs(items) - mean) / scale, -4, 4) * metric_weight
        return np.column_stack([language, metrics])

    x_train, x_cal, x_test = map(features, (train, cal, test))
    y_train, y_cal, y_test = map(encode, (train, cal, test))
    net = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=.15, max_iter=240, batch_size=64,
                        learning_rate_init=.003, random_state=SEED, n_iter_no_change=14, tol=.0005)
    net.fit(x_train, y_train)
    assert list(net.classes_) == list(range(len(LABELS)))
    q = thresholds(net.predict_proba(x_cal), y_cal)
    scores = net.predict_proba(x_test)
    report = {
        "seed": SEED, "train": len(train), "calibration": len(cal), "alpha": ALPHA,
        "labels": list(LABELS), "test": evaluate(test, scores, vec, q),
        "baselines": {}, "features": x_train.shape[1],
        "parameters": sum(t.size for t in net.coefs_ + net.intercepts_)
    }
    for name, columns in (("text", slice(None, -5)), ("metrics", slice(-5, None)), ("linear", slice(None))):
        reg = LogisticRegression(C=2., max_iter=500).fit(x_train[:, columns], y_train)
        report["baselines"][name] = quality(y_test, reg.predict(x_test[:, columns]))

    model = {
        "terms": vec.get_feature_names_out().tolist(), "idf": vec.idf_.tolist(),
        "stop": sorted(vec.get_stop_words()), "signals": SIGNALS, "normal": NORMAL,
        "mean": mean.tolist(), "scale": scale.tolist(), "textWeight": text_weight,
        "metricWeight": metric_weight, "labels": list(LABELS),
        "layers": [{"w": w.T.round(9).tolist(), "b": b.tolist()}
                   for w, b in zip(net.coefs_, net.intercepts_)],
        "q": q, "minScore": MIN_SCORE, "minMargin": MIN_MARGIN, "minCoverage": MIN_COVERAGE
    }
    return model, report, vec, net, features, test


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "docs")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    model, report, vec, net, features, test = fit()
    # Neither the independent challenge nor the case library is used to fit weights or thresholds.
    challenge = json.loads((ROOT / "tests/challenge.json").read_text(encoding="utf8"))
    report["challenge"] = evaluate(challenge, net.predict_proba(features(challenge)), vec, model["q"])
    cases = json.loads((ROOT / "ml/cases.json").read_text(encoding="utf8"))
    sample = test[:12] + challenge
    scores = net.predict_proba(features(sample))
    sets, accepted = decisions(scores, words(sample), vec, model["q"])
    reference = [{"text": item["text"], "metrics": item["metrics"], "scores": row.tolist(),
                  "set": np.where(mask)[0].tolist(), "suggested": bool(decision)}
                 for item, row, mask, decision in zip(sample, scores, sets, accepted)]
    dump(args.out / "parity.json", reference)
    dump(args.out / "evaluation.json", report)
    artifact = json.dumps({"model": model, "cases": cases, "report": report}, separators=(",", ":"), allow_nan=False)
    (args.out / "model.js").write_text("/* Generated by ml/train.py. */\nglobalThis.ATLAS = " + artifact + ";\n",
                                       encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
