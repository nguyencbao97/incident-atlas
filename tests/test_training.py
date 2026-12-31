"""Offline checks for the synthetic corpus, training pipeline and review logic."""
from collections import Counter
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import data
import train

import numpy as np
from sklearn.base import clone


def fixture(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = data.generate(seed=train.SEED)

    def test_reproducible_but_seed_dependent(self):
        self.assertEqual(self.rows, data.generate(seed=train.SEED))
        self.assertNotEqual(self.rows[:10], data.generate(seed=train.SEED + 1)[:10])

    def test_balanced_partitions(self):
        counts = Counter((r["split"], r["label"]) for r in self.rows)
        per_class = {"train": 180, "calibration": 60, "test": 60}
        self.assertEqual(counts, {(s, k): n for s, n in per_class.items() for k in data.LABELS})
        self.assertEqual(len({r["id"] for r in self.rows}), 1500)

    def test_disjoint_symptoms_and_external_examples(self):
        templates = [t.casefold() for splits in data._SYMPTOMS.values()
                     for group in splits.values() for t in group]
        self.assertEqual(len(templates), len(set(templates)))
        all_rows = self.rows + fixture("ml/cases.json") + fixture("tests/challenge.json")
        texts = {r["text"].strip().casefold() for r in all_rows}
        self.assertEqual(len(texts), len(all_rows))
        self.assertNotIn("", texts)
        for row in self.rows:
            self.assertNotIn(row["id"], row["text"])
            self.assertNotIn(row["label"].lower(), row["text"].lower())

    def test_signal_order_bounds_and_finiteness(self):
        self.assertEqual(tuple(s.lower() for s in train.SIGNALS), data.METRICS)
        values = train.logs(self.rows)
        self.assertEqual(values.shape, (1500, 5))
        self.assertTrue(np.isfinite(values).all())
        np.testing.assert_allclose(train.logs([{"metrics": [0, 100, 1, 2, 3]}]),
                                   np.log1p([[0, 100, 1, 2, 3]]))
        for bad in ([], [0] * 4, [0] * 6, *([0, 1, 2, 3, x] for x in
                                          (-1, 101, np.inf, -np.inf, np.nan))):
            with self.subTest(metrics=bad), self.assertRaises(ValueError):
                train.logs([{"metrics": bad}])


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vec = train.TfidfVectorizer(stop_words="english").fit(["mail delivery delayed"])

    def test_class_specific_finite_sample_rank(self):
        # At alpha=.4 and n=4, ceil((n+1)*.6) is 3. Take each class's
        # third-smallest true-class error without interpolating.
        scores = np.array([[.9, .1], [.4, .6], [.8, .2], [.1, .9],
                           [.5, .5], [.2, .8], [.6, .4], [.7, .3]])
        truth = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        np.testing.assert_allclose(train.thresholds(scores, truth, alpha=.4), [.4, .4])
        # Different class sizes must have independent ranks.
        truth[0] = 1
        np.testing.assert_allclose(train.thresholds(scores, truth, alpha=.4), [.5, .7])

    def test_small_sample_saturates_and_missing_class_raises(self):
        scores = np.array([[.95, .05], [.1, .9]])
        self.assertEqual(train.thresholds(scores, np.array([0, 1]), alpha=.1), [1, 1])
        with self.assertRaises(ValueError):
            train.thresholds(scores, np.array([0, 0]))

    def test_guardrails_independent_of_set_membership(self):
        # Each row has the same singleton set. Only the first is sufficiently
        # confident and separated from the runner-up.
        scores = np.array([[.75, .15, .1], [.45, .32, .23], [.52, .47, .01]])
        sets, accept = train.decisions(scores, ["mail delivery"] * 3, self.vec, [.6, .1, .1])
        np.testing.assert_array_equal(sets, [[True, False, False]] * 3)
        np.testing.assert_array_equal(accept, [True, False, False])

    def test_only_a_singleton_matching_the_winner_can_pass(self):
        scores = np.array([[.75, .25]])
        for q, members in [([.25, .5], [True, False]), ([.1, .5], [False, False]),
                           ([.25, .75], [True, True]), ([.1, .75], [False, True])]:
            with self.subTest(q=q):
                sets, accept = train.decisions(scores, ["mail delivery"], self.vec, q)
                self.assertEqual(sets[0].tolist(), members)
                self.assertEqual(bool(accept[0]), members == [True, False])

    def test_unfamiliar_or_repeated_terms_trigger_review(self):
        text = ["Mail DELIVERY", "", "the and of", "mail mail mail",
                "mail delivery " + " ".join(f"unknown{i}" for i in range(20))]
        scores = np.tile([.99, .01], (len(text), 1))
        _, accept = train.decisions(scores, text, self.vec, [.2, .2])
        self.assertEqual(accept.tolist(), [True, False, False, False, False])

    def test_unknown_labels_excluded_from_in_scope_counts(self):
        labels = ["Identity", "Messaging", "Other", "Other"]
        rows = [{"text": text, "label": label} for label, text in
                zip(labels, ["mail delivery", "mail delivery", "unknown", "mail delivery"])]
        scores = np.tile([.92, .02, .02, .02, .02], (4, 1))
        result = train.evaluate(rows, scores, self.vec, [.3] * 5)
        self.assertEqual((result["count"], result["correct"]), (2, 1))
        self.assertEqual((result["suggested"], result["suggestedCorrect"]), (2, 1))
        self.assertEqual((result["outOfScope"], result["outOfScopeReviewed"]), (2, 1))
        self.assertEqual(np.sum(result["confusion"]), 2)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model, report, vec, net, features, test = train.fit()
        cls.model, cls.report, cls.vec, cls.net, cls.test_rows = model, report, vec, net, test
        cls.features = staticmethod(features)
        cls.rows = data.generate(seed=train.SEED)

    def test_only_training_data_fit_vocabulary_and_scaling(self):
        training = [r for r in self.rows if r["split"] == "train"]
        expected = clone(self.vec).fit(train.words(training))
        self.assertEqual(expected.get_feature_names_out().tolist(), self.model["terms"])
        np.testing.assert_allclose(expected.idf_, self.model["idf"])
        metrics = train.logs(training)
        np.testing.assert_allclose(self.model["mean"], metrics.mean(axis=0))
        np.testing.assert_allclose(self.model["scale"], np.maximum(metrics.std(axis=0), .1))
        self.assertEqual(self.test_rows, [r for r in self.rows if r["split"] == "test"])

    def test_calibration_partition_controls_thresholds(self):
        cal = [r for r in self.rows if r["split"] == "calibration"]
        scores = self.net.predict_proba(self.features(cal))
        expected = train.thresholds(scores, train.encode(cal))
        np.testing.assert_allclose(self.model["q"], expected)
        self.assertTrue(all(0 <= value <= 1 for value in expected))

    def test_feature_shape_and_exported_weights_reproduce_predictions(self):
        features = self.features(self.test_rows)
        self.assertEqual(features.shape, (300, len(self.model["terms"]) + 5))
        self.assertEqual(features.shape[1], self.report["features"])
        self.assertTrue(np.isfinite(features).all())
        activations = features
        count = 0
        for idx, layer in enumerate(self.model["layers"]):
            weights, bias = np.array(layer["w"]), np.array(layer["b"])
            self.assertEqual(weights.shape, (len(bias), activations.shape[1]))
            count += weights.size + bias.size
            activations = activations @ weights.T + bias
            if idx < len(self.model["layers"]) - 1:
                activations = np.maximum(activations, 0)
        self.assertEqual(count, self.report["parameters"])
        exp = np.exp(activations - activations.max(axis=1, keepdims=True))
        scores = exp / exp.sum(axis=1, keepdims=True)
        self.assertEqual(scores.shape, (300, len(data.LABELS)))
        np.testing.assert_allclose(scores, self.net.predict_proba(features), atol=1e-7)
        np.testing.assert_allclose(scores.sum(axis=1), 1.0)
        json.dumps(self.model, allow_nan=False)

    def test_evaluation_counts_and_behavior(self):
        self.assertEqual((self.report["train"], self.report["calibration"]), (900, 300))
        self.assertEqual(set(self.report["baselines"]), {"text", "metrics", "linear"})
        test = self.report["test"]
        self.assertEqual((test["count"], test["outOfScope"]), (300, 0))
        self.assertGreater(test["correct"], test["count"] / len(data.LABELS))
        self.assertTrue(0 < test["suggested"] < test["count"])
        self.assertLessEqual(test["suggestedCorrect"], test["suggested"])
        matrix = np.asarray(test["confusion"])
        self.assertEqual(matrix.shape, (5, 5))
        np.testing.assert_array_equal(matrix.sum(axis=1), [60] * 5)
        self.assertEqual(int(matrix.trace()), test["correct"])
        for scores in [test, *self.report["baselines"].values()]:
            for key in ["accuracy", "macroF1"]:
                self.assertTrue(0 <= scores[key] <= 1)

    def test_independent_challenge_includes_unrelated_requests(self):
        rows = fixture("tests/challenge.json")
        scores = self.net.predict_proba(self.features(rows))
        result = train.evaluate(rows, scores, self.vec, self.model["q"])
        self.assertEqual((result["count"], result["outOfScope"]), (25, 5))
        self.assertEqual(np.sum(result["confusion"]), result["count"])
        self.assertTrue(0 <= result["outOfScopeReviewed"] <= result["outOfScope"])


if __name__ == "__main__":
    unittest.main()
