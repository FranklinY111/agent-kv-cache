import itertools
import unittest

import numpy as np

from latent_sets import (DOMAINS, HOME, INPUT, OUT, ROOT, Prefix, calibrate, catalog, choose_gate,
                         evaluate, inventory, lcp, predict, probabilities, read, sets, splits,
                         tokenizer, weighted_threshold)


class CalibrationTests(unittest.TestCase):
    def test_rank_uses_users_and_keeps_ties(self):
        user = np.repeat(np.arange(8), 100)
        result = calibrate(np.ones(len(user)), user, .1)
        self.assertEqual((result["users"], result["rank"]), (8, 9))
        self.assertTrue(result["rank_fallback"])
        self.assertTrue(sets(np.array([[1., 1e10]]), result["threshold"]).all())
        result = calibrate(np.ones(9), np.arange(9), .1)
        self.assertFalse(result["rank_fallback"])
        self.assertEqual(result["threshold"], 1.)
        np.testing.assert_array_equal(sets(np.array([[1., 1., 2.]]), 1.), [[True, True, False]])

    def test_group_target_and_separate_random_draw(self):
        scores = np.tile([0., 10.], 20)
        user = np.repeat(np.arange(20), 2)
        cutoff = calibrate(scores, user, .6)
        self.assertEqual(cutoff["group_threshold"], 10.)
        self.assertEqual(cutoff, calibrate(scores, user, .6))
        self.assertLessEqual(cutoff["threshold"], cutoff["group_threshold"])

    def test_weighted_marginal_user_threshold(self):
        # At alpha=.5, exactly two units of mass are required. Replicating
        # the first user's calls must leave their total mass unchanged.
        n = np.array([500, 3, 2])
        s = np.repeat([1., 2., 3.], n)
        u = np.repeat(np.arange(3), n)
        self.assertEqual(weighted_threshold(s, u, .5), 2.)
        self.assertIsNone(weighted_threshold(s, u, .1))
        self.assertEqual(weighted_threshold(s, u, .25), 3.)
        self.assertEqual(weighted_threshold(s[::-1], u[::-1], .5), 2.)

    def test_mixture_certificate_and_deterministic_gap(self):
        i, dual = choose_gate([7., 6., 2.], [0., -.1, .1], [0., .2, .8])
        self.assertEqual(i, 1)
        self.assertAlmostEqual(dual["price_ms"], 20.)
        self.assertAlmostEqual(dual["lower_bound_ms"], 4.)
        self.assertAlmostEqual(dual["deterministic_gap_ms"], 2.)

    def test_user_leakage_rejected(self):
        steps = dict(fold=np.arange(5), y=np.zeros(5, int), user=np.array([1, 1, 2, 3, 4]))
        fold = dict(train=np.arange(2, 5), cal=np.array([1]), test=np.array([0]))
        with self.assertRaises(ValueError):
            splits(steps, fold, 0)


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cat = catalog(*inventory(INPUT / "retail"))
        cls.price = dict(ms_per_new_token=.1, switch_ms=1., intercept_ms=5.)
        cls.prefix = Prefix(cls.cat, cls.price, 4096)

    def render(self, order):
        if not order:
            return []
        c = self.cat
        text = c.open + c.middle + "".join(c.tool[i] for i in order) + c.close
        return tokenizer().encode(text, add_special_tokens=False).ids

    def test_one_step_lcp_vs_all_permutations_and_actual_tokenizer(self):
        # Includes appending after an old delimiter and shrinking to a strict prefix.
        need = (2, 5, 6)
        choices = {o: self.render(o) for o in itertools.permutations(need)}
        for old in ((), (5,), (2, 7), (6, 5, 2, 1), (2, 6, 5), (7, 5)):
            prev = self.render(old)
            exact = {o: len(ids) - lcp(prev, ids) for o, ids in choices.items()}
            for o, n in exact.items():
                self.assertEqual(self.prefix.fresh(old, o), n)
            self.assertEqual(exact[self.prefix.order(old, need)], min(exact.values()))

    def test_sticky_only_superset_and_cold_reset(self):
        rows = [(2, 5), (5,), (5, 6), (6,)]
        order, trace = self.prefix.replay(rows, [0, 0, 0, 1], [False, True, True, True])
        self.assertEqual(order[1], (2, 5))
        self.assertEqual(trace["fresh"][1], 0)
        self.assertEqual(set(order[2]), {5, 6})
        self.assertEqual(order[3], (6,))
        self.assertEqual(trace["fresh"][3], len(self.render((6,))))
        self.assertEqual(trace["switched"].tolist(), [0, 0, 1, 0])

    def test_expand_and_flush_over_budget(self):
        small = Prefix(self.cat, self.price, self.prefix.size((5,)))
        order, trace = small.replay([(2, 5), (5,)], [0, 0], [True, True])
        self.assertEqual(order, [(2, 5), (5,)])
        self.assertEqual(trace["over_budget"].tolist(), [1, 0])
        np.testing.assert_array_equal(trace["fresh"], trace["tokens"])

    def test_future_logits_cannot_change_current_route(self):
        rnd = np.random.default_rng(3)
        z = rnd.normal(size=(12, len(self.cat.names)))
        def run():
            return predict(self.prefix, *probabilities(z, 1.), np.zeros(len(z)),
                           dict(threshold=2.8, group_threshold=10., rank_fallback=False), .95)
        a = run()
        z[6:] *= -10
        b = run()
        for k in a:
            np.testing.assert_array_equal(a[k][:6], b[k][:6], err_msg=k)

    def test_train_only_tuning_and_invisible_test_labels(self):
        rng = np.random.default_rng(62)
        n = len(self.cat.names)
        k = np.repeat(np.arange(5), 40)
        tr, cal, test = [np.flatnonzero(q) for q in (k > 1, k == 1, k == 0)]
        steps = dict(y=rng.integers(0, n, len(k)), user=np.arange(len(k)) // 4,
                     episode=np.arange(len(k)) // 4, names=self.cat.names, fold=k)
        fold = dict(train=tr, cal=cal, test=test, tool=rng.normal(size=(len(k), n)),
                    oof_tool=rng.normal(size=(len(k), n)))
        _, a, original = evaluate(fold, steps, self.prefix, 0)
        steps["y"][test] = (steps["y"][test] + 1) % n
        _, b, changed = evaluate(fold, steps, self.prefix, 0)
        for key in a.keys() - {"raw_nll", "nll", "raw_nll80", "nll80"}:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)
        steps["y"][cal] = (steps["y"][cal] + 1) % n
        _, _, re_cal = evaluate(fold, steps, self.prefix, 0)
        for level in ("80", "90"):
            self.assertEqual(original[level]["calibration"], changed[level]["calibration"])
            self.assertEqual(original[level]["gate"], re_cal[level]["gate"])


@unittest.skipUnless(all((OUT / f"{d}.npz").exists() for d in DOMAINS), "requires replay")
class ArtifactTests(unittest.TestCase):
    def test_all_masks_align_with_orders(self):
        for d in DOMAINS:
            report = read(OUT / f"{d}.json")
            with np.load(OUT / f"{d}.npz") as a, np.load(ROOT / "scoped" / d / "steps.npz") as s:
                good = s["y"] >= 0
                np.testing.assert_array_equal(a["valid"], good)
                self.assertEqual(int(a["draw"].sum()), len(np.unique(s["user"][good])))
                for suffix in ("", "80"):
                    required = a["required" + suffix]
                    mask, order = a["mask" + suffix], a["order" + suffix]
                    self.assertFalse((a["raw_mask" + suffix] & ~required).any())
                    self.assertFalse((required & ~mask).any())
                    self.assertFalse(mask[~good].any())
                    self.assertTrue(mask[good, a["pred"][good]].all())
                    self.assertTrue((order[~good] == -1).all())
                    rows, cols = np.nonzero(order >= 0)
                    self.assertTrue(mask[rows, order[rows, cols]].all())
                    np.testing.assert_array_equal(mask.sum(1), (order >= 0).sum(1))
                    sorted_ids = np.sort(order, axis=1)
                    repeats = np.diff(sorted_ids, axis=1) == 0
                    self.assertFalse((repeats & (sorted_ids[:, :-1] >= 0)).any())
                    if d == "airline" and not suffix:
                        self.assertTrue(mask[good].all())
                    for fold in report["folds"].values():
                        gate = fold[suffix or "90"]["gate"]
                        self.assertLessEqual(gate["constraint"][gate["index"]], 1e-12)
                        self.assertAlmostEqual(gate["dual"]["lower_bound_ms"], gate["dual"]["mixture_ms"])

    @unittest.skipUnless((HOME / "airline_cal2" / "airline.json").exists(), "requires exploratory fits")
    def test_double_calibration_split_and_held_out_users(self):
        path = HOME / "airline_cal2"
        with np.load(ROOT / "scoped" / "airline" / "steps.npz") as archive:
            data = dict(archive)
        with np.load(path / "airline.npz") as alt, np.load(OUT / "airline.npz") as main:
            np.testing.assert_array_equal(alt["valid"], main["valid"])
            np.testing.assert_array_equal(alt["draw"], main["draw"])
            self.assertFalse(alt["rank_fallback"].any())
            self.assertTrue(main["rank_fallback"][main["valid"]].all())
        for f in range(5):
            with np.load(path / f"fold{f}.npz") as fold:
                tr, cal, test = splits(data, fold, f, cal_folds=2)
                u = data["user"]
                self.assertGreaterEqual(len(set(u[cal])), 9)
                self.assertFalse(set(u[tr]).intersection(u[cal]))
                self.assertFalse(set(u[test]).intersection(u[cal]))
                np.testing.assert_array_equal(fold["oof_tool"][np.r_[test, cal]], 0.)
                self.assertTrue((fold["oof_tool"][tr].std(1) > 0).all())


if __name__ == "__main__":
    unittest.main()
