"""Offline tests for calibration weights and packed-byte allocation."""

import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

# isort: split
import accuracy_quant as aq


def _spec(key, kl=1.0, *, depth=0.0, role="mlp_up", kind="full_attn"):
    return {
        "key": key,
        "numel": 4096,
        "role_family": role,
        "rel_depth": depth,
        "layer_kind": kind,
        "stats": {
            "probe_kl_2b": kl,
            "probe_kl_3b": 0.0,
            "probe_fork_flip_2b": 0.0,
            "probe_margin_erosion_2b": 0.0,
            "probe_close_drift_2b": 0.0,
            "fisher_energy": 0.0,
        },
    }


def _probe(error):
    return {"kl": error, "fork_flip": 0.0, "margin_erosion": 0.0, "close_drift": 0.0}


class ImportTests(unittest.TestCase):
    def test_import_with_empty_cache(self):
        # A fresh interpreter also isolates this check from other tests' imports.
        with tempfile.TemporaryDirectory() as home:
            cache = Path(home) / ".cache" / "huggingface"
            env = dict(
                os.environ,
                HOME=home,
                HF_HOME=str(cache),
                HF_HUB_CACHE=str(cache / "hub"),
                HF_HUB_OFFLINE="1",
            )
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys, accuracy_quant; assert 'opgraph.model' not in sys.modules",
                ],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                check=True,
            )
            self.assertFalse(cache.exists())


class CalibrationTests(unittest.TestCase):
    def assert_normalized(self, weights):
        self.assertTrue(torch.isfinite(weights).all())
        self.assertTrue((weights > 0).all())
        self.assertAlmostEqual(weights.mean().item(), 1.0, places=6)

    def test_focused_forks_gain_weight_with_accumulated_context(self):
        # Each distribution appears with both a short and a long unmasked prefix.
        scores = torch.tensor([[0.0, 0.0, -20.0, -20.0], [0.0] * 4])
        logits = scores[:, None, None, :].expand(2, 2, 8, 4)
        mask = torch.arange(8) >= torch.tensor([[6], [0]])
        features = aq.token_features_from_logits(
            logits, attention_mask=mask, is_response=False
        )
        self.assertLess(features["entropy"][0, 1, -1], features["entropy"][1, 1, -1])
        self.assertFalse(features["margin_12"].any())
        weights = aq.focused_contest_token_weights(features)
        self.assert_normalized(weights)
        focused, diffuse = weights
        self.assertGreater(focused[1, -1], diffuse[1, -1])
        self.assertGreater(focused[1, -1], focused[0, -1])
        self.assertGreater(focused[0, -1], focused[0, -2])
        torch.testing.assert_close(diffuse[0], diffuse[1], rtol=0, atol=0)

    def test_features_across_chunks_and_padding(self):
        logits = torch.randn(2, 259, 23, generator=torch.Generator().manual_seed(39))
        index = torch.arange(259)
        mask = (index >= torch.tensor([[0], [3]])) & (index < 255)
        features = aq.token_features_from_logits(
            logits,
            attention_mask=mask,
            is_think=index < 128,
            is_special_boundary=index == 128,
        )
        logp = logits.log_softmax(-1)
        best, second = logits.topk(2).values.unbind(-1)
        torch.testing.assert_close(features["entropy"], -(logp.exp() * logp).sum(-1))
        torch.testing.assert_close(features["top1_prob"], logp.amax(-1).exp())
        torch.testing.assert_close(features["margin_12"], best - second)
        torch.testing.assert_close(features["is_response"], mask.float())
        self.assertEqual(features["pos_frac"][1, 3], 0)
        self.assertEqual(features["pos_frac"][1, 254], 1)
        self.assertAlmostEqual(features["seq_len_norm"][1, 128].item(), 252 / 259)
        self.assertEqual(features["is_special_boundary"].sum(), 2)
        weights = aq.AccuracyFirstPolicy().weight_calibration_tokens(features)
        self.assertTrue(
            torch.equal(weights, aq.focused_contest_token_weights(features))
        )
        for output in (*features.values(), weights):
            self.assertEqual(output.shape, logits.shape[:-1])
            self.assertEqual(output.dtype, logits.dtype)
            self.assertEqual(output.device, logits.device)
        self.assert_normalized(weights)

    def test_empty_and_singleton_dimensions(self):
        for shape in ((0, 8), (2, 0, 8), (0, 4, 8), (2, 3, 0), (2, 3, 1), (4,)):
            with self.subTest(shape=shape):
                logits = torch.zeros(shape, dtype=torch.float16)
                features = aq.token_features_from_logits(logits)
                weights = aq.focused_contest_token_weights(features)
                # Half-precision scores use float32 features on the same device.
                for output in (*features.values(), weights):
                    self.assertEqual(output.shape, shape[:-1])
                    self.assertEqual(output.dtype, torch.float32)
                    self.assertEqual(output.device, logits.device)
                if weights.numel():
                    self.assert_normalized(weights)

    def test_nonfinite_logits_and_features(self):
        logits = torch.tensor(
            [
                [math.nan, 1.0, -math.inf],
                [math.inf, math.inf, 2.0],
                [-math.inf] * 3,
                [math.nan] * 3,
            ]
        )
        features = aq.token_features_from_logits(logits, attention_mask=False)
        self.assertTrue(all(t.isfinite().all() for t in features.values()))
        torch.testing.assert_close(
            features["top1_prob"], torch.tensor([1.0, 0.5, 1 / 3, 1 / 3])
        )
        self.assertEqual(features["margin_12"].tolist(), [40.0, 0.0, 0.0, 0.0])
        self.assertFalse(features["pos_frac"].any())
        self.assert_normalized(aq.focused_contest_token_weights(features))
        invalid = torch.tensor([math.nan, math.inf, -math.inf, 0.5])
        features.update(
            margin_12=invalid, entropy=invalid, seq_len_norm=invalid, top1_prob=invalid
        )
        self.assert_normalized(aq.focused_contest_token_weights(features))


class SensitivityTests(unittest.TestCase):
    def test_depth_and_role_multipliers(self):
        sensitivity = aq.AccuracyFirstPolicy().sensitivity
        base = aq.accuracy_first_sensitivity(_spec("m"))
        self.assertAlmostEqual(base, 0.4 + 4096e-10)
        for depth, factor in ((0.25, 1.35), (0.5, 1.35), (0.75, 1.0), (1.0, 1.0)):
            self.assertAlmostEqual(
                sensitivity(_spec("m", depth=depth)),
                base * factor * (1 + 0.18 * depth**4),
            )
        for role in ("attn_k", "attn_v", "attn_o"):
            self.assertAlmostEqual(sensitivity(_spec("m", role=role)), 1.5 * base)
            self.assertEqual(
                sensitivity(_spec("m", role=role, kind="linear_attn")), base
            )
        self.assertAlmostEqual(sensitivity(_spec("m", role="ssm_out")), 1.1 * base)

    def test_close_drift_is_capped_and_nonfinite_drift_is_ignored(self):
        spec = _spec("m")
        spec["stats"].update(
            probe_kl_3b=0.2,
            probe_fork_flip_2b=0.1,
            probe_margin_erosion_2b=0.3,
            fisher_energy=4.0,
        )
        base = aq.accuracy_first_sensitivity(spec)
        self.assertAlmostEqual(base, 2.1 + 4096e-10)
        for drift, factor in ((-100.0, 1.15), (math.inf, 1.0), (math.nan, 1.0)):
            spec["stats"]["probe_close_drift_2b"] = drift
            self.assertAlmostEqual(aq.accuracy_first_sensitivity(spec), base * factor)

    def test_roughness_and_reversals_reduce_confidence(self):
        def curve(last):
            probes = {
                "rtr1": _probe(2),
                "rtr2": _probe(1),
                "rtr3": _probe(0.5),
                "rtr4": _probe(last),
            }
            return aq.empirical_residual_curve(
                {"probe_curves": probes}, aq.DEFAULT_FORMAT_RATES, math.log(0.5)
            )

        # The last two slopes deviate equally from the smooth curve in log space.
        smooth, rough, reversal = curve(0.25), curve(0.0625), curve(1.0)
        self.assertAlmostEqual(smooth[2], 1.0)
        self.assertGreater(smooth[2], rough[2])
        self.assertGreater(rough[2], reversal[2])
        self.assertGreater(reversal[2], 0.0)
        for xs, residuals, confidence in (smooth, rough, reversal):
            self.assertEqual(xs, [1, 2, 3, 4])
            self.assertEqual(residuals[1], 0.0)
            for value in residuals:
                self.assertLessEqual(abs(value), 1.1)
            for rate in aq.DEFAULT_FORMAT_RATES.values():
                correction = aq.curve_correction(rate, xs, residuals, confidence)
                self.assertLessEqual(abs(correction), 1.1 * confidence)
        peak = 1.1 * reversal[2]
        self.assertAlmostEqual(aq.curve_correction(3.5, *reversal), peak / 2)
        self.assertAlmostEqual(aq.curve_correction(5.0, *reversal), peak / 1.4)

    def test_sparse_or_unanchored_probes_give_no_correction(self):
        for formats in ((), ("rtr2",), ("rtr3", "rtr4")):
            probes = {fmt: _probe(1.0) for fmt in formats}
            probes.update(fp16={}, unknown={}, rtr1=_probe(math.inf))
            curve = aq.empirical_residual_curve(
                {"probe_curves": probes}, aq.DEFAULT_FORMAT_RATES, -1.2
            )
            self.assertEqual(curve, ([], [], 0.0))
            self.assertEqual(aq.curve_correction(2.25, *curve), 0.0)


class AllocationTests(unittest.TestCase):
    def test_exact_budgets_and_deterministic_policy(self):
        policy = aq.AccuracyFirstPolicy()
        specs = [_spec(f"m{i}", kl=i + 1, depth=i / 24) for i in range(25)]
        costs = {
            spec["key"]: {
                "rtr1": 11 + i,
                "rtr2": 23 + 3 * i,
                "rtr3": 42 + 4 * i,
                "fp16": 61 + 7 * i,
            }
            for i, spec in enumerate(specs)
        }
        minimum = sum(row["rtr1"] for row in costs.values())
        maximum = sum(row["fp16"] for row in costs.values())
        middle = (minimum + maximum) // 2
        with self.assertRaisesRegex(ValueError, "below minimum"):
            policy.allocate_formats(specs, minimum - 1, costs)
        for budget in (minimum, minimum + 1, middle, maximum - 1, maximum, maximum * 2):
            with self.subTest(budget=budget):
                result = aq.allocate_accuracy_first(specs, budget, costs)
                self.assertEqual(result.keys(), costs.keys())
                self.assertEqual(policy.allocate_formats(specs, budget, costs), result)
                used = sum(costs[key][entry["fmt"]] for key, entry in result.items())
                self.assertLessEqual(used, budget)
                if budget >= maximum:
                    self.assertEqual(used, maximum)
                elif budget == middle:
                    self.assertGreater(used, minimum)
                    self.assertGreater(
                        len({entry["fmt"] for entry in result.values()}), 1
                    )

    def test_repairs_beat_greedy_on_nonconvex_menus(self):
        # Greedy spends six bytes once or four bytes twice. The last matrix
        # benefits more from a ten-byte jump than from its seven-byte step.
        for donors, kl, size in ((1, 23, 16), (2, 15, 14)):
            with self.subTest(donors=donors):
                specs = [_spec(f"m{i}", kl) for i in range(donors)]
                costs = {s["key"]: {"rtr2": 10, "fp16": size} for s in specs}
                specs.append(_spec("buyer", 35))
                costs["buyer"] = {"rtr2": 10, "rtr2p25": 17, "fp16": 20}
                menu = [
                    aq._format_menu(s, costs[s["key"]], aq.DEFAULT_FORMAT_RATES)
                    for s in specs
                ]
                chosen = [0] * len(menu)
                left = aq.greedy_fill(menu, chosen, 10)
                self.assertEqual(chosen, [1] * donors + [0])
                greedy_loss = sum(
                    row[j][1] for row, j in zip(menu, chosen, strict=True)
                )
                left = aq.exchange_repair(menu, chosen, left)
                if donors == 2:
                    self.assertEqual(chosen, [1, 1, 0])
                    left = aq.frontier_repair(menu, chosen, left)
                self.assertEqual(chosen, [0] * donors + [2])
                self.assertEqual(left, 0)
                loss = sum(row[j][1] for row, j in zip(menu, chosen, strict=True))
                self.assertLess(loss, greedy_loss)
                budget = 10 * len(specs) + 10
                result = aq.allocate_accuracy_first(specs, budget, costs)
                self.assertEqual(
                    [result[s["key"]]["fmt"] for s in specs],
                    ["rtr2"] * donors + ["fp16"],
                )
                self.assertEqual(
                    sum(costs[k][v["fmt"]] for k, v in result.items()), budget
                )

    def test_empty_tied_and_invalid_menus(self):
        self.assertEqual(aq.allocate_accuracy_first([], 0, {}), {})
        spec = _spec("m")
        for names in (("rtr4", "lm4"), ("lm4", "rtr4")):
            costs = {"m": dict.fromkeys(names, 100)}
            self.assertEqual(
                aq.allocate_accuracy_first([spec], 100, costs), {"m": {"fmt": "rtr4"}}
            )
        with self.assertRaisesRegex(ValueError, "unique"):
            aq.allocate_accuracy_first([spec, spec], 300, costs)
        with self.assertRaisesRegex(ValueError, "supported"):
            aq.allocate_accuracy_first([spec], 100, costs, rates={})
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            aq.allocate_accuracy_first([spec], 100, {"m": {"rtr2": -1}})

    def test_policy_settings_and_custom_rates(self):
        policy = aq.AccuracyFirstPolicy()
        spec = _spec("m")
        config = policy.configure({}, {"budget_bytes": 30})
        self.assertTrue(config["collect_fisher"])
        rates = {"low": 1.5, "mid": 2.5}
        costs = {"m": {"unknown": 0, "low": 11, "mid": 30}}
        result = policy.allocate_formats([spec], 30, costs, rates=rates)
        self.assertEqual(result, {"m": {"fmt": "mid"}})
        params = policy.quantize_matrix_params(spec, result["m"], {})
        self.assertEqual(params["cd_iters"], config["cd_iters"])
