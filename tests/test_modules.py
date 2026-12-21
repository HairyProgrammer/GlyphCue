"""CPU checks with geometric inputs. Run python -m unittest discover -s tests."""

import unittest

import numpy as np
import torch

from glyphcue.asm import AlignedStructureModulation
from glyphcue.bti import BottleneckTopologyInteraction
from glyphcue.rtt import build_rtt
from glyphcue.tcb import (
    AnalyticSimilarityCanonicalizer,
    TopologyConditionedCanonicalizationBlock,
)


def fork_image():
    """Draw three one-pixel branches with a shared junction."""
    gray = np.ones((48, 48), dtype=np.float32)
    steps = np.arange(1, 14)
    gray[22 - steps, 24 - steps] = 0
    gray[22 - steps, 24 + steps] = 0
    gray[22:38, 24] = 0
    return gray


class TestRTT(unittest.TestCase):
    def test_descriptors_and_padding(self):
        tokens, mask = build_rtt(fork_image())
        self.assertEqual(tokens.shape, (256, 17))
        self.assertEqual(tokens.dtype, torch.float32)
        self.assertEqual(mask.shape, (256,))
        self.assertEqual(mask.dtype, torch.bool)
        self.assertTrue(torch.isfinite(tokens).all())
        self.assertTrue(mask.any() and (~mask).any())
        self.assertEqual(torch.count_nonzero(tokens[~mask]).item(), 0)

        valid = tokens[mask]
        # Only the first nine fields are unsigned. The last eight encode
        # spectral positions whose signs can depend on the eigensolver.
        self.assertTrue(((valid[:, :9] >= 0) & (valid[:, :9] <= 1)).all())
        self.assertTrue((valid[:, :2].sum(dim=1) == 1).all())
        self.assertTrue((valid[:, 1] == 1).any())  # edge samples
        self.assertTrue((valid[:, 2] == 1).any())  # endpoints
        self.assertTrue((valid[:, 3] == 1).any())  # junctions

    def test_repeatable_sampling_with_small_budget(self):
        tokens, mask = build_rtt(fork_image(), k=8, seed=37)
        repeat, repeat_mask = build_rtt(fork_image(), k=8, seed=37)
        self.assertEqual(tokens.shape, (8, 17))
        self.assertTrue(mask.all())
        self.assertTrue(torch.equal(mask, repeat_mask))
        torch.testing.assert_close(tokens[:, :9], repeat[:, :9])

    def test_white_background_has_no_tokens(self):
        tokens, mask = build_rtt(np.ones((48, 48), dtype=np.float32))
        self.assertFalse(mask.any())
        self.assertEqual(torch.count_nonzero(tokens).item(), 0)

    def test_invalid_arguments(self):
        for array in (np.ones((2, 3, 4)), np.array([[np.nan]]), np.array([[-1.0]])):
            with self.assertRaises(ValueError):
                build_rtt(array)
        for options in ({"k": 0}, {"seed": -1}):
            with self.assertRaises(ValueError):
                build_rtt(fork_image(), **options)


class TestConditioning(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(42)

    @torch.inference_mode()
    def test_known_translation_from_manual_hint(self):
        ref = torch.from_numpy(fork_image())[None, None]
        # White image isolates the corridor hint from image darkness.
        image = torch.ones(1, 3, 48, 48)
        target = torch.roll(1 - ref, shifts=(-4, 5), dims=(-2, -1))
        hint = torch.cat((target, torch.zeros_like(target)), dim=1)
        aligned, foreground, stats = AnalyticSimilarityCanonicalizer()(ref, image, hint)
        self.assertAlmostEqual(stats["scale"].item(), 1.0, places=5)
        # Interpolation may soften the contour at subpixel boundaries.
        self.assertTrue(torch.equal(foreground > 0.5, target.bool()))
        self.assertTrue(torch.equal(aligned < 0.5, target.bool()))
        self.assertTrue((aligned[..., :4] == 1).all())

    @torch.inference_mode()
    def test_two_channel_structure_and_forwarded_tokens(self):
        gray = fork_image()
        tokens, mask = build_rtt(gray)
        tokens, mask = tokens[None], mask[None]
        ref = torch.from_numpy(gray)[None, None]
        image = ref.repeat(1, 3, 1, 1)
        image[..., 21:25, :] = 1
        block = TopologyConditionedCanonicalizationBlock().eval()
        out = block.build_tcb_condition(image, ref, tokens, mask)
        for name, channels in (("hint", 2), ("aligned_ref", 1),
                               ("aligned_fg", 1), ("aligned_struct_map", 2)):
            with self.subTest(output=name):
                value = out[name]
                self.assertEqual(value.shape, (1, channels, 48, 48))
                self.assertTrue(torch.isfinite(value).all())
                self.assertTrue(((value >= 0) & (value <= 1)).all())
        structure = out["aligned_struct_map"]
        self.assertTrue((structure[:, 1] >= structure[:, 0]).all())
        forwarded, forwarded_mask = out["rtt_condition"]
        self.assertTrue(torch.equal(forwarded, tokens))
        self.assertTrue(torch.equal(forwarded_mask, mask))

        features = torch.randn(1, 4, 48, 48)
        asm = AlignedStructureModulation(2, 4, hidden=8).eval()
        result = asm(features, structure)
        self.assertEqual(result.shape, features.shape)
        self.assertTrue(torch.isfinite(result).all())

        absent = block.build_tcb_condition(image, None, None, None)
        self.assertIsNone(absent["rtt_condition"])
        self.assertFalse(absent["aligned_struct_map"].any())
        self.assertEqual(absent["tcb_stats"]["corridor_mean"], 0.0)
        self.assertEqual(absent["tcb_stats"]["missing_mean"], 0.0)

    @torch.inference_mode()
    def test_asm_limits_scale_and_bias(self):
        asm = AlignedStructureModulation(2, 4, hidden=8).eval()
        # Drive both halves of the output layer into saturation.
        asm.to_gb.bias[:4].fill_(50)
        asm.to_gb.bias[4:].fill_(-50)
        structure = torch.rand(1, 2, 12, 12)
        zeros = torch.zeros(1, 4, 12, 12)
        beta = asm(zeros, structure)
        gamma = asm(zeros + 1, structure) - beta - 1
        torch.testing.assert_close(beta, torch.full_like(beta, -0.1))
        torch.testing.assert_close(gamma, torch.full_like(gamma, 0.1))


class TestBTI(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(17)
        self.module = BottleneckTopologyInteraction(
            q_ch=8, time_ch=12, alpha_init=1.0, gate_bias_init=0.0
        ).eval()
        self.features = torch.randn(1, 8, 4, 5)
        self.time = torch.randn(1, 12)
        tokens, mask = build_rtt(fork_image())
        self.tokens, self.mask = tokens[None], mask[None]

    @torch.inference_mode()
    def test_padding_does_not_change_attention(self):
        changed = self.tokens.clone()
        changed[~self.mask] = torch.arange(17, dtype=changed.dtype)
        expected = self.module(self.features, self.time, self.tokens, self.mask)
        actual = self.module(self.features, self.time, changed, self.mask)
        self.assertEqual(actual.shape, self.features.shape)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertFalse(torch.equal(actual, self.features))
        torch.testing.assert_close(actual, expected)

    @torch.inference_mode()
    def test_empty_mask_and_zero_strength_are_identity(self):
        empty = torch.zeros_like(self.mask)
        for mask, strength in ((empty, 1.0), (self.mask, 0.0)):
            with self.subTest(strength=strength):
                result = self.module(self.features, self.time, self.tokens, mask,
                                     strength=strength)
                self.assertTrue(torch.equal(result, self.features))

    @torch.inference_mode()
    def test_skipped_attention_clears_previous_statistics(self):
        for tokens, mask in ((None, None), (self.tokens, torch.zeros_like(self.mask))):
            self.module(self.features, self.time, self.tokens, self.mask)
            self.assertEqual(self.module.last_stats["rtt_used"], 1.0)
            out = self.module(self.features, self.time, tokens, mask)
            self.assertTrue(torch.equal(out, self.features))
            for key in ("rtt_used", "gate_mean", "delta_abs", "delta_l2", "inj_abs"):
                self.assertEqual(self.module.last_stats[key], 0.0)

    @torch.inference_mode()
    def test_mixed_batch_bypasses_only_empty_rows(self):
        features = torch.cat((-self.features, self.features))
        time = torch.cat((-self.time, self.time))
        tokens = self.tokens.repeat(2, 1, 1)
        mask = torch.cat((torch.zeros_like(self.mask), self.mask))
        result = self.module(features, time, tokens, mask)
        expected = self.module(self.features, self.time, self.tokens, self.mask)
        self.assertTrue(torch.equal(result[:1], features[:1]))
        torch.testing.assert_close(result[1:], expected)
        self.assertFalse(torch.equal(result[1:], features[1:]))


if __name__ == "__main__":
    unittest.main()
