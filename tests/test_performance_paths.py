"""Run with: python -B -m unittest discover -s tests -v"""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial.distance import cosine

import optimization
from Results import metric


class MetricTests(unittest.TestCase):
    def test_sam_matches_scalar_cosine_across_chunks_and_layouts(self):
        rng = np.random.default_rng(42)
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype):
                reference = rng.random((70, 72, 19)).astype(dtype)[:, ::-1]
                data = rng.random(reference.shape).astype(dtype)[:, ::-1]
                ref = metric.normalize_spectra(reference).reshape(-1, 19)
                rec = metric.normalize_spectra(data).reshape(-1, 19)
                expected = np.mean([np.arccos(1 - cosine(a, b)) for a, b in zip(ref, rec)])
                actual = metric.calculate_sam(reference, data)
                np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-7)

    def test_combined_metrics_reuse_reference_and_normalize_each_output_once(self):
        rng = np.random.default_rng(7)
        reference = rng.random((16, 18, 13)).astype(np.float32)
        data = rng.random(reference.shape).astype(np.float32)
        original_reference, original_data = reference.copy(), data.copy()
        expected = (
            metric.calculate_psnr(reference, data),
            float(metric.calculate_ssim(reference, data)),
            metric.calculate_sam(reference, data),
        )
        with patch.object(metric, 'normalize_spectra', wraps=metric.normalize_spectra) as normalize:
            evaluator = metric.ReconstructionMetrics(reference)
            actual = evaluator.evaluate(data)
            evaluator.sam(data)
            self.assertEqual(normalize.call_count, 3)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(reference, original_reference)
        np.testing.assert_array_equal(data, original_data)

    def test_existing_degenerate_spectrum_conventions_are_preserved(self):
        zeros = np.zeros((16, 16, 3), dtype=np.float32)
        psnr, ssim, sam = metric.ReconstructionMetrics(zeros).evaluate(zeros)
        self.assertEqual(psnr, 100 / 3)
        self.assertEqual(ssim, 1.)
        self.assertTrue(np.isnan(sam))


class Factor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.5))
        self.register_buffer('calls', torch.tensor(0))

    def forward(self, value):
        self.calls.add_(1)
        return self.weight * value[:, :1]


class CheckpointTests(unittest.TestCase):
    def fit(self, before, checkpoint=None, epochs=1):
        im_net, spec_net = Factor(), Factor()
        spatial = torch.ones(1, 1, 16, 16)
        spectral = torch.linspace(-1, 1, 8).reshape(1, 1, 8)
        target = spectral.reshape(1, 8, 1, 1).expand(1, 8, 16, 16).clone()
        with patch.object(optimization, 'device', torch.device('cpu')):
            output, loss = optimization.Low_Rank_Decomposition_PnP(
                None, target, target, [im_net], [spec_net], epochs, 0., 1, 0, 0,
                initializer=lambda value, rank: (spatial, spectral),
                training_options={
                    'checkpoint_before_step': before,
                    'image_noise_std': 0., 'spectral_noise_std': 0.,
                },
                checkpoint_state=checkpoint,
            )
        if epochs == 1:
            torch.testing.assert_close(output, .25 * target)
        self.assertTrue(np.isfinite(loss))
        return im_net, spec_net

    def test_memory_checkpoint_preserves_step_timing_and_copies_buffers(self):
        for before in (False, True):
            with self.subTest(before=before):
                checkpoint = {}
                with patch.object(torch, 'save', side_effect=AssertionError('Unexpected disk write')):
                    im_net, spec_net = self.fit(before, checkpoint)
                saved = checkpoint['im_net']['weight'].clone()
                if before:
                    self.assertEqual(saved.item(), .5)
                    self.assertNotEqual(im_net.weight.item(), .5)
                else:
                    torch.testing.assert_close(saved, im_net.weight)
                with torch.no_grad():
                    im_net.weight.add_(5)
                    im_net.calls.add_(10)
                    spec_net.calls.add_(10)
                torch.testing.assert_close(checkpoint['im_net']['weight'], saved)
                self.assertEqual(checkpoint['im_net']['calls'].item(), 1)
                self.assertEqual(checkpoint['spec_net']['calls'].item(), 1)

    def test_standalone_fitting_writes_one_compatible_checkpoint(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory(prefix='factsd_test_') as temporary:
            try:
                os.chdir(temporary)
                Path('Results').mkdir()
                with patch.object(torch, 'save', wraps=torch.save) as save:
                    self.fit(True, epochs=3)
                self.assertEqual(save.call_count, 1)
                checkpoint = torch.load('Results/model_weights.pth', weights_only=True)
                self.assertEqual(set(checkpoint), {'im_net', 'spec_net'})
                self.assertGreater(checkpoint['im_net']['weight'].item(), .5)
            finally:
                os.chdir(previous)

    def test_admm_loads_external_warm_start_once_without_writing_it(self):
        previous = Path.cwd()
        args = SimpleNamespace(
            rho=.01, lambda_R=.0001, rank=1, iter_num=3, LR_iter=4,
            R_iter=3, num_C=8, mixed=0, ds=0, seed=1234,
            reset_model_weights=False, checkpoint_before_step=True,
        )
        with tempfile.TemporaryDirectory(prefix='factsd_test_') as temporary:
            try:
                os.chdir(temporary)
                Path('Results').mkdir()
                checkpoint = {'im_net': Factor().state_dict(), 'spec_net': Factor().state_dict()}
                path = Path('Results/model_weights.pth')
                torch.save(checkpoint, path)
                original = path.read_bytes()
                observation = torch.rand(16, 16, 8)
                with patch.object(optimization, 'device', torch.device('cpu')), \
                     patch.object(optimization, 'low_rank_model_load', side_effect=lambda *args: ([Factor()], [Factor()])), \
                     patch.object(torch, 'save', side_effect=AssertionError('Unexpected disk write')), \
                     patch.object(torch, 'load', wraps=torch.load) as load:
                    output = optimization.ADMM_Iter(observation, None, args)
                self.assertEqual(load.call_count, 1)
                self.assertEqual(path.read_bytes(), original)
                self.assertEqual(output.shape, observation.shape)
                self.assertTrue(torch.isfinite(output).all())
            finally:
                os.chdir(previous)


if __name__ == '__main__':
    unittest.main()
