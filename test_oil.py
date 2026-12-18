import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from oil import process_images, save, stages


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.RandomState(10).randint(0, 256, (64, 64, 3), dtype=np.uint8)

    def simulate(self, seed=42, strength=0.4):
        return dict(stages(self.image, strength, np.random.RandomState(seed)))

    def test_seed(self):
        a, b, c = self.simulate(), self.simulate(), self.simulate(43)
        self.assertEqual(len(a), 8)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
            self.assertEqual(a[key].shape, self.image.shape)
            self.assertEqual(a[key].dtype, np.uint8)
        np.testing.assert_array_equal(a['radial'], c['radial'])
        self.assertFalse(np.array_equal(a['grain'], c['grain']))

    def test_strength(self):
        data = self.simulate(strength=0)
        np.testing.assert_array_equal(data['grain'], data['radial'])
        data = self.simulate()
        noise = np.random.RandomState(42).normal(0.5, 0.2, self.image.shape).astype(np.float32)
        expected = cv2.addWeighted(data['radial'].astype(np.float32) / 255, 1, noise * 0.4, 0.4, 0)
        np.testing.assert_array_equal(data['grain'], (expected * 255).astype(np.uint8))

    def test_output_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'source'
            dest = Path(folder) / 'dest'
            for name in ('a', 'b'):
                save(source / name / 'same.png', self.image)
            process_images(source, dest, seed=42, save_stages=True)
            for name in ('a', 'b'):
                self.assertTrue((dest / name / 'same.png').exists())
                self.assertEqual(len(list((dest / 'stages' / name / 'same.png').glob('*.png'))), 8)
            with self.assertRaises(ValueError):
                process_images(source, source / 'nested')
