"""The embedding matcher (biolock/deep.py). Drawn faces have no real landmarks, so these tests cover the
template handling and scoring with fixed images; accuracy on photographs is measured by
experiments/benchmark_deep.py."""
import os
import unittest

import numpy as np

from tests import helpers as H
from biolock import deep
from biolock.engine import FaceEngine


def crops(seed, n=8, jitter=6):
    rng = np.random.RandomState(seed)
    base = (rng.rand(112, 112, 3) * 255).astype(np.uint8)
    return [np.clip(base.astype(int) + rng.randint(-jitter, jitter + 1, base.shape), 0, 255).astype(np.uint8)
            for _ in range(n)]


@unittest.skipUnless(deep.available(), 'embedding models are not installed')
class DeepEngineTests(H.TempDirCase, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.cfg = H.fast_cfg(matcher='sface')
        self.path = os.path.join(self.tmp, 'face_model.npz')

    def test_factory_follows_the_configuration(self):
        self.assertIsInstance(deep.make_engine(self.cfg), deep.DeepEngine)
        lbph = deep.make_engine(H.fast_cfg(matcher='lbph'))
        self.assertNotIsInstance(lbph, deep.DeepEngine)
        self.assertIsInstance(lbph, FaceEngine)
        self.assertEqual(deep.make_engine(self.cfg).threshold, self.cfg['sface_min_conf'])
        self.assertEqual(lbph.threshold, self.cfg['min_conf'])

    def test_embeddings_are_unit_length_and_repeatable(self):
        E = deep.DeepEngine(self.cfg)
        a, b = E.features(crops(1)[0]), E.features(crops(1)[0])
        self.assertEqual(a.shape, (deep.DIM,))
        self.assertAlmostEqual(float(np.linalg.norm(a)), 1.0, places=4)
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_template_round_trip_and_scoring(self):
        E = deep.DeepEngine(self.cfg, self.path)
        own = crops(1)
        self.assertEqual(E.train(own), len(own))
        again = deep.DeepEngine(self.cfg, self.path)
        self.assertTrue(again.trained)
        self.assertEqual(again.digest(), E.digest())
        s_own = again.components(own[0])['lbph']
        s_other = again.components(crops(2)[0])['lbph']
        self.assertGreater(s_own, 90)
        self.assertGreater(s_own, s_other)
        self.assertTrue(0.0 <= s_other <= 100.0)

    def test_decision_uses_the_median_and_the_embedding_threshold(self):
        E = deep.DeepEngine(self.cfg)
        T = self.cfg['sface_min_conf']
        self.assertEqual(E.decide([]), (False, 0.0))
        self.assertTrue(E.decide([T + 1, T + 2, 0.0])[0])
        self.assertFalse(E.decide([T - 1, T - 2, 100.0])[0])

    def test_untrained_engine_scores_zero(self):
        E = deep.DeepEngine(self.cfg)
        self.assertEqual(E.components(crops(1)[0])['lbph'], 0.0)

    def test_damaged_or_foreign_template_is_refused(self):
        E = deep.DeepEngine(self.cfg, self.path)
        E.train(crops(1))
        data = H.read_bytes(self.path)
        with open(self.path, 'r+b') as f:                               # the template file is hidden: no 'wb'
            f.truncate(len(data) // 2)
        bad = deep.DeepEngine(self.cfg, self.path)
        self.assertFalse(bad.trained)
        self.assertIsNotNone(bad.load_error)
        lbph_path = os.path.join(self.tmp, 'lbph.npz')
        H.enrolled_engine(H.fast_cfg(), lbph_path)                      # an LBPH template is not an embedding one
        other = deep.DeepEngine(self.cfg, lbph_path)
        self.assertFalse(other.trained)

    def test_no_landmarks_means_no_sample(self):
        E = deep.DeepEngine(self.cfg)
        blank = np.full((480, 640), 128, np.uint8)
        E.frame = None
        self.assertIsNone(E.extract(blank, blank, (200, 120, 200, 200)))


if __name__ == '__main__':
    unittest.main()
