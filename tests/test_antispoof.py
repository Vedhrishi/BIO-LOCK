"""The optional passive anti-spoofing check: the crop, the network wrapper, and how a session and the controller
use its score. The session tests use a stand-in for the network, so they run without the model file."""
import os
import csv
import shutil
import tempfile
import unittest

import numpy as np

from tests import helpers as H
from biolock import antispoof
from biolock import controller as C
from biolock import session as S
from biolock.config import load_config


class Fixed:
    """Stand-in for the network: always the same spoof probability."""

    def __init__(self, p, fail=False):
        self.p, self.fail, self.calls = p, fail, 0

    def score(self, crop):
        self.calls += 1
        if self.fail:
            raise RuntimeError('network error')
        assert crop.ndim == 3 and crop.shape[2] == 3 and crop.size
        return self.p


class CropTests(unittest.TestCase):
    def test_crop_is_clipped_to_the_frame(self):
        frame = np.zeros((100, 200, 3), np.uint8)
        self.assertEqual(antispoof.face_crop(frame, (20, 10, 50, 60)).shape, (60, 50, 3))
        self.assertEqual(antispoof.face_crop(frame, (-20, -10, 50, 60)).shape, (50, 30, 3))
        self.assertEqual(antispoof.face_crop(frame, (180, 80, 50, 60)).shape, (20, 20, 3))

    def test_a_box_outside_the_frame_gives_no_crop(self):
        frame = np.zeros((100, 200, 3), np.uint8)
        self.assertIsNone(antispoof.face_crop(frame, (300, 300, 50, 50)))
        self.assertIsNone(antispoof.face_crop(frame, (10, 10, 3, 3)))

    def test_extra_values_after_the_box_are_ignored(self):
        frame = np.zeros((100, 200, 3), np.uint8)       # a detector row: box, landmarks, score
        self.assertEqual(antispoof.face_crop(frame, [20.4, 10.2, 50, 60] + [0.0] * 11).shape, (60, 50, 3))


@unittest.skipUnless(antispoof.available(), 'the anti-spoofing model file is not present')
class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = antispoof.SpoofDetector()

    def test_probability_is_within_range_and_repeatable(self):
        crop = (np.random.RandomState(0).rand(150, 120, 3) * 255).astype(np.uint8)
        p = self.net.score(crop)
        self.assertTrue(0.0 <= p <= 1.0)
        self.assertEqual(p, self.net.score(crop))

    def test_batch_equals_single(self):
        rng = np.random.RandomState(1)
        crops = [(rng.rand(100 + 20 * i, 90, 3) * 255).astype(np.uint8) for i in range(3)]
        batch = self.net.scores(crops)
        for c, p in zip(crops, batch):
            self.assertAlmostEqual(self.net.score(c), float(p), places=5)


class SessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = H.fast_cfg()
        cls.engine = H.enrolled_engine(cls.cfg)
        cls.engine.last_face = (200.0, 120.0, 180.0, 200.0)     # the LBPH engine has no detector row of its own

    @classmethod
    def tearDownClass(cls):
        del cls.engine.last_face

    def play(self, net, **cfg):
        from biolock import sim
        c = H.fast_cfg(**cfg)
        clock = sim.SimClock()
        ses = S.Session(self.engine, c, S.MODE_VERIFY, clock=clock, spoof=net)
        return sim.run(ses, clock, H.actor(self.engine, H.OWNER, rng_seed=5).frame, max_frames=4000)

    def test_default_only_records_the_score(self):
        self.assertEqual(load_config(path='', use_env=False)['antispoof'], 'log')
        net = Fixed(0.99)
        r = self.play(net)
        self.assertEqual(r.outcome, S.OUT_ACCEPT, r.message)
        self.assertAlmostEqual(r.spoof_score, 0.99)
        self.assertEqual(net.calls, self.cfg['antispoof_frames'])

    def test_enforce_rejects_a_high_score_without_calling_it_a_failed_match(self):
        r = self.play(Fixed(0.99), antispoof='enforce')
        self.assertEqual((r.outcome, r.failed_stage), (S.OUT_REJECT, 'spoof'))
        self.assertGreaterEqual(r.score, self.engine.threshold)

    def test_enforce_accepts_a_low_score(self):
        r = self.play(Fixed(0.01), antispoof='enforce')
        self.assertEqual(r.outcome, S.OUT_ACCEPT, r.message)
        self.assertAlmostEqual(r.spoof_score, 0.01)

    def test_off_never_runs_the_network(self):
        net = Fixed(0.99)
        r = self.play(net, antispoof='off')
        self.assertEqual(r.outcome, S.OUT_ACCEPT)
        self.assertIsNone(r.spoof_score)
        self.assertEqual(net.calls, 0)

    def test_an_error_in_the_network_does_not_stop_the_attempt(self):
        net = Fixed(0.99, fail=True)
        r = self.play(net, antispoof='enforce')
        self.assertEqual(r.outcome, S.OUT_ACCEPT, r.message)
        self.assertIsNone(r.spoof_score)
        self.assertEqual(net.calls, 1)

    def test_without_a_network_nothing_changes(self):
        r = self.play(None, antispoof='enforce')
        self.assertEqual(r.outcome, S.OUT_ACCEPT)
        self.assertIsNone(r.spoof_score)

    def test_configuration_is_validated(self):
        for bad in (dict(antispoof='yes'), dict(antispoof_max=0), dict(antispoof_max=1.5), dict(antispoof_frames=0)):
            with self.assertRaises(ValueError, msg=bad):
                H.fast_cfg(**bad)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='biolock_spoof_')
        self.cfg = H.fast_cfg()
        self.now = [1000.0]
        self.ctl = C.Controller(os.path.join(self.tmp, 'drive'), self.cfg, clock=lambda: self.now[0])
        self.ctl.begin(S.MODE_ENROL)
        r = H.play(self.ctl.engine, self.cfg, S.MODE_ENROL, H.actor(self.ctl.engine, H.OWNER, rng_seed=21).frame)
        self.ctl.finalize(r)
        assert r.outcome == S.OUT_ENROLLED, r.message

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def result(self):
        r = S.Result(S.MODE_VERIFY)
        r.outcome, r.failed_stage, r.score, r.live_score, r.spoof_score = S.OUT_REJECT, 'spoof', 80.0, 80.0, 0.97
        r.match_frames = 15
        r.passed = {'presence': True, 'blink': True, 'head': True}
        r.frames, r.latency_s = 100, 3.3
        return r

    def test_suspected_reproduction_uses_no_attempt_and_never_wipes(self):
        c = self.cfg
        for _ in range(c['max_attempts'] + 2):
            self.now[0] += 100000
            r = self.ctl.finalize(self.result()) or self.result()
        self.assertEqual(self.ctl.attempts, 0)
        self.assertEqual(self.ctl.condition(), C.LOCKED)
        self.assertGreater(self.ctl.cooldown_left(), 0)

    def test_score_is_written_to_the_log(self):
        r = self.result()
        self.ctl.finalize(r)
        self.assertFalse(r.extra['counted'])
        with open(os.path.join(self.tmp, 'drive', 'logs', 'attempts.csv'), newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(rows[-1]['failed_stage'], 'spoof')
        self.assertAlmostEqual(float(rows[-1]['spoof_score']), 0.97, places=3)

    def test_detector_is_only_loaded_when_wanted(self):
        off = C.Controller(os.path.join(self.tmp, 'drive'), H.fast_cfg(antispoof='off'))
        self.assertIsNone(off._spoof_detector())
        self.assertEqual(self.ctl._spoof_detector() is not None, antispoof.available())


if __name__ == '__main__':
    unittest.main(verbosity=2)
