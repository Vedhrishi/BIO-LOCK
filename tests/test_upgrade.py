"""A drive enrolled by version 10 (LBPH template, vault key, unencrypted hidden SecureVault, no vault keys)
opened by this version: it unlocks with the old matcher, then a re-enrolment switches it to the embedding
matcher and encrypts the vault. No vault file may be lost on any path."""
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from tests import helpers as H
from biolock import controller as C
from biolock import session as S
from biolock import deep
from biolock import vault
from biolock import winutil
from biolock.engine import FaceEngine
from biolock.metrics import load_attempts
from tests.test_controller import verify_result

FILES = {'a.txt': b'first file', os.path.join('sub', 'b.bin'): bytes(range(256)) * 40}


def crops(seed, n=24, jitter=6):
    rng = np.random.RandomState(seed)
    base = (rng.rand(112, 112, 3) * 255).astype(np.uint8)
    return [np.clip(base.astype(int) + rng.randint(-jitter, jitter + 1, base.shape), 0, 255).astype(np.uint8)
            for _ in range(n)]


def enrol_result(seed=1):
    r = S.Result(S.MODE_ENROL)
    r.outcome, r.samples, r.quality = S.OUT_ENROLLED, crops(seed), 90
    return r


def read(path):
    with open(path, 'rb') as f:
        return f.read()


@unittest.skipUnless(deep.available(), 'embedding models are not installed')
class UpgradeFromVersion10Tests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Build a version 10 drive once: LBPH enrolment, then remove what version 11 adds."""
        cls.lbph_cfg = H.fast_cfg()
        cls.master = tempfile.mkdtemp(prefix='biolock_v10_')
        ctl = C.Controller(cls.master, cls.lbph_cfg)
        r = H.play(ctl.engine, cls.lbph_cfg, S.MODE_ENROL, H.actor(ctl.engine, H.OWNER, rng_seed=31).frame)
        ctl.finalize(r)
        assert r.outcome == S.OUT_ENROLLED, r.message
        for name in ('vault.pub', 'vault.slots'):
            p = os.path.join(ctl.store.lock_dir, name)
            winutil.set_hidden(p, False)
            os.remove(p)
        shutil.rmtree(ctl.store.locked_dir, ignore_errors=True)
        for rel, data in FILES.items():
            p = os.path.join(ctl.store.vault_dir, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, 'wb') as f:
                f.write(data)
        ctl.store.vault_hide()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.master, ignore_errors=True)

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='biolock_test_')
        self.base = os.path.join(self.tmp, 'drive')
        shutil.copytree(self.master, self.base)
        self.cfg = H.fast_cfg(matcher='sface')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def vault_files(self, ctl):
        out = {}
        for rel in FILES:
            p = os.path.join(ctl.store.vault_dir, rel)
            if os.path.isfile(p):
                out[rel] = read(p)
        return out

    def unlocked_v10(self):
        ctl = C.Controller(self.base, self.cfg)
        ctl.finalize(verify_result(S.OUT_ACCEPT))
        self.assertTrue(ctl.unlocked)
        return ctl

    def test_version_10_drive_opens_with_the_old_matcher(self):
        self.assertEqual(deep.template_kind(os.path.join(self.base, '.biolock', 'face_model.npz')), 'lbph')
        ctl = C.Controller(self.base, self.cfg)
        self.assertNotIsInstance(ctl.engine, deep.DeepEngine)
        self.assertIsInstance(ctl.engine, FaceEngine)
        self.assertEqual(ctl.condition(), C.LOCKED)              # not DAMAGED
        self.assertTrue(ctl.upgrade_pending)
        self.assertFalse(ctl.keys.exists())
        with self.assertRaises(C.Refused):                       # re-enrolment only after an unlock
            ctl.begin(S.MODE_ENROL)
        ctl.finalize(verify_result(S.OUT_ACCEPT))
        self.assertTrue(ctl.unlocked)
        self.assertEqual(self.vault_files(ctl), FILES)            # the plain vault is shown as it was

    def test_simulated_owner_unlocks_a_version_10_drive(self):
        ctl = C.Controller(self.base, self.cfg)
        r = H.play(ctl.engine, self.cfg, S.MODE_VERIFY, H.actor(ctl.engine, H.OWNER, rng_seed=32).frame)
        ctl.finalize(r)
        self.assertEqual(r.outcome, S.OUT_ACCEPT, r.message)
        self.assertTrue(ctl.unlocked)

    def test_re_enrolment_switches_the_matcher_and_encrypts_the_vault(self):
        ctl = self.unlocked_v10()
        ses = ctl.begin(S.MODE_ENROL)
        self.assertIsInstance(ses.engine, deep.DeepEngine)
        r = ctl.finalize(enrol_result())
        self.assertEqual(r.outcome, S.OUT_ENROLLED, r.message)
        self.assertTrue(r.extra.get('upgraded'))
        self.assertTrue(r.extra.get('recovery_code'))
        self.assertEqual(r.samples, [])
        self.assertIsInstance(ctl.engine, deep.DeepEngine)
        self.assertFalse(ctl.upgrade_pending)
        self.assertTrue(ctl.keys.exists())
        self.assertTrue(ctl.unlocked)                             # the session stays open
        self.assertEqual(deep.template_kind(ctl.store.model_file), 'sface')
        self.assertEqual(self.vault_files(ctl), FILES)
        self.assertIn('UPGRADED', ctl.store.read_log())
        rows = [(r['mode'], r['matcher'], float(r['min_conf'])) for r in load_attempts(ctl.metrics.attempts_csv)]
        self.assertEqual(rows[-2:], [('verify', 'lbph', self.cfg['min_conf']),            # the engine that decided
                                     ('enrol', 'sface', self.cfg['sface_min_conf'])])
        ctl.lock()
        self.assertEqual(self.vault_files(ctl), {})               # sealed: no plaintext left
        self.assertEqual(len(os.listdir(ctl.store.locked_dir)), len(FILES))
        again = C.Controller(self.base, self.cfg)
        self.assertIsInstance(again.engine, deep.DeepEngine)
        self.assertEqual(again.condition(), C.LOCKED)
        self.assertFalse(again.upgrade_pending)
        again.finalize(verify_result(S.OUT_ACCEPT))
        self.assertTrue(again.unlocked)
        self.assertEqual(self.vault_files(again), FILES)
        self.assertEqual(again.state['total_unlocks'], 2)

    def test_abandoned_re_enrolment_changes_nothing(self):
        ctl = self.unlocked_v10()
        before = {n: read(os.path.join(ctl.store.lock_dir, n)) for n in ('face_model.npz', 'vault.key')}
        ctl.begin(S.MODE_ENROL)
        r = S.Result(S.MODE_ENROL)
        r.outcome, r.failed_stage = S.OUT_TIMEOUT, 'blink'
        ctl.finalize(r)
        self.assertTrue(ctl.upgrade_pending)
        self.assertFalse(ctl.keys.exists())
        for n, data in before.items():
            self.assertEqual(read(os.path.join(ctl.store.lock_dir, n)), data)
        ctl.lock()
        self.assertEqual(C.Controller(self.base, self.cfg).condition(), C.LOCKED)

    def test_failed_save_restores_the_old_enrolment(self):
        ctl = self.unlocked_v10()
        ctl.begin(S.MODE_ENROL)
        with mock.patch.object(vault, 'save_key', side_effect=OSError('drive removed')):
            r = ctl.finalize(enrol_result())
        self.assertEqual(r.outcome, S.OUT_ERROR)
        self.assertIn('previous one is still in use', r.message)
        self.assertEqual(deep.template_kind(ctl.store.model_file), 'lbph')
        self.assertFalse(ctl.keys.exists())
        self.assertNotIsInstance(ctl.engine, deep.DeepEngine)
        self.assertEqual(self.vault_files(ctl), FILES)
        ctl.lock()
        again = C.Controller(self.base, self.cfg)                 # still opens with the old enrolment
        self.assertEqual(again.condition(), C.LOCKED)
        self.assertTrue(again.upgrade_pending)
        again.finalize(verify_result(S.OUT_ACCEPT))
        self.assertTrue(again.unlocked)

    def test_re_enrolment_finished_after_an_idle_lock_seals_the_vault(self):
        ctl = self.unlocked_v10()
        ctl.begin(S.MODE_ENROL)
        ctl.lock('idle')                                           # auto-lock while the samples were captured
        r = ctl.finalize(enrol_result())
        self.assertEqual(r.outcome, S.OUT_ENROLLED)
        self.assertFalse(ctl.unlocked)
        self.assertEqual(self.vault_files(ctl), {})
        self.assertEqual(len(os.listdir(ctl.store.locked_dir)), len(FILES))

    def test_no_upgrade_offered_with_the_lbph_setting_or_without_the_models(self):
        ctl = C.Controller(self.base, H.fast_cfg(matcher='lbph'))
        self.assertEqual(ctl.condition(), C.LOCKED)
        self.assertFalse(ctl.upgrade_pending)
        with mock.patch.object(deep, 'available', return_value=False):
            ctl = C.Controller(self.base, self.cfg)
            self.assertEqual(ctl.condition(), C.LOCKED)
            self.assertFalse(ctl.upgrade_pending)

    def test_new_drive_is_still_enrolled_with_the_configured_matcher(self):
        ctl = C.Controller(os.path.join(self.tmp, 'new'), self.cfg)
        self.assertEqual(ctl.condition(), C.NEW)
        self.assertIsInstance(ctl.engine, deep.DeepEngine)
        self.assertFalse(ctl.upgrade_pending)


if __name__ == '__main__':
    unittest.main()
