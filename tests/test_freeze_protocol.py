"""The protocol freeze: what it records, that it is never replaced, and that changes and off-protocol attempts are
reported."""
import io
import os
import sys
import json
import shutil
import unittest
from contextlib import redirect_stdout
from unittest import mock

from tests import helpers as H

sys.path.insert(0, os.path.join(H.ROOT, 'tools'))
sys.path.insert(0, os.path.join(H.ROOT, 'experiments'))
import freeze_protocol as FP                        # noqa: E402
import trial_report as TR                           # noqa: E402
from biolock import __version__                     # noqa: E402
from biolock import metrics as M                    # noqa: E402
from biolock import session as S                    # noqa: E402


def copy_tree(dst):
    """The files a freeze covers, copied to a temporary project folder."""
    for p in FP.frozen_files(H.ROOT):
        os.makedirs(os.path.dirname(os.path.join(dst, p)), exist_ok=True)
        shutil.copyfile(os.path.join(H.ROOT, p), os.path.join(dst, p))


def freeze(root):
    with redirect_stdout(io.StringIO()):
        return FP.main(['--root', root, '--allow-dirty'])


class FreezeTests(H.TempDirCase, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.root = os.path.join(self.tmp, 'project')
        copy_tree(self.root)

    def test_freeze_records_files_settings_and_version(self):
        self.assertEqual(freeze(self.root), 0)
        fz = FP.load(self.root)
        self.assertEqual(fz['app_version'], __version__)
        self.assertIn('docs/STUDY_PROTOCOL.md', fz['sha256'])
        self.assertIn('biolock/session.py', fz['sha256'])
        self.assertIn('experiments/summarize_live_logs.py', fz['sha256'])
        self.assertTrue(any(p.endswith('.onnx') for p in fz['sha256']))
        self.assertEqual(fz['settings']['sface_min_conf'], 55.0)
        self.assertEqual(FP.check(self.root), [])

    def test_line_endings_of_a_checkout_are_not_a_change(self):
        freeze(self.root)
        path = os.path.join(self.root, FP.PROTOCOL)
        data = H.read_bytes(path).replace(b'\r\n', b'\n')
        with open(path, 'wb') as f:
            f.write(data.replace(b'\n', b'\r\n'))           # as a Windows checkout writes it
        self.assertEqual(FP.check(self.root), [])
        with open(path, 'wb') as f:
            f.write(data + b'\nA late change.\n')
        self.assertIn('`docs/STUDY_PROTOCOL.md` has changed since the freeze.', FP.check(self.root))

    def test_a_freeze_is_never_replaced(self):
        freeze(self.root)
        before = H.read_bytes(os.path.join(self.root, FP.FREEZE))
        self.assertEqual(freeze(self.root), 1)
        self.assertEqual(H.read_bytes(os.path.join(self.root, FP.FREEZE)), before)

    def test_without_a_protocol_there_is_nothing_to_freeze(self):
        os.remove(os.path.join(self.root, FP.PROTOCOL))
        self.assertEqual(freeze(self.root), 1)
        self.assertIsNone(FP.load(self.root))
        self.assertIsNone(FP.check(self.root))

    def test_changed_added_and_missing_files_are_reported(self):
        freeze(self.root)
        with open(os.path.join(self.root, 'biolock', 'session.py'), 'a', encoding='utf-8') as f:
            f.write('\n# changed after the freeze\n')
        with open(os.path.join(self.root, 'biolock', 'extra.py'), 'w', encoding='utf-8') as f:
            f.write('x = 1\n')
        os.remove(os.path.join(self.root, 'experiments', 'trial_report.py'))
        text = ' '.join(FP.check(self.root))
        self.assertIn('`biolock/session.py` has changed', text)
        self.assertIn('`biolock/extra.py` was added', text)
        self.assertIn('`experiments/trial_report.py` was frozen but is missing', text)

    def test_a_changed_setting_is_reported(self):
        freeze(self.root)
        with mock.patch.object(FP, 'settings', return_value=dict(FP.load(self.root)['settings'], sface_min_conf=50.0)):
            self.assertEqual(FP.check(self.root), ['Setting `sface_min_conf` is 50.0 now, 55.0 in the freeze.'])

    def test_attempts_off_the_protocol_are_reported(self):
        freeze(self.root)
        ok = {'app_version': __version__, 'matcher': 'sface', 'min_conf': '55', 'match_frames_cfg': '15',
              'motion_thresh': '0.009', 'enrol_frames': '100'}
        rows = [ok, dict(ok, app_version='10.0'), dict(ok, min_conf='40'), dict(ok, matcher='lbph'),
                dict(ok, motion_thresh='')]
        text = ' '.join(FP.check(self.root, rows))
        self.assertIn('1 logged attempt(s) were made with application version 10.0', text)
        self.assertIn('1 logged attempt(s) were decided at threshold 40', text)
        self.assertIn('`matcher` = lbph', text)
        self.assertNotIn('motion_thresh', text)                 # an empty value is not a deviation
        self.assertEqual(FP.check(self.root, [ok]), [])


class ReportTests(H.TempDirCase, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.root = os.path.join(self.tmp, 'project')
        copy_tree(self.root)
        self.csv = os.path.join(self.tmp, 'logs', 'attempts.csv')
        log = M.MetricsLogger(self.csv)
        cfg = H.load_config(path='', use_env=False)          # the shipped settings, as the protocol fixes them
        for label, outcome in (('genuine', 'accept'), ('impostor', 'reject')):
            r = S.Result(S.MODE_VERIFY)
            r.outcome, r.failed_stage, r.score, r.live_score = outcome, '' if outcome == 'accept' else 'match', 70, 70
            r.passed = {'presence': True, 'blink': True, 'head': True}
            log.log_result(r, cfg, trial_label=label, matcher='sface', threshold=55.0, version=__version__)

    def report(self):
        out = os.path.join(self.tmp, 'pack')
        with mock.patch.object(TR, 'PROTOCOL_ROOT', self.root), \
                mock.patch.object(sys, 'argv', ['trial_report.py', '--csv', self.csv, '--out', out]), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(TR.main(), 0)
        with open(os.path.join(out, 'REPORT.md'), encoding='utf-8') as f, \
                open(os.path.join(out, 'MANIFEST.json'), encoding='utf-8') as g:
            return f.read(), json.load(g)

    def test_report_without_a_freeze_calls_the_trials_exploratory(self):
        text, man = self.report()
        self.assertIn('No protocol was frozen', text)
        self.assertIsNone(man['protocol_freeze'])

    def test_trials_before_the_freeze_are_not_part_of_the_study(self):
        freeze(self.root)                       # frozen now, after the attempts were logged
        fz = FP.load(self.root)
        fz['frozen_at'] = '2999-01-01T00:00:00+00:00'
        with open(os.path.join(self.root, FP.FREEZE), 'w', encoding='utf-8') as f:
            json.dump(fz, f)
        text, man = self.report()
        self.assertIn('2 logged attempt(s) were made before the protocol was frozen', text)
        self.assertEqual(len(man['protocol_deviations']), 1)

    def test_trials_after_the_freeze_on_protocol_have_no_deviation(self):
        freeze(self.root)
        fz = FP.load(self.root)
        fz['frozen_at'] = '2000-01-01T00:00:00+00:00'
        with open(os.path.join(self.root, FP.FREEZE), 'w', encoding='utf-8') as f:
            json.dump(fz, f)
        text, man = self.report()
        self.assertIn('No deviation', text)
        self.assertEqual(man['protocol_deviations'], [])
        self.assertEqual(man['protocol_freeze']['app_version'], __version__)


if __name__ == '__main__':
    unittest.main(verbosity=2)
