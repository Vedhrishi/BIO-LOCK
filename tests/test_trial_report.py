"""The evidence folder made from a live-trial log: complete, traceable to the log, never overwritten."""
import io
import os
import sys
import json
import hashlib
import unittest
from contextlib import redirect_stdout
from unittest import mock

from tests import helpers as H
from biolock import metrics as M
from biolock import session as S

sys.path.insert(0, os.path.join(H.ROOT, 'experiments'))
import trial_report as TR                           # noqa: E402


def result(outcome, stage='', score=80.0):
    r = S.Result(S.MODE_VERIFY)
    r.outcome, r.failed_stage, r.score, r.live_score = outcome, stage, score, score
    r.passed = {'presence': True, 'blink': True, 'head': True}
    r.match_frames, r.frames, r.latency_s = 15, 120, 4.0
    return r


class TrialReportTests(H.TempDirCase, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.csv = os.path.join(self.tmp, 'logs', 'attempts.csv')
        self.out = os.path.join(self.tmp, 'pack')

    def log(self, n_genuine=3, n_impostor=2):
        log, cfg = M.MetricsLogger(self.csv), H.fast_cfg()
        for _ in range(n_genuine):
            log.log_result(result('accept'), cfg, trial_label='genuine', matcher='sface', threshold=55.0,
                           version='11.0')
        for _ in range(n_impostor):
            log.log_result(result('reject', 'match', 20.0), cfg, trial_label='impostor', matcher='sface',
                           threshold=55.0, version='11.0')
        log.log_result(result('accept'), cfg, matcher='sface', threshold=55.0)        # unlabelled: ignored

    def run_tool(self, *extra):
        buf = io.StringIO()
        with mock.patch.object(sys, 'argv', ['trial_report.py', '--csv', self.csv, '--out', self.out, *extra]), \
                redirect_stdout(buf):
            code = TR.main()
        return code, buf.getvalue()

    def test_folder_is_complete_and_the_hashes_match(self):
        self.log()
        code, _text = self.run_tool('--participants', '4', '--camera', 'test camera')
        self.assertEqual(code, 0)
        with open(os.path.join(self.out, 'MANIFEST.json'), encoding='utf-8') as f:
            man = json.load(f)
        self.assertEqual(sorted(man['sha256']), ['REPORT.md', 'attempts.csv', 'summary.json', 'summary.txt'])
        for name, digest in man['sha256'].items():
            self.assertEqual(hashlib.sha256(H.read_bytes(os.path.join(self.out, name))).hexdigest(), digest, name)
        self.assertEqual(H.read_bytes(os.path.join(self.out, 'attempts.csv')), H.read_bytes(self.csv))
        self.assertEqual((man['trials'], man['by_label']['genuine'], man['by_label']['impostor']), (5, 3, 2))
        self.assertEqual(man['participants'], 4)

    def test_report_says_what_is_missing(self):
        self.log()
        self.run_tool()
        with open(os.path.join(self.out, 'REPORT.md'), encoding='utf-8') as f:
            report = f.read()
        self.assertIn('These are new experiments', report)
        self.assertIn('Only 3 `genuine` trials', report)
        self.assertIn('No `attack_replay` trials were recorded', report)
        self.assertIn('one day', report)
        self.assertIn('number of participants was not given', report)
        self.assertNotIn(self.tmp, report)                  # no local paths in the report

    def test_no_shortfall_is_invented_when_the_plan_is_met(self):
        rows = []
        for day in ('2026-12-01', '2026-12-02'):
            for label in M.TRIAL_LABELS:
                rows += [{'trial_label': label, 'timestamp': f'{day}T10:00:00', 'app_version': '11.0'}] * 15
        missing, counts, days = TR.shortfalls(rows, 6)
        self.assertEqual(missing, [])
        self.assertEqual(set(counts.values()), {30})
        self.assertEqual(len(days), 2)

    def test_an_existing_folder_is_not_overwritten(self):
        self.log()
        self.assertEqual(self.run_tool()[0], 0)
        before = H.read_bytes(os.path.join(self.out, 'MANIFEST.json'))
        code, text = self.run_tool()
        self.assertEqual(code, 1)
        self.assertIn('never overwritten', text)
        self.assertEqual(H.read_bytes(os.path.join(self.out, 'MANIFEST.json')), before)

    def test_one_log_per_participant_is_kept_and_pooled(self):
        self.log(n_genuine=3, n_impostor=2)
        csv2 = os.path.join(self.tmp, 'drive2', 'attempts.csv')
        self.csv, first = csv2, self.csv
        self.log(n_genuine=1, n_impostor=1)
        buf = io.StringIO()
        argv = ['trial_report.py', '--csv', f'P1={first}', f'P2={csv2}', '--out', self.out]
        with mock.patch.object(sys, 'argv', argv), redirect_stdout(buf):
            self.assertEqual(TR.main(), 0)
        with open(os.path.join(self.out, 'MANIFEST.json'), encoding='utf-8') as f:
            man = json.load(f)
        self.assertEqual(sorted(man['sha256']), ['REPORT.md', 'attempts.csv', 'attempts_P1.csv', 'attempts_P2.csv',
                                                 'summary.json', 'summary.txt'])
        self.assertEqual(H.read_bytes(os.path.join(self.out, 'attempts_P1.csv')), H.read_bytes(first))
        self.assertEqual(H.read_bytes(os.path.join(self.out, 'attempts_P2.csv')), H.read_bytes(csv2))
        self.assertEqual(man['trials'], 7)
        pooled = M.load_attempts(os.path.join(self.out, 'attempts.csv'))
        self.assertEqual([r['participant'] for r in pooled], ['P1'] * 6 + ['P2'] * 3)   # unlabelled rows kept too
        with open(os.path.join(self.out, 'summary.txt'), encoding='utf-8') as f:
            summary = f.read()
        self.assertIn('By enrolled participant', summary)
        self.assertIn('Accepted per trial label, by enrolled participant', summary)
        with open(os.path.join(self.out, 'REPORT.md'), encoding='utf-8') as f:
            self.assertIn('enrolled participants (one log each): P1, P2', f.read())

    def test_several_logs_need_distinct_codes(self):
        self.log()
        for bad in ([self.csv, self.csv], [f'P1={self.csv}', f'P1={self.csv}'], [f'P 1={self.csv}']):
            with self.assertRaises(ValueError):
                TR.parse_logs(bad)
        self.assertEqual(TR.parse_logs([self.csv]), [('', self.csv)])

    def test_a_log_without_labelled_trials_gives_no_folder(self):
        log = M.MetricsLogger(self.csv)
        log.log_result(result('accept'), H.fast_cfg(), matcher='sface', threshold=55.0)
        code, text = self.run_tool()
        self.assertEqual(code, 1)
        self.assertIn('No labelled trials', text)
        self.assertFalse(os.path.exists(self.out))


if __name__ == '__main__':
    unittest.main(verbosity=2)
