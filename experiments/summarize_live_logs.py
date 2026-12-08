#!/usr/bin/env python3
"""Summarise the live trials recorded by the app in logs/attempts.csv.

How the log is produced: run the app, tick "Testing mode", set the trial label (genuine, impostor,
attack_photo, attack_phone, attack_replay) and the lighting / movement tags before each attempt, then
do the attempt. One row is written per attempt. See docs/TESTING_GUIDE.md for the protocol.

    python experiments/summarize_live_logs.py [--csv logs/attempts.csv] [--json out.json]
"""
import os
import sys
import json
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from biolock import metrics as M                    # noqa: E402


def pct(x):
    return '   -  ' if x != x else f'{100 * x:5.1f}%'


def ci(pair):
    lo, hi = pair
    return '      -      ' if lo != lo else f'[{100 * lo:4.1f}-{100 * hi:4.1f}%]'


def table(title, header, rows):
    print(f'\n{title}')
    if not rows:
        print('  (no rows)')
        return
    widths = [max(len(str(h)), max(len(str(r[i])) for r in rows)) for i, h in enumerate(header)]
    print('  ' + '  '.join(str(h).ljust(w) for h, w in zip(header, widths)))
    for r in rows:
        print('  ' + '  '.join(str(v).ljust(w) for v, w in zip(r, widths)))


def rate_rows(groups, key_names):
    out = []
    for g in groups:
        out.append([g[k] for k in key_names] + [g['n_genuine'], g['n_negative'], pct(g['FRR']), ci(g['FRR_ci']),
                                                pct(g['FAR']), ci(g['FAR_ci'])])
    return out


# thresholds tried in the sweep, per matcher (the scores of the two matchers are on different scales)
SWEEP = {'lbph': [20, 25, 30, 35, 40, 45, 50], 'sface': [40, 45, 50, 55, 60, 65, 70]}


SPOOF_T = 0.05          # the shipped antispoof_max


def spoof_rows(trials):
    """Per trial label: the recorded spoof probabilities."""
    out = []
    for label in M.TRIAL_LABELS:
        xs = sorted(M._floats([r for r in trials if r.get('trial_label') == label], 'spoof_score'))
        if xs:
            out.append({'trial_label': label, 'n': len(xs), 'median': xs[len(xs) // 2], 'max': xs[-1],
                        'flagged': sum(1 for x in xs if x >= SPOOF_T)})
    return out


def label_rows(trials, field):
    """Per value of `field` (participant, camera) and trial label: attempts and acceptances."""
    out = []
    for key in sorted({r.get(field, '') for r in trials}):
        for g in M.liveness_breakdown([r for r in trials if r.get(field, '') == key]):
            out.append({field: key or '-', 'trial_label': g['trial_label'], 'n': g['n'], 'accepted': g['accepted'],
                        'accept_rate': g['accept_rate'], 'accept_ci': g['accept_ci']})
    return out


def report(name, trials):
    """Print the tables for the trials of one matcher; returns them as a dict."""
    print(f'\n===== matcher: {name}  ({len(trials)} trials) =====')
    overall = M.compute_metrics(trials)
    table('Overall', ['genuine', 'non-genuine', 'FRR', '95% CI', 'FAR', '95% CI'], rate_rows([overall], []))

    live = M.liveness_breakdown(trials)
    table('Per trial label: where attempts stopped',
          ['label', 'n', 'passed liveness', 'stopped: presence', 'blink', 'head', 'rejected: match', 'key',
           'accepted', 'accept rate', '95% CI'],
          [[g['trial_label'], g['n'], g['liveness_pass'], g['stopped_presence'], g['stopped_blink'],
            g['stopped_head'], g['rejected_match'], g['rejected_key'], g['accepted'], pct(g['accept_rate']),
            ci(g['accept_ci'])] for g in live])

    cond = M.summarize_by(trials, ('lighting_condition', 'movement_condition'))
    table('By lighting / movement tag', ['lighting', 'movement', 'genuine', 'non-genuine', 'FRR', '95% CI', 'FAR',
                                         '95% CI'],
          rate_rows(cond, ['lighting_condition', 'movement_condition']))

    groups = {}
    for field, title in (('participant', 'enrolled participant'), ('camera', 'camera')):
        if len({r.get(field, '') for r in trials}) < 2:
            continue        # one value only: the overall tables already are this table
        g = M.summarize_by(trials, (field,))
        table(f'By {title}', [title, 'genuine', 'non-genuine', 'FRR', '95% CI', 'FAR', '95% CI'], rate_rows(g, [field]))
        acc = label_rows(trials, field)
        table(f'Accepted per trial label, by {title}', [title, 'label', 'n', 'accepted', 'accept rate', '95% CI'],
              [[x[field], x['trial_label'], x['n'], x['accepted'], pct(x['accept_rate']), ci(x['accept_ci'])]
               for x in acc])
        groups[field] = {'rates': g, 'per_label': acc}

    used = sorted({r['min_conf'] for r in trials if r.get('min_conf')})
    sweep = M.threshold_sweep(trials, SWEEP.get(name, SWEEP['lbph']))
    table(f'Other thresholds, recomputed from the logged median scores (app ran with {", ".join(used) or "?"})',
          ['threshold', 'FRR', 'FAR'], [[s['threshold'], pct(s['FRR']), pct(s['FAR'])] for s in sweep])

    cost = ['latency_ms', 'proc_ms', 'fps', 'cpu_percent', 'mem_mb']
    done = [r for r in trials if r.get('outcome') in ('accept', 'reject')]
    means = []
    for k in cost:
        xs = M._floats(done, k)
        means.append('-' if not xs else f'{sum(xs) / len(xs):.1f}')
    table(f'Cost of the {len(done)} attempts that reached a decision (means)',
          ['time to decision (ms)', 'processing per frame (ms)', 'frames/s', 'CPU % of one core', 'memory (MB)'],
          [means])

    faces = [sum(int(float(r.get(k) or 0)) for r in trials) for k in ('faces_0', 'faces_1', 'faces_multi')]
    table('Face detection passes over all trials', ['no face', 'one face', 'several faces'], [faces])

    spoof = spoof_rows(trials)
    if spoof:
        table('Passive anti-spoofing score of the attempts that reached the match (recorded; it only decides when '
              'antispoof is "enforce")',
              ['label', 'attempts with a score', 'median', 'highest', f'at or above {SPOOF_T:g}'],
              [[g['trial_label'], g['n'], f"{g['median']:.3f}", f"{g['max']:.3f}",
                f"{g['flagged']} ({pct(g['flagged'] / g['n'])})"] for g in spoof])
        print('  For genuine trials "at or above" is how many the check would have turned away; for attack trials, '
              'how many it would have caught.')

    return {'overall': overall, 'per_label': live, 'by_condition': cond, 'by_group': groups,
            'threshold_sweep': sweep, 'spoof_score': spoof}


def main():
    ap = argparse.ArgumentParser(description='Summarise logs/attempts.csv')
    ap.add_argument('--csv', default=os.path.join(ROOT, 'logs', 'attempts.csv'))
    ap.add_argument('--json', default=None, help='also write the summary to this file')
    a = ap.parse_args()

    rows = M.load_attempts(a.csv)
    trials = [r for r in rows if r.get('trial_label') in M.TRIAL_LABELS and r.get('mode') != 'enrol']
    if not trials:
        print(f'No labelled trials in {a.csv}.\nRun the app with Testing mode switched on, do some attempts, '
              'then run this again.')
        return 1

    by_matcher = {}
    for r in trials:
        name = r.get('matcher') or ('lbph' if str(r.get('app_version', '')).startswith('10.') else 'unknown')
        by_matcher.setdefault(name, []).append(r)
    print(f'{len(trials)} labelled trials in {a.csv}  ({len(rows) - len(trials)} other rows ignored)')
    if len(by_matcher) > 1:
        print('The log holds attempts decided by different matchers. Their scores are on different scales, so '
              'everything below is reported per matcher.')
    summary = {}
    for name in sorted(by_matcher):
        summary[name] = report(name, by_matcher[name])
    print('\nIntervals are Wilson 95% intervals. With 30 trials, 0 false accepts still allows a true rate of '
          'about 11%.')
    if a.json:
        with open(a.json, 'w', encoding='utf-8') as f:
            json.dump({'csv': a.csv, 'by_matcher': summary}, f, indent=1)
        print(f'Saved {a.json}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
