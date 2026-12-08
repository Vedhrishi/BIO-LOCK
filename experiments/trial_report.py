#!/usr/bin/env python3
"""Turn the live-trial log into a dated evidence folder.

    python experiments/trial_report.py [--csv logs/attempts.csv | --csv P1=log1.csv P2=log2.csv ...]
                                       [--out evidence/live_trials/<date>]
                                       [--participants N] [--camera "..."] [--place "..."] [--notes "..."]

The folder holds an untouched copy of the log, the summary tables (text and JSON), a report that states what
was tried and when, and a manifest with the SHA-256 of every file, so that a reader can check that the tables
come from that log and that the log was not altered afterwards.

Nothing is filled in or estimated: the report contains what the log contains. Where the log falls short of the
plan in docs/TESTING_GUIDE.md, section 4 (fewer than 30 trials of a kind, one day only, no attack trials), the report
says so in its first section.
"""
import io
import os
import csv
import sys
import json
import shutil
import hashlib
import argparse
import datetime
import platform
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import summarize_live_logs as SL                    # noqa: E402
from biolock import __version__                     # noqa: E402
from biolock import metrics as M                    # noqa: E402
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import freeze_protocol as FP                        # noqa: E402

PROTOCOL_ROOT = ROOT    # where protocol/FREEZE.json is looked for (the tests point it elsewhere)

MIN_TRIALS = 30         # per kind of trial, docs/TESTING_GUIDE.md section 4


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def shortfalls(trials, participants):
    """What the log lacks compared with the plan, as sentences."""
    out = []
    counts = {k: sum(1 for r in trials if r['trial_label'] == k) for k in M.TRIAL_LABELS}
    for k in M.TRIAL_LABELS:
        if counts[k] == 0:
            out.append(f'No `{k}` trials were recorded: nothing can be said about that case.')
        elif counts[k] < MIN_TRIALS:
            out.append(f'Only {counts[k]} `{k}` trials (the plan asks for at least {MIN_TRIALS}): the interval '
                       f'around that rate is wide.')
    days = sorted({r.get('timestamp', '')[:10] for r in trials if r.get('timestamp')})
    if len(days) < 2:
        out.append('All trials were made on one day; the plan asks for at least two.')
    if participants is None:
        out.append('The number of participants was not given (--participants); the log does not record it.')
    elif participants < 4:
        out.append(f'{participants} participant(s): rates from so few people do not describe users in general.')
    versions = sorted({r.get('app_version', '') for r in trials})
    if len(versions) > 1:
        out.append(f'The trials were made with several application versions ({", ".join(versions)}).')
    return out, counts, days


def parse_logs(items):
    """[(code, path)] from the --csv values: a bare path (one log, no code) or CODE=path per participant."""
    logs = []
    for item in items:
        code, sep, path = item.partition('=')
        if not sep or (len(code) == 2 and code[1] == ':' and code[0].isalpha()):   # a bare path (or a drive)
            code, path = '', item
        if code and not code.replace('-', '').replace('_', '').isalnum():
            raise ValueError(f'Participant code "{code}": use letters, digits, - or _ only.')
        if not os.path.isfile(path):
            raise ValueError(f'No log at {path}.')
        logs.append((code, path))
    codes = [c for c, _p in logs]
    if len(logs) > 1 and (not all(codes) or len(set(codes)) != len(codes)):
        raise ValueError('With several logs, give each one a different code: --csv P1=path P2=path ...')
    return logs


def write_pooled(path, logs):
    """All rows of the logs, in the given order, with a first column `participant` = the code of the log."""
    fields, rows = ['participant'], []
    for code, p in logs:
        for r in M.load_attempts(p):
            fields += [k for k in r if k not in fields]
            rows.append(dict(r, participant=code))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, restval='')
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--csv', nargs='+', default=[os.path.join(ROOT, 'logs', 'attempts.csv')],
                    help='the log; or one log per enrolled participant as CODE=path (e.g. P1=E:/logs/attempts.csv)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--participants', type=int, default=None, help='people who took part (enrolled and others)')
    ap.add_argument('--camera', default='', help='camera model')
    ap.add_argument('--place', default='', help='room and lighting')
    ap.add_argument('--notes', default='', help='anything else a reader should know')
    a = ap.parse_args()

    try:
        logs = parse_logs(a.csv)
    except ValueError as e:
        print(e)
        return 1
    rows = []
    for code, path in logs:
        rows += [dict(r, participant=code) if code else r for r in M.load_attempts(path)]
    trials = [r for r in rows if r.get('trial_label') in M.TRIAL_LABELS and r.get('mode') != 'enrol']
    if not trials:
        print(f'No labelled trials in {", ".join(p for _c, p in logs)}. Do the trials of docs/TESTING_GUIDE.md '
              'first (Testing mode on).')
        return 1
    now = datetime.datetime.now()
    out = a.out or os.path.join(ROOT, 'evidence', 'live_trials', now.strftime('%Y-%m-%d_%H%M'))
    if os.path.exists(out) and os.listdir(out):
        print(f'{out} already holds files. An evidence folder is never overwritten: choose another --out.')
        return 1
    os.makedirs(out, exist_ok=True)

    log_copy = os.path.join(out, 'attempts.csv')
    originals = []
    if len(logs) == 1 and not logs[0][0]:
        shutil.copyfile(logs[0][1], log_copy)
    else:
        for code, path in logs:                     # each log untouched, then the pooled log
            name = f'attempts_{code}.csv'
            shutil.copyfile(path, os.path.join(out, name))
            originals.append(name)
        write_pooled(log_copy, logs)
    buf = io.StringIO()
    summary_json = os.path.join(out, 'summary.json')
    argv = sys.argv
    try:
        sys.argv = ['summarize_live_logs.py', '--csv', log_copy, '--json', summary_json]
        with redirect_stdout(buf):
            SL.main()
    finally:
        sys.argv = argv
    text = buf.getvalue().replace(log_copy, 'attempts.csv').replace(summary_json, 'summary.json')
    with open(os.path.join(out, 'summary.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)

    missing, counts, days = shortfalls(trials, a.participants)
    freeze = FP.load(PROTOCOL_ROOT)
    deviations = FP.check(PROTOCOL_ROOT, trials)
    if freeze is not None:
        before = [r for r in trials if r.get('timestamp', '') and r['timestamp'][:19] < freeze['frozen_at'][:19]]
        if before:
            deviations.insert(0, f'{len(before)} logged attempt(s) were made before the protocol was frozen '
                                 f'({freeze["frozen_at"][:16]}): they are not part of the pre-registered study.')
    stamps = sorted(r['timestamp'] for r in trials if r.get('timestamp'))
    versions = sorted({r.get('app_version', '') for r in trials})
    matchers = sorted({r.get('matcher', '') or 'lbph' for r in trials})
    cameras = sorted({r.get('camera', '') for r in trials if r.get('camera')})
    lines = [
        '# Live trials: report', '',
        f'Generated {now.isoformat(timespec="minutes")} by `experiments/trial_report.py` from `attempts.csv` in this '
        'folder. Every figure below is computed from that file; `MANIFEST.json` holds its SHA-256.', '',
        '**These are new experiments.** They were carried out on the dates in the log, with the application version '
        'named below. They are not the evaluation described in the manuscript as submitted and must not be presented '
        'as such.', '',
        '## 1. What was done', '',
        f'- Trials: {len(trials)} labelled attempts, {stamps[0] if stamps else "?"} to {stamps[-1] if stamps else "?"} '
        f'({len(days)} day(s): {", ".join(days)}).',
        '- By kind: ' + ', '.join(f'{k} {counts[k]}' for k in M.TRIAL_LABELS) + '.',
        f'- Application version(s): {", ".join(versions) or "?"}; matcher: {", ".join(matchers)}.',
        f'- Participants: {a.participants if a.participants is not None else "not stated"}'
        + (f'; enrolled participants (one log each): {", ".join(c for c, _p in logs)}.' if originals else '.'),
        f'- Camera: {a.camera or "; ".join(cameras) or "not stated"}.',
        f'- Place and lighting: {a.place or "not stated"}.']
    if a.notes:
        lines.append(f'- Notes: {a.notes}')
    lines += ['', '## 2. Pre-registered protocol', '']
    if freeze is None:
        lines.append('- **No protocol was frozen** (`protocol/FREEZE.json` is missing). Nothing shows that the '
                     'settings and the analysis were fixed before these trials; report them as exploratory.')
    else:
        lines.append(f"- Frozen {freeze['frozen_at']} at commit `{freeze['git_commit']}` "
                     f"(`{freeze['protocol']}`, application {freeze['app_version']}).")
        lines += [f'- **Deviation:** {d}' for d in deviations] or [
            '- No deviation: the code, the models, the settings and the analysis are those of the freeze, and every '
            'attempt was made after it with the frozen version and settings.']
    lines += ['', '## 3. Limits of this data', '']
    lines += [f'- {m}' for m in missing] or ['- The log meets the minimum numbers of the plan.']
    lines += ['- Rates are given with 95 % Wilson intervals; with 30 trials, 0 errors still allows a true rate of '
              'about 11 %.',
              '', '## 4. Tables', '', '```', text.rstrip(), '```', '',
              '## 5. Files', '',
              *(['- `attempts.csv`: the log as written by the application, one row per attempt, unedited.']
                if not originals else
                [f'- `attempts_<code>.csv` ({", ".join(originals)}): the log of each enrolled participant\'s '
                 'drive as written by the application, one row per attempt, unedited.',
                 '- `attempts.csv`: the rows of those logs one after the other, with a first column `participant` '
                 'added; the tables are computed from it.']),
              '- `summary.txt`, `summary.json`: the tables above.',
              '- `MANIFEST.json`: SHA-256 of each file, the tool version and the machine.',
              '- Keep the signed consent forms and the session sheet (`docs/SESSION_SHEET.md`) with this folder; '
              'they are not generated.', '']
    with open(os.path.join(out, 'REPORT.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines))

    names = originals + ['attempts.csv', 'summary.txt', 'summary.json', 'REPORT.md']
    manifest = {'generated': now.isoformat(timespec='seconds'), 'tool': 'experiments/trial_report.py',
                'biolock_version': __version__, 'python': sys.version.split()[0], 'platform': platform.platform(),
                'source_logs': {code or 'log': os.path.abspath(p) for code, p in logs}, 'trials': len(trials), 'by_label': counts, 'days': days,
                'first_trial': stamps[0] if stamps else None, 'last_trial': stamps[-1] if stamps else None,
                'participants': a.participants, 'camera': a.camera, 'place': a.place, 'notes': a.notes,
                'shortfalls': missing,
                'protocol_freeze': None if freeze is None else {k: freeze[k] for k in ('frozen_at', 'git_commit',
                                                                                     'app_version')},
                'protocol_deviations': deviations,
                'sha256': {n: sha256(os.path.join(out, n)) for n in names}}
    with open(os.path.join(out, 'MANIFEST.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(manifest, f, indent=1)
    print(f'{len(trials)} trials written to {out}')
    if freeze is None:
        print('  note: no protocol was frozen before these trials')
    for d in deviations or []:
        print('  deviation: ' + d)
    for m in missing:
        print('  note: ' + m)
    return 0


if __name__ == '__main__':
    sys.exit(main())
