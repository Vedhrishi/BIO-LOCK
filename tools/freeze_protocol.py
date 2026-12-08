#!/usr/bin/env python3
"""Freeze the study protocol before any live trial is run.

    python tools/freeze_protocol.py            # writes protocol/FREEZE.json; then commit and push it

The file records, at one moment and before data exist, everything that decides the outcome of the live trials:
the protocol text, the application's settings, the code that makes the decision, the model files, and the code
that computes the results, each by its SHA-256, together with the git commit. Once it is committed and pushed,
the public commit date shows that these were fixed before the trials, and `check()` shows afterwards whether
anything was changed. `experiments/trial_report.py` runs that check and prints every deviation in its report.

It refuses to run on a working tree with uncommitted changes (the frozen state must be a commit that others can
check out) and never replaces an existing freeze: a changed protocol is a new freeze, and the report says so.
"""
import os
import sys
import json
import hashlib
import argparse
import datetime
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

FREEZE = os.path.join('protocol', 'FREEZE.json')
PROTOCOL = os.path.join('docs', 'STUDY_PROTOCOL.md')
# what decides an attempt, and what turns the log into numbers
FROZEN_DIRS = ('biolock', os.path.join('biolock', 'models'))
FROZEN_FILES = (PROTOCOL, 'main.py', os.path.join('experiments', 'summarize_live_logs.py'),
                os.path.join('experiments', 'trial_report.py'))
FROZEN_EXT = ('.py', '.onnx')
# settings that the attempt log records per row; a row with other values was not made under the protocol
LOGGED_SETTINGS = {'matcher': 'matcher', 'match_frames_cfg': 'match_frames', 'motion_thresh': 'motion_thresh',
                   'enrol_frames': 'enrol_frames'}


TEXT = ('.py', '.md')    # hashed with CRLF read as LF: git checks them out either way (.gitattributes text=auto)


def sha256(path):
    if path.lower().endswith(TEXT):
        with open(path, 'rb') as f:
            return hashlib.sha256(f.read().replace(b'\r\n', b'\n')).hexdigest()
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def frozen_files(root=ROOT):
    out = set(f for f in FROZEN_FILES if os.path.isfile(os.path.join(root, f)))
    for d in FROZEN_DIRS:
        full = os.path.join(root, d)
        if os.path.isdir(full):
            out.update(os.path.join(d, n) for n in os.listdir(full)
                       if n.endswith(FROZEN_EXT) and os.path.isfile(os.path.join(full, n)))
    return sorted(p.replace(os.sep, '/') for p in out)


def hashes(root=ROOT):
    return {p: sha256(os.path.join(root, *p.split('/'))) for p in frozen_files(root)}


def settings():
    from biolock.config import load_config
    cfg = load_config(path='', use_env=False)
    return {k: cfg[k] for k in sorted(cfg)}


def git(root, *args):
    try:
        return subprocess.run(['git', *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load(root=ROOT):
    try:
        with open(os.path.join(root, FREEZE), encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def check(root=ROOT, rows=()):
    """Deviations from the freeze, as sentences: changed or missing files, other settings, and log rows made
    with an application version or settings other than the frozen ones. [] means none; None means no freeze."""
    fz = load(root)
    if fz is None:
        return None
    out = []
    now = hashes(root)
    for p, h in fz['sha256'].items():
        if p not in now:
            out.append(f'`{p}` was frozen but is missing now.')
        elif now[p] != h:
            out.append(f'`{p}` has changed since the freeze.')
    out += [f'`{p}` was added after the freeze.' for p in sorted(set(now) - set(fz['sha256']))]
    cur = settings()
    out += [f'Setting `{k}` is {cur.get(k)!r} now, {v!r} in the freeze.' for k, v in fz['settings'].items()
            if cur.get(k) != v]
    versions = sorted({r.get('app_version', '') for r in rows} - {fz['app_version']})
    if versions:
        n = sum(1 for r in rows if r.get('app_version', '') in versions)
        out.append(f'{n} logged attempt(s) were made with application version {", ".join(versions)}, not the frozen '
                   f'{fz["app_version"]}.')
    for col, key in LOGGED_SETTINGS.items():
        want = fz['settings'][key]
        bad = []
        for r in rows:
            v = r.get(col, '')
            if v == '':
                continue
            try:
                same = float(v) == float(want)
            except (TypeError, ValueError):
                same = str(v) == str(want)
            if not same:
                bad.append(v)
        if bad:
            out.append(f'{len(bad)} logged attempt(s) ran with `{key}` = {", ".join(sorted(set(bad)))}, the protocol '
                       f'fixes {want!r} (a config.json next to the program changes it).')
    thr = fz['settings']['sface_min_conf'] if fz['settings']['matcher'] == 'sface' else fz['settings']['min_conf']
    off = [r.get('min_conf') for r in rows if r.get('min_conf') not in ('', None)
           and abs(float(r['min_conf']) - float(thr)) > 1e-9]
    if off:
        out.append(f'{len(off)} logged attempt(s) were decided at threshold {", ".join(sorted(set(off)))}, the '
                   f'protocol fixes {thr:g}.')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--root', default=ROOT, help=argparse.SUPPRESS)
    ap.add_argument('--allow-dirty', action='store_true', help=argparse.SUPPRESS)      # tests only
    a = ap.parse_args(argv)
    path = os.path.join(a.root, FREEZE)
    if os.path.exists(path):
        print(f'{FREEZE} exists already. A freeze is never replaced; if the protocol had to change, keep the old '
              'freeze in the history, delete the file in a separate commit that says why, and freeze again.')
        return 1
    if not os.path.isfile(os.path.join(a.root, PROTOCOL)):
        print(f'{PROTOCOL} is missing: there is nothing to freeze.')
        return 1
    dirty = git(a.root, 'status', '--porcelain', '--untracked-files=no')
    if dirty and not a.allow_dirty:
        print('The working tree has uncommitted changes. Commit them first, so that the frozen state is a commit '
              'others can check out:\n' + dirty)
        return 1
    from biolock import __version__
    fz = {'frozen_at': datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
          'git_commit': git(a.root, 'rev-parse', 'HEAD'), 'app_version': __version__,
          'protocol': PROTOCOL.replace(os.sep, '/'), 'settings': settings(), 'sha256': hashes(a.root),
          'note': 'Commit and push this file before the first live trial. Its commit date is the proof that the '
                  'protocol, the settings and the analysis were fixed before the data existed.'}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(fz, f, indent=1)
    print(f'Wrote {FREEZE}: {len(fz["sha256"])} files, {len(fz["settings"])} settings, commit {fz["git_commit"]}.')
    print('Next: git add protocol/FREEZE.json && git commit -m "Freeze the study protocol" && git push')
    return 0


if __name__ == '__main__':
    sys.exit(main())
