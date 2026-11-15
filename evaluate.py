#!/usr/bin/env python3
"""One command for every number in docs/RESULTS.md.

    python evaluate.py              run everything, then write docs/RESULTS.md   (1 to 2 hours on a laptop)
    python evaluate.py --report     only rebuild docs/RESULTS.md from the JSON files in results/
    python evaluate.py --steps tests,perf      run some of the steps
    python evaluate.py --quick      small subset of every step, to check that the machinery works
                                    (development halves only, goes to results/quick/, no report)

Steps, in this order:
    tests                 unit tests
    benchmark_dev         LBPH matcher on the development halves + its selection rules (experiments/benchmark.py)
    deep_dev              embedding matcher on the development halves + its threshold rule (benchmark_deep.py)
    calibration           liveness measures on the development halves, simulation (experiments/simulate.py)
    benchmark_test        LBPH matcher on the test halves with the shipped configuration
    deep_test             embedding matcher on the test halves with the shipped threshold
    simulation_test       simulated sessions on the test halves, shipped (embedding) matcher
    simulation_test_lbph  the same sessions with the LBPH matcher
    perf                  timing and memory on this machine, both matchers (experiments/perf.py)

The test halves are only touched if the shipped configuration equals what the selection rules give on
the development halves. If it does not, this script stops and says which value to change.
"""
import os
# The benchmarks run several worker processes; one BLAS thread each keeps the memory use bounded
# (with the default one thread per CPU OpenBLAS can fail to allocate its buffers).
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import re
import sys
import json
import time
import argparse
import datetime
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
STEPS = ('tests', 'benchmark_dev', 'deep_dev', 'calibration', 'benchmark_test', 'deep_test', 'pad',
         'simulation_test', 'simulation_test_lbph', 'perf')
FILES = {'tests': 'tests.json', 'benchmark_dev': 'benchmark_dev.json', 'deep_dev': 'benchmark_deep_dev.json',
         'calibration': 'liveness_calibration_dev.json', 'benchmark_test': 'benchmark_test.json',
         'deep_test': 'benchmark_deep_test.json', 'simulation_test': 'simulation_test.json',
         'simulation_test_lbph': 'simulation_test_lbph.json', 'perf': 'perf.json', 'pad': 'benchmark_pad.json'}


def load(out, step, quick=False):
    name = FILES[step]
    if quick and step in ('benchmark_dev', 'benchmark_test', 'simulation_test'):
        name = name.replace('.json', '_quick.json')
    try:
        with open(os.path.join(out, name), encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def run(step, cmd, out):
    log = os.path.join(out, step + '.log')
    print(f'[{time.strftime("%H:%M:%S")}] {step}: {" ".join(os.path.relpath(c, ROOT) if os.path.isabs(c) else c for c in cmd[1:])}',
          flush=True)
    t = time.time()
    with open(log, 'w', encoding='utf-8') as f:
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    print(f'           finished in {time.time() - t:.0f} s, exit code {p.returncode}, log {os.path.relpath(log, ROOT)}',
          flush=True)
    return p.returncode, time.time() - t, log


def current_version():
    with open(os.path.join(ROOT, 'biolock', '__init__.py'), encoding='utf-8') as f:
        m = re.search(r"__version__\s*=\s*'([^']+)'", f.read())
    return m.group(1) if m else None


def built_version(marker):
    """Version recorded by the last build: an exe of an older version is not timed as this one."""
    try:
        with open(marker, encoding='utf-8') as f:
            return json.load(f).get('version')
    except (OSError, ValueError):
        return None


def run_steps(steps, out, quick):
    q = ['--quick'] if quick else []
    exp = os.path.join(ROOT, 'experiments')
    for step in steps:
        if step == 'tests':
            code, secs, log = run(step, [PY, '-m', 'unittest', 'discover', '-s', 'tests', '-t', '.'], out)
            with open(log, encoding='utf-8') as f:
                text = f.read()
            m = re.search(r'Ran (\d+) tests? in ([\d.]+)s', text)
            skipped = re.search(r'skipped=(\d+)', text)
            with open(os.path.join(out, FILES[step]), 'w', encoding='utf-8') as f:
                json.dump({'ran': int(m.group(1)) if m else 0, 'ok': code == 0, 'seconds': round(secs, 1),
                           'skipped': int(skipped.group(1)) if skipped else 0, 'python': sys.version.split()[0]}, f)
            if code != 0:
                sys.exit('The unit tests fail. Fix them before measuring anything (see results/tests.log).')
        elif step == 'benchmark_dev':
            code, _s, _l = run(step, [PY, os.path.join(exp, 'benchmark.py'), '--split', 'dev', '--out', out] + q, out)
            sel = (load(out, step, quick) or {}).get('selection', {})
            if code != 0 or (not quick and not sel.get('shipped_matches_rules')):
                sys.exit('Stopped before the test halves: the shipped matcher configuration is not what the '
                         'selection rules give on the development halves.\n'
                         f"  weights   rule {sel.get('weights', {}).get('chosen_by_rule')}  shipped "
                         f"{sel.get('weights', {}).get('shipped')}\n"
                         f"  threshold rule {sel.get('threshold', {}).get('chosen_by_rule')}  shipped "
                         f"{sel.get('threshold', {}).get('shipped')}\n"
                         'Change biolock/config.py and run again.')
        elif step == 'deep_dev':
            code, _s, _l = run(step, [PY, os.path.join(exp, 'benchmark_deep.py'), '--split', 'dev', '--out', out], out)
            sel = (load(out, step) or {}).get('selection', {})
            if code != 0 or not sel.get('shipped_matches_rules'):
                sys.exit('Stopped before the test halves: the shipped threshold of the embedding matcher is not what '
                         f"its rule gives on the development halves (rule {sel.get('chosen_by_rule')}, shipped "
                         f"{sel.get('shipped')}). Change sface_min_conf in biolock/config.py and run again.")
        elif step == 'deep_test':
            if quick:
                continue
            code, _s, _l = run(step, [PY, os.path.join(exp, 'benchmark_deep.py'), '--split', 'test', '--out', out], out)
        elif step == 'pad':
            # needs the optional model file and a copy of CelebA-Spoof, which cannot be redistributed with the
            # project; without them the step is left out and an earlier result file, if any, is kept
            if quick:
                continue
            code, _s, _l = run(step, [PY, os.path.join(exp, 'benchmark_pad.py'), '--out', out], out)
            if code == 2:
                print('           (model or dataset not present: step left out)')
                code = 0
        elif step == 'simulation_test_lbph':
            split = 'dev' if quick else 'test'
            code, _s, _l = run(step, [PY, os.path.join(exp, 'simulate.py'), '--split', split, '--matcher', 'lbph',
                                      '--out', out] + q, out)
        elif step == 'calibration':
            code, _s, _l = run(step, [PY, os.path.join(exp, 'simulate.py'), '--calibrate', '--out', out] + q, out)
            cal = (load(out, step) or {}).get('calibration', {})
            if code != 0 or (not quick and not cal.get('shipped_matches_rules')):
                sys.exit('Stopped before the test halves: the shipped liveness thresholds are not what the '
                         f"selection rules give on the development halves.\n  rules   {cal.get('rules')}\n"
                         f"  shipped {cal.get('shipped')}\nChange biolock/config.py and run again.")
        elif step == 'benchmark_test':
            if quick:                   # a quick run never looks at the test halves
                continue
            code, _s, _l = run(step, [PY, os.path.join(exp, 'benchmark.py'), '--split', 'test', '--out', out], out)
        elif step == 'simulation_test':
            split = 'dev' if quick else 'test'
            code, _s, _l = run(step, [PY, os.path.join(exp, 'simulate.py'), '--split', split, '--matcher', 'sface',
                                      '--out', out] + q, out)
        elif step == 'perf':
            exe = os.path.join(ROOT, 'dist', 'BioLock.exe')
            marker = os.path.join(ROOT, 'dist', 'BUILD.json')        # written by build.py
            extra = ['--exe', exe] if os.path.isfile(exe) and built_version(marker) == current_version() else []
            code, _s, _l = run(step, [PY, os.path.join(exp, 'perf.py'), '--out', out] + extra, out)
        else:
            sys.exit(f'unknown step {step!r}')
        if code != 0:
            sys.exit(f'Step {step} failed, see {os.path.join(out, step + ".log")}')


# --------------------------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------------------------
def pc(x, d=1):
    return 'n/a' if x is None or x != x else f'{100 * x:.{d}f} %'


def ci(pair, d=1):
    return 'n/a' if not pair or pair[0] != pair[0] else f'{100 * pair[0]:.{d}f} to {100 * pair[1]:.{d}f} %'


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join('---' for _ in header) + '|']
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


SHORT = {'lfw': 'LFW', 'olivetti': 'Olivetti'}
TITLES = {'lfw': 'LFW (unconstrained)', 'olivetti': 'Olivetti / ORL (controlled)'}

DECISIONS = (('single', 'one photograph'), ('median3', 'median of 3 photographs'),
             ('median5', 'median of 5 photographs'))
GALLERIES = (('photos', 'K photographs'), ('live', 'emulated live enrolment'))


def matcher_rows(ds):
    rows = []
    for g, gname in GALLERIES:
        for d, dname in DECISIONS:
            m = ds['galleries'][g].get(d)
            if not m:
                continue
            a = m['at_threshold']
            rows.append([gname, dname, m['n_gen'], m['n_imp'], pc(m['eer']), f"{m['auc']:.3f}", pc(m['tar1']),
                         f"{pc(a['far'], 2)} ({ci(a['far_ci'], 2)})", f"{pc(a['frr'])} ({ci(a['frr_ci'])})"])
    return rows


def section_scope():
    return '\n'.join([
        '## 1. What these results cover', '',
        table(['Part of the system', 'Status', 'Source'], [
            ['Identity verification, embedding matcher (shipped since version 11)', 'measured',
             'two public face datasets, test halves, `experiments/benchmark_deep.py`'],
            ['Identity verification, LBPH matcher (version 10, still selectable)', 'measured',
             'the same datasets and halves, `experiments/benchmark.py`'],
            ['Session logic (presence, blink, head movement, match, identity binding)', 'simulated',
             'animated photographs, `experiments/simulate.py`'],
            ['Resistance to photographs / replay', 'simulated for photographs only',
             'animated photographs; a replay that shows the cues is not stopped'],
            ['Speed and memory', 'measured on one machine', '`experiments/perf.py`'],
            ['Software behaviour (lock-out, wipe, key check, drive rule)', 'unit tests', '`tests/`'],
            ['Real people, a real webcam, printed photos, phones, replayed video', '**not measured**',
             'needs the live trials in `docs/TESTING_GUIDE.md`']]), '',
        'A simulation is not a measurement of people. Section 6 says what the simulated sessions can and '
        'cannot show.'])


def section_protocol(bt):
    rows = []
    for name, ds in bt['datasets'].items():
        det = ds['detection']
        rows.append([ds['title'], ds['identities_in_half'], ds['photographs'], ds['k_enrol'], len(ds['seeds']),
                     pc(det['face_found']), det['several_faces'], pc(det['eyes_found_of_faces']),
                     f"{det['face_width_px_mean']:.0f} px"])
    return '\n'.join([
        '## 2. Protocol', '',
        '- Datasets: LFW (the 62 people with at least 20 photographs; unconstrained press photographs) and '
        'Olivetti / ORL (40 people, 10 photographs each, taken in one laboratory).',
        '- Identities are split by position in sorted order: even index = development half (parameters are '
        'chosen there), odd index = test half (reported here). Nothing was tuned on the test halves.',
        '- Each photograph is scaled so that the face is about 190 px wide and placed in a 640x480 frame. From '
        'there the application code runs unchanged: frame preparation, Haar face detection, eye detection, '
        'alignment, Tan-Triggs normalisation, LBPH (radius 5, 8 neighbours, 6x6 grid), threshold.',
        '- Per identity and seed, K random photographs enrol; the other photographs of that person are genuine '
        'probes (at most 30 for LFW, 5 for Olivetti); 150 (LFW) or 120 (Olivetti) impostor probes are drawn '
        'uniformly over the other identities of the same half.',
        '- Two galleries: the K photographs alone, and an emulated live enrolment (each photograph plus '
        'jittered, noisy copies that go through detection again, about 90 samples, like the 100-frame '
        'enrolment of the app). The threshold was set for the second one.',
        '- "Median of m" means the median score of m different photographs of one person. It is not the same '
        'as the 15 consecutive camera frames the app uses, which are much more alike.',
        '- A photograph without a detected face is left out. If several faces are detected the one nearest the '
        'centre is used (the app itself refuses such frames).',
        '- Intervals in brackets are 95 % intervals from resampling the enrolled identities 2,000 times. Trials '
        'of one identity are correlated, so per-trial intervals would be too narrow.', '',
        'Test halves:', '',
        table(['Dataset', 'Identities', 'Photographs', 'K', 'Seeds', 'Face found', 'Several faces', 'Both eyes found',
               'Mean face width'], rows)])


def section_selection(bd, cal):
    s = bd['selection']
    c = s['calibration']
    w = s['weights']
    lines = ['## 3. Parameters chosen on the development halves', '',
             'Rules were fixed before the test halves were run (they are written at the top of '
             '`experiments/benchmark.py` and `experiments/simulate.py`).', '',
             '**Score calibration** (maps each raw measure to 0-100; pooled 1st / 99th percentiles):', '',
             table(['Constant', 'Shipped', 'Re-derived through the app code'],
                   [[k, c['shipped'][k], f"{c['derived_through_engine'][k]:.3f}"] for k in c['shipped']]), '',
             '**Fusion weights** (LBPH, histogram, template). Rule: lowest mean equal-error rate over the two '
             'development sets on a 0.05 grid.', '',
             table(['Weights', 'Mean EER'] + [f'EER {SHORT.get(n, n)}' for n in w['datasets']],
                   [[f"{tuple(r['weights'])}", pc(r['mean_eer'], 2)] + [pc(e) for e in r['eer']] for r in w['top'][:5]]
                   + [[f"{tuple(w[k]['weights'])} {label}", pc(w[k]['mean_eer'], 2)] + [pc(e) for e in w[k]['eer']]
                      for k, label in (('paper', '(manuscript)'), ('v9', '(version 9)'))]), '']
    best = tuple(w['grid_minimum']['weights'])
    best_eer = w['grid_minimum']['mean_eer']
    if best == (1.0, 0.0, 0.0):
        worse = ' and '.join(f"{100 * (w[k]['mean_eer'] - best_eer):.1f} percentage points higher for the weights of "
                             f"{label}" for k, label in (('paper', 'the manuscript'), ('v9', 'version 9')))
        lines.append(f'The grid minimum is LBPH alone: no mix with the histogram or template score has a lower mean '
                     f'equal-error rate. The mean rate is {worse}. Shipped: (1, 0, 0).')
        per = w.get('per_dataset_minimum') or {}
        if per:
            lines.append('Each development set on its own: ' + '; '.join(
                f"{SHORT.get(n, n)}: best grid point {tuple(v['weights'])} with EER {pc(v['eer'], 2)}, LBPH alone "
                f"{pc(v['lbph_alone_eer'], 2)}" for n, v in per.items()) + '.')
    else:
        d = w['lbph_minus_minimum']
        lines.append(f"The grid minimum is {best}; LBPH alone is {100 * d['mean_eer_difference']:+.2f} percentage "
                     f"points away (95 % interval {100 * d['ci95'][0]:+.2f} to {100 * d['ci95'][1]:+.2f}). "
                     f"Chosen by the rule: {tuple(w['chosen_by_rule'])}.")
    t = s['threshold']
    lines += ['', '**Threshold.** Rule: the smallest whole number T such that at most 1 % of single-photograph '
                  'impostor probes score T or more, emulated live enrolment, on each development set.', '',
              table(['Development set', 'Impostor probes', 'Score exceeded by 1 %', 'T', 'FAR at T', 'FRR at T'],
                    [[SHORT.get(n, n), v['impostor_probes'], f"{v['score_with_1pct_far']:.2f}", v['threshold'],
                      pc(v['far_at_threshold'], 2), pc(v['frr_at_threshold'])] for n, v in t['per_dataset'].items()]),
              '', f"Shipped: T = {t['shipped']:g} (the larger of the two), which is an LBPH chi-square distance of "
                  f"{t['lbph_distance_at_threshold']:.1f}."]
    if cal:
        k = cal['calibration']
        pr, bl = k['presence'], k['blink']
        order = (('static_n2', 'motionless photograph, sensor noise 2'), ('static_n5', 'motionless photograph, noise 5'),
                 ('static_n8', 'motionless photograph, noise 8'), ('still_person', 'sway of 1.5 px'),
                 ('sway_5', 'sway of 5 px'), ('sway_10', 'sway of 10 px'), ('sway_20', 'sway of 20 px'),
                 ('shaken', 'trembling photograph'))
        lines += ['', '**Liveness thresholds (simulation).** These three values were set from animated photographs '
                      f"of the development halves ({sum(k['photos'].values())} photographs). They are starting "
                      'values: only live trials can confirm them.', '',
                  'Presence measure (mean absolute frame difference inside the face box on 8x8 block-averaged '
                  'pixels, mean of 20 frames):', '',
                  table(['Input', 'n', '1st pct', 'median', '99th pct'],
                        [[label, pr[key]['n'], f"{pr[key]['pct'][0]:.4f}", f"{pr[key]['pct'][2]:.4f}",
                          f"{pr[key]['pct'][4]:.4f}"] for key, label in order if key in pr]), '',
                  f"Rule: geometric mean of the 99th percentile for a motionless photograph with noise 5 "
                  f"({pr['rule']['static_n5_p99']:.4f}) and the 1st percentile for a 10 px sway "
                  f"({pr['rule']['sway_10_p1']:.4f}) = {pr['rule']['geometric_mean']:.4f}. "
                  f"Shipped `motion_thresh` = {k['shipped']['motion_thresh']}.", '',
                  'Blink evidence at the moment the eye detector loses the eyes (change in the eye band, change in '
                  'the rest of the face, their ratio; medians and 99th percentiles):', '',
                  table(['Event', 'Events', 'Eye band: median', '99th pct', 'Ratio: median', '99th pct',
                         'Counted as a blink by the shipped rule'],
                        [[label, bl[key]['events'], f"{bl[key]['eye_pct'][2]:.4f}", f"{bl[key]['eye_pct'][4]:.4f}",
                          f"{bl[key]['ratio_pct'][2]:.2f}", f"{bl[key]['ratio_pct'][4]:.2f}",
                          '%d of %d' % tuple(bl[key]['pass_shipped_rule_count'])]
                         for key, label in (('blink', 'simulated blink (eyes painted over)'),
                                            ('shaken_dropouts', 'trembling photograph'),
                                            ('noise_dropouts', 'motionless photograph, noise 5')) if bl[key]['events']]),
                  '', f"Rules: `blink_local_ratio` = 99th percentile of the ratio for a trembling photograph "
                      f"({bl['rule']['shaken_ratio_p99']:.2f}) rounded up to 0.5 = {k['shipped']['blink_local_ratio']}; "
                      f"`blink_min_change` = 99th percentile of the eye-band change from noise alone "
                      f"({bl['rule']['noise_eye_change_p99']:.4f}) rounded up = {k['shipped']['blink_min_change']}."]
    return '\n'.join(lines)


def rate(a, kind, d=2):
    """'x % (interval)', or '0 of n (95 % upper bound)' when nothing happened (a resampled interval is then 0-0)."""
    k, n = (a['false_accepts'], a['impostor_trials']) if kind == 'far' else (a['false_rejects'], a['genuine_trials'])
    if k == 0 and f'{kind}_wilson' in a:
        return f"0 of {n:,} (95 % upper bound {pc(a[f'{kind}_wilson'][1], d)})"
    return f"{pc(a[kind], d)} ({ci(a[f'{kind}_ci'], d)})"


def section_deep(dt, dd, bt=None):
    T = dt['meta']['threshold']
    lines = ['## 4. Identity verification on the test halves: embedding matcher (shipped)', '',
             'Since version 11 the face match is made with a face-embedding network. The Haar detection used by the '
             'liveness steps is unchanged. For the match, YuNet (OpenCV Zoo, `face_detection_yunet_2023mar.onnx`) '
             'finds five landmarks inside the Haar face box, the face is aligned to 112x112 pixels, and SFace '
             '(`face_recognition_sface_2021dec.onnx`) turns it into 128 numbers. The score is 100 x the cosine '
             'similarity to the centroid of the enrolled embeddings; a decision needs the median of the match frames '
             f'to reach T = {T:g}. Both networks run in OpenCV and are used as published (Apache 2.0).', '',
             '**Nothing was trained for this project.** The networks were trained by their authors on other data. LFW '
             'is a common test set for such networks, so these numbers check the shipped pipeline (detection, '
             'alignment, centroid, threshold) on these datasets; they are not evidence of how the network '
             'generalises, and they do not measure liveness.', '',
             'Protocol as in section 2 (same identities, halves and seeds; the gallery is the K enrolment photographs, '
             'whose embeddings are averaged). A photograph counts as usable when Haar finds a face and YuNet its '
             'landmarks.']
    if dd and 'selection' in dd:
        lines += ['', '**Threshold rule** (development halves, fixed before the test halves were run): the smallest '
                      'whole number T such that at most 0.1 % of single-photograph impostor probes score T or more, on '
                      'each development set; the larger of the two is used.', '',
                  table(['Development set', 'Impostor probes', 'Score exceeded by 0.1 %', 'Rule T'],
                        [[SHORT.get(n, n), v['rule']['impostor_probes'], f"{v['rule']['score_exceeded_by_0.1pct']:.2f}",
                          v['rule']['threshold']] for n, v in dd['datasets'].items()]), '',
                  f"Rule: T = {dd['selection']['chosen_by_rule']}; shipped `sface_min_conf` = "
                  f"{dd['selection']['shipped']:g}."]
    rows = []
    for name in ORDER:
        ds = dt['datasets'].get(name)
        if not ds:
            continue
        for key, label in (('single', 'one photograph'), ('median5', 'median of 5 photographs')):
            m = ds.get(key)
            if not m:
                continue
            a = m['at_threshold']
            rows.append([ds['title'], label, pc(ds['landmarks_found']), m['n_gen'], m['n_imp'], pc(m['eer'], 2),
                         f"{m['auc']:.4f}", pc(m['tar1']), rate(a, 'far'), rate(a, 'frr', 1)])
    lines += ['', f'Test halves, at T = {T:g} (95 % intervals from resampling the enrolled identities; when nothing '
                  'happened, the Wilson upper bound over all trials is given instead):', '',
              table(['Dataset', 'Decision on', 'Usable photographs', 'Genuine', 'Impostor', 'EER', 'AUC',
                     'TAR at 1 % FAR', f'FAR at T={T:g}', f'FRR at T={T:g}'], rows)]
    if dd:
        rows = []
        for name in ORDER:
            t, d = dt['datasets'].get(name), dd['datasets'].get(name)
            if not t or not d:
                continue
            rows.append([t['title'], pc(d['single']['eer'], 2), pc(t['single']['eer'], 2),
                         pc(d['single']['at_threshold']['far'], 2), pc(t['single']['at_threshold']['far'], 2),
                         pc(d['single']['at_threshold']['frr']), pc(t['single']['at_threshold']['frr'])])
        lines += ['', 'Development versus test (one photograph per decision):', '',
                  table(['Dataset', 'EER dev', 'EER test', 'FAR dev', 'FAR test', 'FRR dev', 'FRR test'], rows)]
    if bt:
        rows = []
        for name in ORDER:
            t, l = dt['datasets'].get(name), bt['datasets'].get(name)
            if not t or not l:
                continue
            ls = l['galleries']['photos']['single']
            rows.append([t['title'], pc(ls['eer']), pc(t['single']['eer'], 2), f"{ls['auc']:.3f}",
                         f"{t['single']['auc']:.4f}", pc(ls['tar1']), pc(t['single']['tar1'])])
        lines += ['', '**Both matchers on the same test halves** (gallery of K photographs, one photograph per '
                      'decision; the usable photographs differ slightly because the two front ends differ):', '',
                  table(['Dataset', 'EER LBPH (v10)', 'EER embedding (v11)', 'AUC LBPH', 'AUC embedding',
                         'TAR at 1 % FAR LBPH', 'TAR at 1 % FAR embedding'], rows)]
    return '\n'.join(lines)


def section_matcher(bt, bd):
    T = bt['meta']['config']['min_conf']
    lines = ['## 5. Identity verification on the test halves: LBPH matcher (version 10)', '',
             'Version 10 matched with LBPH, as described in the manuscript. It is still in the code '
             "(`matcher = 'lbph'`) and opens drives enrolled by version 10. Results with its own parameters and "
             'threshold:', '',
             f"Shipped configuration: LBPH radius {bt['meta']['config']['lbph_radius']}, "
             f"{bt['meta']['config']['lbph_neighbors']} neighbours, grid {bt['meta']['config']['lbph_grid']}x"
             f"{bt['meta']['config']['lbph_grid']}, weights ({bt['meta']['config']['w_lbph']:g}, "
             f"{bt['meta']['config']['w_hist']:g}, {bt['meta']['config']['w_template']:g}), threshold T = {T:g}. "
             'FAR = impostor probes accepted, FRR = genuine probes rejected, both at T. EER, AUC and TAR at 1 % '
             'FAR describe the score itself, independent of T (mean over the seeds).']
    for name, ds in bt['datasets'].items():
        lines += ['', f"**{ds['title']}** ({ds['identities']} enrolled identities, {ds['models']} enrolments over "
                      f"{len(ds['seeds'])} seeds)", '',
                  table(['Gallery', 'Decision on', 'Genuine', 'Impostor', 'EER', 'AUC', 'TAR at 1 % FAR',
                         f'FAR at T={T:g}', f'FRR at T={T:g}'], matcher_rows(ds))]
    rows = []
    for name, ds in bt['datasets'].items():
        dv = bd['datasets'].get(name) if bd else None
        for g, gname in GALLERIES:
            t, d = ds['galleries'][g]['single'], (dv['galleries'][g]['single'] if dv else None)
            rows.append([ds['title'], gname, pc(d['eer']) if d else 'n/a', pc(t['eer']),
                         pc(d['at_threshold']['far'], 2) if d else 'n/a', pc(t['at_threshold']['far'], 2),
                         pc(d['at_threshold']['frr']) if d else 'n/a', pc(t['at_threshold']['frr'])])
    lines += ['', 'Development versus test (one photograph per decision). The threshold was chosen on the '
                  'development halves, so the test columns are the honest ones:', '',
              table(['Dataset', 'Gallery', 'EER dev', 'EER test', 'FAR dev', 'FAR test', 'FRR dev', 'FRR test'], rows)]

    names = list(bt['datasets'])
    keys = list(bt['datasets'][names[0]]['weightings'])
    rows = []
    for k in keys:
        row = [k]
        for n in names:
            m = bt['datasets'][n]['weightings'][k]
            row += [pc(m['eer']), pc(m['at_threshold']['far'], 2), pc(m['at_threshold']['frr'])]
        rows.append(row)
    for k in bt['datasets'][names[0]]['components']:
        row = [f'{k} alone']
        for n in names:
            row += [pc(bt['datasets'][n]['components'][k]['eer']), '', '']
        rows.append(row)
    head = ['Score']
    for n in names:
        head += [f'EER {SHORT.get(n, n)}', 'FAR at T', 'FRR at T']
    lines += ['', '**Does fusing three scores help?** One photograph per decision, K-photograph gallery, test '
                  'halves. The threshold T belongs to the shipped weights; the other rows show what the same T '
                  'would do with other weights.', '', table(head, rows), '']
    lines.append(fusion_finding(bt))
    rows = []
    for n in names:
        ds = bt['datasets'][n]
        v9, new = ds['v9_baseline'], ds['galleries']['photos']
        rows.append([ds['title'], pc(v9['single']['eer']), pc(new['single']['eer']), pc(v9['single']['tar1']),
                     pc(new['single']['tar1']),
                     pc(v9['median5']['eer']) if 'median5' in v9 else 'n/a',
                     pc(new['median5']['eer']) if 'median5' in new else 'n/a'])
    lines += ['', '**Against the version 9 matcher** (box crop, double histogram equalisation and blur, LBPH radius '
                  '1, 8x8 grid) on the same detections, K-photograph gallery:', '',
              table(['Dataset', 'EER v9', 'EER v10', 'TAR at 1 % FAR v9', 'TAR at 1 % FAR v10', 'EER v9, median of 5',
                     'EER v10, median of 5'], rows)]
    return '\n'.join(lines)


SCENARIOS = (('genuine', 'enrolled person, all cues'), ('impostor', 'another person, all cues'),
             ('photo_static_noise2', 'motionless photograph of the enrolled person, noise 2'),
             ('photo_static_noise5', 'motionless photograph, noise 5'),
             ('photo_shaken', 'trembling photograph, moved when asked, no blink'),
             ('swap_bound', 'liveness by another face, then the enrolled face for the match'),
             ('swap_unbound', 'the same with identity binding switched off'))


def section_simulation(sim, sim_lbph=None):
    m = sim['meta']
    who = {'sface': 'embedding matcher (shipped)', 'lbph': 'LBPH matcher'}.get(m.get('matcher'), 'shipped matcher')
    lines = ['## 6. Simulated sessions on the test halves (SIMULATION, not live trials)', '',
             f"Main tables: the {who}, threshold {m.get('threshold', '?')}."
             + (' The same sessions with the LBPH matcher follow at the end of the section.' if sim_lbph else ''), '',
             'Photographs of the test halves are animated and fed frame by frame to the session code the app runs '
             f"behind the camera, with a clock that advances 1/{m['fps']:g} s per frame. Enrolment is the emulated "
             f"live enrolment of section 2. The simulated person sways {m['sway_px']:g} px during the presence step, "
             'blinks (the eye regions are painted over for 4 frames) when asked, moves left then right, then '
             'holds still. Time-outs and thresholds are the shipped ones.', '',
             '**What this can show:** whether the session logic stops inputs that lack a cue, what the matcher '
             'does at the end of a complete session, and that the steps are tied to one face.', '',
             '**What it cannot show:** how real faces, real blinks, a printed photograph, a phone screen or a '
             'camera behave. An animated photograph of the enrolled person that performs the cues is accepted '
             'like the person: for this pipeline it is the same input as a replayed video. The blink, motion '
             'and head-movement cues do not stop such a replay.']
    for name, ds in sim['datasets'].items():
        rows = []
        for key, label in SCENARIOS:
            s = ds['summary'].get(key)
            if not s:
                continue
            st = s['stopped_at']
            rows.append([label, s['n'], s['accepted'], f"{pc(s['accept_rate'])} ({ci(s['accept_ci'])})",
                         st.get('presence', 0), st.get('blink', 0), st.get('head', 0), st.get('match', 0)])
        lines += ['', f'**{TITLES.get(name, name)}**', '',
                  table(['Simulated input', 'Sessions', 'Accepted', 'Accept rate (95 % interval)', 'Stopped at presence',
                         'at blink', 'at head', 'Rejected at match'], rows)]
        g = ds['summary'].get('genuine')
        if g:
            lines += ['', f"Of the genuine sessions rejected at the match, {g['rejected_only_by_identity_binding']} had "
                          'a passing match-stage score and failed only the identity binding (the blink-stage frames '
                          'scored under the threshold).']
        tried = ds.get('photographs_tried_for_a_blinking_role') or {}
        if tried:
            total = sum(tried.values())
            lines += ['', f"A photograph can only play a blinking part if exactly one face is detected in it, the eye "
                          f"check sees its open eyes in at least 5 of 6 noisy frames, and it stops seeing them once "
                          f"they are painted over. Of {total} distinct photographs tried, {tried.get('usable', 0)} "
                          f"qualified; the others: "
                          + '; '.join(f'{v} {k}' for k, v in sorted(tried.items()) if k != 'usable') + '.']
        skipped = ds.get('sessions_not_run') or {}
        if skipped:
            labels = dict(SCENARIOS, photo_static='motionless photograph')
            lines += ['', 'Sessions that were planned but not run because a photograph did not qualify: '
                      + ', '.join(f'{v} x {labels.get(k, k)}' for k, v in sorted(skipped.items())) + '.']
    lines += ['', 'Intervals here are Wilson 95 % intervals over sessions. The genuine accept rate is mostly the '
                  'matcher on one unseen photograph per session (compare the FRR for "one photograph" in sections 4 '
                  'and 5); '
                  'it says nothing about how often a live person completes the blink step.', '',
              '"Open eyes not detected steadily" is a property of the Haar eye detector on these photographs (small '
              'or turned faces, glasses). It matters for live use: someone whose open eyes it does not see steadily '
              'cannot complete the blink step. How often that happens in front of a webcam has to be measured live.']
    if sim_lbph:
        rows = []
        for name in ORDER:
            ds = sim_lbph['datasets'].get(name)
            if not ds:
                continue
            for key, label in SCENARIOS:
                s = ds['summary'].get(key)
                if s:
                    rows.append([TITLES.get(name, name), label, s['n'], s['accepted'],
                                 f"{pc(s['accept_rate'])} ({ci(s['accept_ci'])})"])
        lines += ['', f"**The same sessions with the LBPH matcher** (threshold {sim_lbph['meta'].get('threshold', '?')}; "
                      'liveness steps identical, only the match differs):', '',
                  table(['Dataset', 'Simulated input', 'Sessions', 'Accepted', 'Accept rate (95 % interval)'], rows)]
    return '\n'.join(lines)


def section_pad(pad):
    m, sel, lf = pad['meta'], pad['selection'], pad['lfw_live']
    T = sel['threshold']
    app, box = pad['crops']['app_crop'], pad['crops']['dataset_box']

    def row(title, x):
        return [title, x['live'], x['attacks'], f"{x['auc']:.4f}", pc(x['eer'], 2),
                f"{pc(x['bpcer'], 2)} ({ci(x['bpcer_ci'], 2)})", f"{pc(x['apcer'], 2)} ({ci(x['apcer_ci'], 2)})"]

    lines = ['## 7. Passive anti-spoofing network (pretrained; photographs, not live trials)', '',
             'Since 11.0 the application can run a network on a few of the match frames that estimates whether the '
             'face in the picture is a reproduction (a print, a screen, a mask). The network is AENet (ResNet-18) '
             '**with the weights published by the authors of the CelebA-Spoof dataset**; it was converted to ONNX '
             'unchanged (`tools/convert_aenet.py`). **Nothing was trained for this project.** The model file is '
             'licensed by its authors for non-commercial research and education only.', '',
             f"**What was measured, and on what.** The authors trained the network on the training part of "
             f"CelebA-Spoof. Of the {m['labels_in_protocol']:,} images of that dataset's intra-dataset test protocol, "
             f"**{m['images_available']:,} images of {m['subjects']} subjects** were available here (the part of the "
             f"74-part archive that had been downloaded). The numbers below are for this subset; they are not the "
             f"dataset's benchmark figures. The subjects were split by position in sorted order into a development "
             f"half and a test half. Threshold rule (development half): {sel['rule']}; it gives **{T:g}**, the "
             f"shipped `antispoof_max`. \"Dataset box\" crops the face with the box distributed with the dataset; "
             f"\"application crop\" uses the box of the application's own detector, which is what the application "
             f"feeds the network.", '',
             table(['Crop, half', 'Live images', 'Attack images', 'AUC', 'EER',
                    f'Live rejected at {T:g}', f'Attacks accepted at {T:g}'],
                   [row('Dataset box, development', box['dev']), row('Dataset box, test', box['test']),
                    row('Application crop, development', app['dev']), row('Application crop, test', app['test'])]), '',
             f"The application's detector found no face in {app['test']['no_face']} of the {app['test']['images']} "
             f"test images; those are not in the table (the application does not match without a face).", '',
             'Attack images of the test half accepted, by type (application crop):', '',
             table(['Type', 'Images', 'Accepted'],
                   [[k, v['attacks'], f"{v['accepted']} ({pc(v['apcer'], 2)}, {ci(v['apcer_ci'], 2)})"]
                    for k, v in app['test_by_type'].items()]), '',
             f"**Live photographs from another source.** The {lf['scored']:,} photographs of the LFW test half (all "
             f"live, none of them from CelebA-Spoof) were scored the same way: **{pc(lf['bpcer'])} "
             f"({ci(lf['bpcer_ci'])}) were rejected at {T:g}**; the median spoof probability was "
             f"{lf['median_spoof_probability']:.3f} and the 90th percentile {lf['quantiles']['90']:.3f}.", '',
             '**What this means.** Inside the dataset it was trained on, the network separates live images from '
             'attacks well. On live photographs from elsewhere it rejects a large share, so its score does not '
             'transfer to other cameras and picture sources without re-calibration. For that reason the application '
             'ships with `antispoof` = `log`: the score is written to `logs/attempts.csv` (`spoof_score`) for every '
             'verification and **does not affect the decision**. Setting `enforce` makes a score of '
             f'{T:g} or more reject the attempt (not counted as a failed match). Whether the network helps at a '
             'webcam, and at which threshold, can only be found out with the live trials of '
             '`docs/TESTING_GUIDE.md`; no attack-detection rate is claimed for the application.']
    return '\n'.join(lines)


def section_perf(perf):
    mc = perf['machine']
    lines = ['## 8. Speed and memory', '',
             f"Machine: {mc.get('cpu', mc.get('processor', 'unknown CPU'))}, {mc['logical_cpus']} logical CPUs, "
             f"{mc.get('ram_gb', '?')} GB RAM, {mc['platform']}, Python {mc['python']}, OpenCV {mc['opencv']}. "
             'Frames are 640x480 with one drawn face about 270 px wide. Other machines will differ.']
    blocks = [('Embedding matcher (shipped)', perf['steps'], perf['sessions'])]
    if perf.get('steps_lbph'):
        blocks.append(('LBPH matcher (version 10)', perf['steps_lbph'], perf['sessions_lbph']))
    elif perf.get('matcher') == 'lbph':
        blocks = [('LBPH matcher', perf['steps'], perf['sessions'])]
    for title_m, steps_m, sessions_m in blocks:
        lines += ['', f'**{title_m}**', '',
                  table(['Step', 'Median', '95th percentile'],
                        [[k, f"{v['median_ms']:.2f} ms", f"{v['p95_ms']:.2f} ms"] for k, v in steps_m.items()])]
        for mode, title in (('enrol', 'enrolment'), ('verify', 'verification')):
            s = sessions_m.get(mode)
            if not s:
                continue
            lines += ['', f"Processing per frame during a complete simulated {title} ({s['frames']} frames, "
                          f"{s['simulated_seconds']:g} s at 30 frames/s):", '',
                      table(['Stage', 'Frames', 'Median per frame', '95th percentile', 'Frames per second possible'],
                            [[k, v['frames'], f"{v['median_ms']:.1f} ms", f"{v['p95_ms']:.1f} ms",
                              f"{v['frames_per_second']:.0f}"] for k, v in s['stages'].items()])]
    lines += ['', table(['Memory', 'MB'], [[k, v] for k, v in perf['memory_mb'].items()]), '',
              table(['Start-up and one-off costs', 'Value'], [[k, v] for k, v in perf['startup'].items()
                                                             if k != 'build template from samples (ms)']
                    + ([['build the template from 100 samples (ms)', perf['sessions']['build template from samples (ms)']]]
                       if 'build template from samples (ms)' in perf['sessions'] else []))]
    return '\n'.join(lines)


def build_report(out):
    bd, bt = load(out, 'benchmark_dev'), load(out, 'benchmark_test')
    dd, dt = load(out, 'deep_dev'), load(out, 'deep_test')
    cal, sim, perf, tests = (load(out, k) for k in ('calibration', 'simulation_test', 'perf', 'tests'))
    sim_lbph = load(out, 'simulation_test_lbph')
    pad = load(out, 'pad')
    version = (dt or bt or bd or {}).get('meta', {}).get('version', '?')
    parts = [f'# BioLock {version}: measured results', '',
             f'Written by `python evaluate.py` on {datetime.date.today().isoformat()}. Every number below is read '
             'from the JSON files that command puts in `results/`; none was typed in. Run it again to check them.', '',
             section_scope()]
    if bt:
        parts += ['', section_protocol(bt)]
    if bd:
        parts += ['', section_selection(bd, cal)]
    parts += ['', section_deep(dt, dd, bt) if dt else '## 4. Embedding matcher on the test halves\n\nNot run yet.']
    parts += ['', section_matcher(bt, bd) if bt else '## 5. LBPH matcher on the test halves\n\nNot run yet.']
    parts += ['', section_simulation(sim, sim_lbph) if sim else '## 6. Simulated sessions\n\nNot run yet.']
    parts += ['', section_pad(pad) if pad else '## 7. Passive anti-spoofing network\n\nNot measured: the optional model file or the CelebA-Spoof images were not present when this report was written.']
    parts += ['', section_perf(perf) if perf else '## 8. Speed and memory\n\nNot run yet.']
    if tests:
        parts += ['', '## 9. Unit tests', '',
                  f"{tests['ran']} tests, {'all passed' if tests['ok'] else 'FAILURES'}"
                  + (f" ({tests['skipped']} skipped)" if tests.get('skipped') else '')
                  + f", {tests['seconds']:.0f} s, Python {tests['python']}. They use drawn faces and fake cameras: "
                    'they check that the software does what it is meant to (median decision, lock-out and wipe, key '
                    'check, drive rule, template file checks), not how well it recognises people.']
    parts += ['', '## 10. What is still missing', '',
              '- Live trials with people and a webcam: genuine users, other people, a printed photograph, a phone '
              'screen, a replayed video. Until those exist there is no measured liveness or presentation-attack '
              'rate for this system, and the three liveness thresholds of section 3 are unconfirmed.',
              '- The datasets are photographs taken on different occasions, which is harder than one person in '
              'front of one webcam, and the Olivetti set is small. Treat the matcher numbers as a benchmark of '
              'the method, not as the accuracy a user will see.',
              '- No presentation-attack detector was trained for this project. The pretrained network of section 7 '
              'is only recorded, not enforced, because its score did not transfer to photographs from another '
              'source; the embedding matcher itself recognises faces and does not tell a face from a photograph '
              'or a screen of that face.',
              '- All timings are from one machine.', '',
              '## 11. Reproduce', '', '```bash', 'pip install -r requirements.txt -r requirements-dev.txt',
              'python evaluate.py', '```', '',
              'The datasets are downloaded through scikit-learn on first use (about 200 MB, cached in '
              '`research/data/`). All random choices are seeded. Section 7 additionally needs the optional model '
              'file (`tools/convert_aenet.py`) and a copy of CelebA-Spoof (`experiments/benchmark_pad.py --data`), '
              'which its licence does not allow to be redistributed; without them that step is left out.', '']
    return '\n'.join(parts)


# --------------------------------------------------------------------------------------------------------
# short versions for README.md and docs/PAPER_ALIGNMENT.md (kept between <!-- name:start/end --> markers)
# --------------------------------------------------------------------------------------------------------
ORDER = ('olivetti', 'lfw')


def fusion_finding(bt):
    """One sentence, decided by the data: did any other weighting beat the shipped one on both test halves?"""
    names = list(bt['datasets'])
    keys = list(bt['datasets'][names[0]]['weightings'])
    ship = next(k for k in keys if k.startswith('shipped'))
    eer = lambda k, n: bt['datasets'][n]['weightings'][k]['eer']                    # noqa: E731
    better = [k for k in keys if k != ship and all(eer(k, n) < eer(ship, n) for n in names)]
    if better:
        return ('On the test halves ' + ', '.join(better) + ' has a lower equal-error rate than the shipped weights '
                'on both datasets. The shipped weights were chosen on the development halves and were not changed '
                'afterwards.')
    return ('On the test halves none of the other weightings tried has a lower equal-error rate than the shipped '
            'weights on both datasets. The weighted fusion described in the manuscript is not supported by these '
            'measurements.')


def sim_counts(sim):
    """{scenario: (accepted, sessions)} pooled over the datasets; the two static-photograph variants together."""
    out = {}
    for ds in sim['datasets'].values():
        for key, s in ds['summary'].items():
            key = 'photo_static' if key.startswith('photo_static') else key
            a, n = out.get(key, (0, 0))
            out[key] = (a + s['accepted'], n + s['n'])
    return out


def sim_sentence(sim):
    c = sim_counts(sim)
    part = lambda key, text: f'{text} in {c[key][0]} of {c[key][1]}' if key in c else None     # noqa: E731
    bits = [part('photo_static', 'a motionless photograph of the enrolled person was accepted'),
            part('photo_shaken', 'a trembling one that never blinks'),
            part('swap_bound', 'liveness done by one face and the match by another'),
            part('swap_unbound', 'the same with the identity binding switched off'),
            part('impostor', 'another person performing all cues'),
            part('genuine', 'an unseen photograph of the enrolled person performing all cues')]
    return '; '.join(b for b in bits if b) + ' sessions'


def deep_summary(dt):
    """README rows for the shipped embedding matcher."""
    T = dt['meta']['threshold']
    ds = [dt['datasets'][n] for n in ORDER if n in dt['datasets']]
    rows = [['Equal-error rate'] + [pc(d['single']['eer'], 2) for d in ds],
            [f'Impostor photographs accepted at the shipped threshold ({T:g})']
            + [rate(d['single']['at_threshold'], 'far') for d in ds],
            ['Genuine photographs rejected at the shipped threshold']
            + [rate(d['single']['at_threshold'], 'frr', 1) for d in ds],
            ['Equal-error rate when the median of 5 photographs decides']
            + [pc(d['median5']['eer'], 2) if 'median5' in d else 'n/a' for d in ds]]
    return ['**Identity verification, embedding matcher (shipped since version 11)**, test halves of two public '
            'face datasets, through the app\'s own front end, threshold chosen on the development halves. One '
            'photograph per decision, gallery of K photographs:', '',
            table([''] + [d['title'] for d in ds], rows), '',
            '- The two networks (YuNet, SFace from the OpenCV Zoo) were trained by their authors on other data and '
            'are used unchanged. LFW is a common test set for such networks: this checks the shipped pipeline, not '
            'how the network generalises, and it says nothing about photographs or screens held up to the camera.', '']


def summary_block(out):
    """What README.md says about the results."""
    bt, sim, perf = load(out, 'benchmark_test'), load(out, 'simulation_test'), load(out, 'perf')
    dt = load(out, 'deep_test')
    if not bt:
        return 'Not run yet.'
    T = bt['meta']['config']['min_conf']
    ds = [bt['datasets'][n] for n in ORDER if n in bt['datasets']]
    live = lambda d: d['galleries']['live']                                               # noqa: E731
    at = lambda d: live(d)['single']['at_threshold']                                      # noqa: E731
    rows = [['Equal-error rate'] + [pc(live(d)['single']['eer']) for d in ds],
            [f'Impostor photographs accepted at the shipped threshold ({T:g})']
            + [f"{pc(at(d)['far'], 2)} ({ci(at(d)['far_ci'], 2)})" for d in ds],
            ['Genuine photographs rejected at the shipped threshold']
            + [f"{pc(at(d)['frr'])} ({ci(at(d)['frr_ci'])})" for d in ds],
            ['Equal-error rate when the median of 5 photographs decides']
            + [pc(live(d)['median5']['eer']) if 'median5' in live(d) else 'n/a' for d in ds],
            ['Equal-error rate, version 9 matcher -> version 10 (gallery of K photographs)']
            + [f"{pc(d['v9_baseline']['single']['eer'])} -> {pc(d['galleries']['photos']['single']['eer'])}" for d in ds]]
    lines = deep_summary(dt) if dt else []
    lines += ['**LBPH matcher of version 10** (still selectable), same halves. Parameters were chosen on the '
              'development halves only. One photograph per decision, enrolment emulating the app\'s 100 frames, '
              '95 % intervals in brackets:', '',
             table([''] + [d['title'] for d in ds], rows), '',
             '- The matcher works on controlled photographs and rejects about half of the genuine ones on '
             'unconstrained press photographs at this threshold. A webcam session is closer to the controlled case, '
             'but that has not been measured.' if len(ds) == 2 and at(ds[1])['frr'] > 0.4 and at(ds[0])['frr'] < 0.15
             else '- How often a genuine photograph is rejected depends strongly on the conditions.',
             '- ' + fusion_finding(bt)]
    if sim:
        who = 'embedding matcher' if sim['meta'].get('matcher') == 'sface' else 'LBPH matcher'
        lines.append(f'- **Simulated sessions** (animated photographs of the test halves, not people; {who}): '
                     + sim_sentence(sim) + '.')
        tried = [ds.get('photographs_tried_for_a_blinking_role') or {} for ds in sim['datasets'].values()]
        total = sum(sum(t.values()) for t in tried)
        unseen = sum(t.get('open eyes not detected steadily', 0) for t in tried)
        if total:
            lines.append(f'- The eye check that the blink step depends on did not see the open eyes steadily in '
                         f'{unseen} of {total} photographs tried ({pc(unseen / total, 0)}). Whether that also '
                         f'happens with a webcam has to be found out in the live trials.')
    pad = load(out, 'pad')
    if pad:
        x, lf, T = pad['crops']['app_crop']['test'], pad['lfw_live'], pad['selection']['threshold']
        lines.append(f"- **Passive anti-spoofing network** (pretrained AENet of the CelebA-Spoof authors, nothing "
                     f"trained here; {pad['meta']['images_available']:,} available images of that dataset's test "
                     f"set, test half): at the threshold {T:g}, {pc(x['apcer'], 2)} of the attack images were "
                     f"accepted and {pc(x['bpcer'], 2)} of the live images rejected. On live photographs from "
                     f"another source (LFW) it rejected {pc(lf['bpcer'])}, so it is **recorded in the log only** "
                     f"and does not decide; no attack-detection rate is claimed for the application.")
    if perf and 'verify' in perf.get('sessions', {}):
        st = perf['sessions']['verify']['stages']
        mc = perf['machine']
        mem = perf['memory_mb'].get('after the embedding-matcher sessions', perf['memory_mb']['after two full sessions'])
        lines.append(f"- **Speed** on a {mc.get('cpu', 'test machine')}: {st['blink']['median_ms']:.0f} ms per frame in "
                     f"the blink step and {st['face']['median_ms']:.0f} ms per frame while matching; "
                     f"{mem:.0f} MB of memory.")
    return '\n'.join(lines)


def wording_block(out):
    """Section 3 of docs/PAPER_ALIGNMENT.md: a paragraph the manuscript can use, with the measured numbers.
    The manuscript describes the LBPH design of version 10, so the paragraph is about that matcher; the
    embedding matcher of version 11 gets a separate, clearly marked note."""
    bt, sim = load(out, 'benchmark_test'), load(out, 'simulation_test_lbph') or load(out, 'simulation_test')
    dt = load(out, 'deep_test')
    if not bt:
        return 'Not run yet.'
    o, lf = bt['datasets'].get('olivetti'), bt['datasets'].get('lfw')
    if not o or not lf:
        return 'Both datasets are needed for this paragraph.'
    T = bt['meta']['config']['min_conf']
    s = lambda d: d['galleries']['live']['single']                                        # noqa: E731
    a = lambda d: s(d)['at_threshold']                                                    # noqa: E731
    w = lambda d, key: next(v for k, v in d['weightings'].items() if k.startswith(key))  # noqa: E731
    man_worse = all(w(d, 'manuscript')['eer'] > w(d, 'shipped')['eer'] for d in (o, lf))
    text = [
        'To characterise the identity-verification stage independently of the camera, the matcher was run through '
        'the application code on two public datasets: LFW (the 62 people with at least 20 photographs; '
        'unconstrained) and Olivetti/ORL (40 people, 10 photographs each; controlled). Identities were divided into '
        'a development half and a test half. Score calibration, fusion weights and the acceptance threshold were '
        'chosen on the development halves; the test halves were used only to report.',
        f"With an enrolment gallery that emulates the 100-frame enrolment and one photograph per decision, the "
        f"equal-error rate on the test halves was {pc(s(o)['eer'])} (Olivetti) and {pc(s(lf)['eer'])} (LFW). At the "
        f"shipped threshold ({T:g}) the false-accept rate was {pc(a(o)['far'], 2)} (95 % interval {ci(a(o)['far_ci'], 2)}) "
        f"and {pc(a(lf)['far'], 2)} ({ci(a(lf)['far_ci'], 2)}), and the false-reject rate {pc(a(o)['frr'])} "
        f"({ci(a(o)['frr_ci'])}) and {pc(a(lf)['frr'])} ({ci(a(lf)['frr_ci'])}).",
        (f"A weighted fusion of the LBPH score with the histogram and template scores did not improve on LBPH alone: "
         f"with the weights (0.45, 0.20, 0.35) the equal-error rate was {pc(w(o, 'manuscript')['eer'])} and "
         f"{pc(w(lf, 'manuscript')['eer'])}, against {pc(w(o, 'shipped')['eer'])} and {pc(w(lf, 'shipped')['eer'])} "
         f"for LBPH alone (gallery of K photographs).") if man_worse else
        'The comparison of fusion weights on the test halves is in RESULTS.md section 5; state it as measured.',
        f"Compared with the earlier matcher (LBPH radius 1, 8x8 grid, histogram equalisation) the equal-error rate "
        f"went from {pc(o['v9_baseline']['single']['eer'])} to {pc(o['galleries']['photos']['single']['eer'])} "
        f"(Olivetti) and from {pc(lf['v9_baseline']['single']['eer'])} to "
        f"{pc(lf['galleries']['photos']['single']['eer'])} (LFW) on the same detections.",
        'Liveness and presentation-attack performance were not measured with live subjects.'
        + (f" Sessions built from animated photographs were used only to check the session logic: "
           f"{sim_sentence(sim)}. A replayed video that shows the blinks and the head movement is not "
           f"distinguished from a person by these cues." if sim else '')]
    out_text = '\n'.join('> ' + t for t in text)
    if dt and 'olivetti' in dt['datasets'] and 'lfw' in dt['datasets']:
        o2, l2, T2 = dt['datasets']['olivetti']['single'], dt['datasets']['lfw']['single'], dt['meta']['threshold']
        out_text += ('\n\nOnly if the manuscript is extended to the later version (it describes version 10): '
                     'version 11 replaced LBPH by a pretrained face-embedding network (YuNet landmarks and SFace from '
                     'the OpenCV Zoo, used unchanged; not trained for this work). On the same test halves its '
                     f"equal-error rate was {pc(o2['eer'], 2)} (Olivetti) and {pc(l2['eer'], 2)} (LFW); at its "
                     f"threshold ({T2:g}) the impostor photographs accepted were {rate(o2['at_threshold'], 'far')} "
                     f"(Olivetti) and {rate(l2['at_threshold'], 'far')} (LFW), and the genuine photographs rejected "
                     f"{rate(o2['at_threshold'], 'frr', 1)} and {rate(l2['at_threshold'], 'frr', 1)}. LFW is a "
                     'common test set for such networks, so these numbers are not evidence of generalisation.')
    pad = load(out, 'pad')
    if pad:
        x, lf, T = pad['crops']['app_crop']['test'], pad['lfw_live'], pad['selection']['threshold']
        out_text += ('\n\nAlso only for version 11: a pretrained presentation-attack network (AENet with the '
                     'weights released by the CelebA-Spoof authors; not trained for this work) was run inside the '
                     f"application code on the {pad['meta']['images_available']:,} available images of the "
                     f"CelebA-Spoof intra-dataset test set ({pad['meta']['subjects']} subjects, split into a "
                     f"development and a test half). On the test half, at the threshold fixed on the development "
                     f"half ({T:g}), {pc(x['apcer'], 2)} ({ci(x['apcer_ci'], 2)}) of {x['attacks']:,} attack images "
                     f"were accepted and {pc(x['bpcer'], 2)} ({ci(x['bpcer_ci'], 2)}) of {x['live']} live images "
                     f"rejected. On {lf['scored']:,} live photographs from another source (LFW) it rejected "
                     f"{pc(lf['bpcer'])}. This is an intra-dataset result on a subset; because the score did not "
                     'transfer, the network is only logged by the application and no attack-detection rate may '
                     'be stated for the system.')
    return out_text


def fill(path, name, text, inline=False):
    """Replace what stands between <!-- name:start --> and <!-- name:end --> in a document."""
    with open(path, encoding='utf-8') as f:
        doc = f.read()
    pattern = re.compile(rf'(<!-- {name}:start -->).*?(<!-- {name}:end -->)', re.S)
    if not pattern.search(doc):
        print(f'  {os.path.relpath(path, ROOT)}: no "{name}" markers, left alone')
        return False
    sep = '' if inline else '\n'
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(pattern.sub(lambda m: m.group(1) + sep + text + sep + m.group(2), doc))
    return True


def main():
    ap = argparse.ArgumentParser(description='Run the evaluation and write docs/RESULTS.md')
    ap.add_argument('--steps', default=','.join(STEPS), help='comma-separated subset of: ' + ', '.join(STEPS))
    ap.add_argument('--report', action='store_true', help='only rebuild the report from existing results')
    ap.add_argument('--quick', action='store_true', help='small subsets; results/quick/, no report in docs/')
    a = ap.parse_args()
    out = os.path.join(ROOT, 'results', 'quick') if a.quick else os.path.join(ROOT, 'results')
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    if not a.report:
        steps = [s.strip() for s in a.steps.split(',') if s.strip()]
        bad = [s for s in steps if s not in STEPS]
        if bad:
            sys.exit(f'unknown step(s): {", ".join(bad)}')
        run_steps([s for s in STEPS if s in steps], out, a.quick)
    if a.quick:
        print(f'Quick run finished in {time.time() - t0:.0f} s. Results are in {os.path.relpath(out, ROOT)}; '
              'they are too small to report.')
        return
    path = os.path.join(ROOT, 'docs', 'RESULTS.md')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(build_report(out))
    print(f'Wrote {os.path.relpath(path, ROOT)}  ({time.time() - t0:.0f} s)')
    # the same numbers, in short, where the README and the manuscript check-list quote them
    fill(os.path.join(ROOT, 'README.md'), 'results', summary_block(out))
    tests = load(out, 'tests')
    if tests:
        fill(os.path.join(ROOT, 'README.md'), 'tests', f"{tests['ran']} tests.", inline=True)
    fill(os.path.join(ROOT, 'docs', 'PAPER_ALIGNMENT.md'), 'wording', wording_block(out))


if __name__ == '__main__':
    main()
