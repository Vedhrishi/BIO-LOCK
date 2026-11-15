#!/usr/bin/env python3
"""Benchmark of the face-embedding matcher (biolock/deep.py) on the same two datasets and halves as benchmark.py.

    python experiments/benchmark_deep.py --split dev     threshold rule on the development halves
    python experiments/benchmark_deep.py --split test    report with the shipped threshold

Each photograph is placed in a 640x480 frame and goes through the app's own front end: frame preparation, Haar
face detection, YuNet landmarks, alignment, SFace embedding. Per identity and seed, K photographs enrol (their
embeddings' centroid is the template); the score of a probe is 100 x cosine similarity to it.

The embedding network was trained by its authors on other data; nothing is trained here. LFW is a common test set
for such networks, so these numbers say how the shipped pipeline does on it, not how the network generalises.

SELECTION RULE (dev halves): the smallest whole number T such that at most 0.1 % of single-photograph impostor
probes score T or more on each development set.
"""
import os
# The benchmarks run several worker processes; one BLAS thread each keeps the memory use bounded
# (with the default one thread per CPU OpenBLAS can fail to allocate its buffers).
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys
import json
import math
import time
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import datasets as DS                                           # noqa: E402
from benchmark import mean_roc, operating_point                 # noqa: E402
from biolock import __version__                                 # noqa: E402
from biolock import session as S                                # noqa: E402
from biolock.config import load_config                          # noqa: E402
from biolock.deep import DeepEngine                             # noqa: E402

_E = []


def embed_chunk(job):
    name, idx = job
    if not _E:
        cv2.setNumThreads(1)
        _E.append((DeepEngine(load_config(path='', use_env=False)), {}))
    E, cache = _E[0]
    if name not in cache:
        cache.clear()
        # LFW photographs are read one by one from disk: a full colour copy per worker would need 0.5 GB each
        cache[name] = (dict(scale=DS.LFW_SCALE, files=DS.lfw_files()[0]) if name == 'lfw' else DS.load_olivetti())
    D = cache[name]
    out = []
    for i in idx:
        photo = DS.read_photo(D['files'][int(i)], color=True) if name == 'lfw' else D['photos'][int(i)]
        frame, gray, eq = S.prepare(DS.frame_of(photo, D['scale']))
        boxes = E.detect_faces(eq)
        if not boxes:
            out.append((int(i), None, 0))
            continue
        box = boxes[0] if len(boxes) == 1 else DS.pick_face(boxes, gray.shape)
        E.frame = frame
        got = E.extract(gray, eq, box)
        out.append((int(i), None if got is None else E.features(got[0]), len(boxes)))
    return out


def embeddings(name, idx, workers, n):
    emb, valid, haar = np.zeros((n, 128), np.float32), np.zeros(n, bool), np.zeros(n, bool)
    chunks = [c for c in np.array_split(np.asarray(idx), workers * 4) if len(c)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(embed_chunk, [(name, c) for c in chunks]):
            for i, e, nb in part:
                haar[i] = nb > 0
                if e is not None:
                    emb[i], valid[i] = e, True
    return emb, valid, haar


def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def run(D, emb, valid, ids, T):
    singles, pids, m5, m5p = [], [], [], []
    for seed in D['seeds']:
        s, y, p, ms, my, mp = [], [], [], [], [], []
        rng = np.random.RandomState(100 + seed)
        trials = DS.make_trials(valid, D['target'], ids, D['k'], D['n_imp'], D['max_gen'], seed)
        pool = np.flatnonzero(valid & np.isin(D['target'], ids))
        for pid, gal, gen, imp in trials:
            c = unit(emb[gal].mean(axis=0))
            pr = np.r_[gen, imp]
            s.append(100.0 * np.clip(emb[pr] @ c, 0, 1))
            y.append(np.r_[np.ones(len(gen)), np.zeros(len(imp))])
            p.append(np.full(len(pr), pid))
            probes = np.setdiff1d(pool, gal)
            sc = 100.0 * np.clip(emb[probes] @ c, 0, 1)
            who = D['target'][probes]
            own = np.flatnonzero(who == pid)
            if len(own) >= 5:
                for _ in range(10):
                    ms.append(np.median(sc[rng.choice(own, 5, replace=False)])); my.append(1); mp.append(pid)
            for q in rng.permutation(np.unique(who[who != pid]))[:30]:
                qi = np.flatnonzero(who == q)
                if len(qi) >= 5:
                    ms.append(np.median(sc[rng.choice(qi, 5, replace=False)])); my.append(0); mp.append(pid)
        singles.append((np.concatenate(s), np.concatenate(y)))
        pids.append(np.concatenate(p))
        if ms and sum(my) and len(my) - sum(my):
            m5.append((np.array(ms), np.array(my, float)))
            m5p.append(np.array(mp))
    out = {'single': dict(mean_roc(singles), at_threshold=operating_point(singles, pids, T)),
           'identities': int(len({int(x) for a in pids for x in a})),
           'models': int(sum(len(np.unique(a)) for a in pids))}
    if m5:
        out['median5'] = dict(mean_roc(m5), at_threshold=operating_point(m5, m5p, T))
    imp = np.sort(np.concatenate([s[y == 0] for s, y in singles]))[::-1]
    allowed = int(math.floor(0.001 * len(imp)))
    out['rule'] = {'impostor_probes': int(len(imp)), 'score_exceeded_by_0.1pct': float(imp[allowed]),
                   'threshold': int(math.floor(imp[allowed])) + 1}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--split', default='dev', choices=('dev', 'test'))
    ap.add_argument('--workers', type=int, default=max(1, min(4, (os.cpu_count() or 2) * 2 // 5)))
    ap.add_argument('--out', default=os.path.join(ROOT, 'results'))
    a = ap.parse_args()
    cfg = load_config(path='', use_env=False)
    T = cfg['sface_min_conf']
    t0 = time.time()
    rep = {'meta': dict(split=a.split, version=__version__, opencv=cv2.__version__, numpy=np.__version__,
                        threshold=T, matcher='YuNet landmarks + SFace embedding, cosine to the enrolment centroid'),
           'datasets': {}}
    for name in ('olivetti', 'lfw'):
        D = DS.load_lfw(photos=False) if name == 'lfw' else DS.load_olivetti()
        ids = DS.split_ids(D, a.split)
        idx = np.flatnonzero(np.isin(D['target'], ids))
        emb, valid, haar = embeddings(name, idx, a.workers, len(D['target']))
        r = run(D, emb, valid, ids, T)
        r.update(title=D['title'], photographs=int(len(idx)), k_enrol=D['k'], seeds=len(D['seeds']),
                 face_found=float(haar[idx].mean()), landmarks_found=float(valid[idx].mean()))
        rep['datasets'][name] = r
        s, x = r['single'], r['single']['at_threshold']
        print(f"{D['title']}: {r['identities']} identities, usable {100 * r['landmarks_found']:.1f}% | EER {100 * s['eer']:.2f}% "
              f"AUC {s['auc']:.4f} TAR@1%FAR {100 * s['tar1']:.1f}% | at T={T:g}: FAR {100 * x['far']:.2f}% "
              f"[{100 * x['far_ci'][0]:.2f}-{100 * x['far_ci'][1]:.2f}]  FRR {100 * x['frr']:.1f}% "
              f"[{100 * x['frr_ci'][0]:.1f}-{100 * x['frr_ci'][1]:.1f}] | rule T {r['rule']['threshold']} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if 'median5' in r:
            m = r['median5']
            print(f"    median of 5: EER {100 * m['eer']:.2f}%  FAR {100 * m['at_threshold']['far']:.2f}%  "
                  f"FRR {100 * m['at_threshold']['frr']:.1f}%")
    if a.split == 'dev':
        rule = max(d['rule']['threshold'] for d in rep['datasets'].values())
        rep['selection'] = {'chosen_by_rule': rule, 'shipped': T, 'shipped_matches_rules': rule == T}
        print(f'rule chooses T = {rule}; shipped sface_min_conf = {T:g}; match: {rule == T}')
    with open(os.path.join(a.out, f'benchmark_deep_{a.split}.json'), 'w', encoding='utf-8') as f:
        json.dump(rep, f, indent=1)
    print(f'saved ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
