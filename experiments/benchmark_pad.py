#!/usr/bin/env python3
"""Measurement of the passive anti-spoofing network (biolock/antispoof.py) on photographs.

    python experiments/benchmark_pad.py --data <folder that holds Data/ and metas/ of CelebA-Spoof>

WHAT IS MEASURED. The network is AENet with the weights published by the CelebA-Spoof authors; nothing is trained
here. It was trained by them on the training part of CelebA-Spoof, so the test below is an intra-dataset test: the
attack types, devices and collection procedure of the test images are the ones the network was trained on. It
says how the converted network behaves inside the application's code, not how well it stops attacks at a webcam.

WHICH IMAGES. Only a part of the CelebA-Spoof test set was available (the images contained in parts 001, 002 of the
74-part archive, with the complete label files from part 074): every image of `metas/intra_test/test_label.json`
whose file exists under the data folder is used, and the report states how many these are. The numbers are
therefore for this subset and are not the benchmark figures of the dataset's protocol.

TWO CROPS. `dataset_box`: the face box distributed with the dataset (the authors' protocol). `app_crop`: the box
found by the application's own detector (YuNet) in the image, which is what the application feeds the network.

SPLIT AND RULE. The subjects are sorted by number; even positions are the development half, odd positions the
test half. The threshold on the spoof probability is fixed on the development half with the application's crop:
the smallest multiple of 0.05 at which at most 1 % of the live development images are rejected. The test half is
only reported.

LFW. The test-half identities of the LFW benchmark (live photographs from another source, no attacks) are scored
as well, to see how often live faces from outside the training data are rejected.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys
import json
import math
import time
import argparse

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import datasets as DS                                           # noqa: E402
from biolock import __version__, antispoof, deep                # noqa: E402
from biolock.metrics import wilson                              # noqa: E402

DEFAULT_DATA = os.environ.get('BIOLOCK_PAD_DATA') or os.path.join(os.path.dirname(ROOT), 'CelebA_Spoof_partial',
                                                                 'CelebA_Spoof')
SPOOF_TYPES = {0: 'live', 1: 'photo', 2: 'poster', 3: 'A4', 4: 'face mask', 5: 'upper body mask', 6: 'region mask',
               7: 'PC', 8: 'pad', 9: 'phone', 10: '3D mask'}
BPCER_TARGET = 0.01
STEP = 0.05


def dataset_crop(img, path):
    """Crop with the box file of the dataset, as in the authors' test code."""
    with open(path[:-4] + '_BB.txt', encoding='utf-8') as f:
        x, y, w, h = [int(float(v)) for v in f.readline().split()[:4]]
    H, W = img.shape[:2]
    x, w, y, h = int(x * (W / 224)), int(w * (W / 224)), int(y * (H / 224)), int(h * (H / 224))
    return antispoof.face_crop(img, (x, y, w, h))


class AppCrop:
    """The face box of the application's detector (YuNet), largest face of the image."""

    def __init__(self):
        self.det = cv2.FaceDetectorYN.create('onnx', deep._load(deep.DETECTOR), np.empty(0, np.uint8), (320, 320),
                                             0.6, 0.3, 20)

    def __call__(self, img):
        H, W = img.shape[:2]
        s = min(1.0, 640.0 / max(H, W))
        small = img if s == 1.0 else cv2.resize(img, (max(1, int(W * s)), max(1, int(H * s))),
                                                interpolation=cv2.INTER_AREA)
        self.det.setInputSize((small.shape[1], small.shape[0]))
        _n, faces = self.det.detect(np.ascontiguousarray(small))
        if faces is None or not len(faces):
            return None
        f = max(faces, key=lambda r: r[2] * r[3])
        return antispoof.face_crop(img, [v / s for v in f[:4]])


def read(path):
    with open(path, 'rb') as f:
        return cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)


def roc(live, spoof):
    """AUC and EER of 'spoof probability separates spoof from live'."""
    s = np.r_[live, spoof]
    y = np.r_[np.zeros(len(live)), np.ones(len(spoof))]
    order = np.argsort(-s, kind='stable')
    s, y = s[order], y[order]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tpr = np.r_[0.0, tp[last] / max(1, len(spoof))]
    fpr = np.r_[0.0, fp[last] / max(1, len(live))]
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    fnr = 1 - tpr
    i = int(np.argmin(np.abs(fnr - fpr)))
    return auc, float((fnr[i] + fpr[i]) / 2)


def rates(live, spoof, t):
    """Live rejected (BPCER) and attacks accepted (APCER) at threshold t on the spoof probability."""
    br, ba = int(np.sum(live >= t)), int(np.sum(spoof < t))
    out = {'threshold': t, 'live': int(len(live)), 'live_rejected': br, 'bpcer': br / max(1, len(live)),
           'bpcer_ci': wilson(br, len(live)), 'attacks': int(len(spoof)), 'attacks_accepted': ba,
           'apcer': ba / max(1, len(spoof)), 'apcer_ci': wilson(ba, len(spoof))}
    out['acer'] = (out['bpcer'] + out['apcer']) / 2
    return out


def choose(live):
    """Smallest multiple of STEP that rejects at most BPCER_TARGET of the live development images."""
    for k in range(1, int(round(1 / STEP)) + 1):
        t = round(k * STEP, 2)
        if np.mean(live >= t) <= BPCER_TARGET:
            return t
    return 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--data', default=DEFAULT_DATA)
    ap.add_argument('--out', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--limit', type=int, default=0, help='use only the first N images (for a quick check)')
    a = ap.parse_args()
    labels_file = os.path.join(a.data, 'metas', 'intra_test', 'test_label.json')
    if not antispoof.available():
        print('The anti-spoofing model is not in biolock/models; nothing to measure.')
        return 2
    if not os.path.isfile(labels_file):
        print(f'No CelebA-Spoof data under {a.data}; nothing to measure.')
        return 2
    t0 = time.time()
    with open(labels_file, encoding='utf-8') as f:
        labels = json.load(f)
    items = sorted((k, int(v[43]), int(v[40])) for k, v in labels.items()
                   if os.path.isfile(os.path.join(a.data, *k.split('/'))))
    if a.limit:
        items = items[::max(1, len(items) // a.limit)][:a.limit]
    subjects = sorted({int(k.split('/')[2]) for k, _l, _t in items})
    half = {s: ('dev' if i % 2 == 0 else 'test') for i, s in enumerate(subjects)}
    net, app = antispoof.SpoofDetector(), AppCrop()
    rows = []
    for n, (k, lab, typ) in enumerate(items):
        path = os.path.join(a.data, *k.split('/'))
        img = read(path)
        row = {'image': k, 'spoof': lab, 'type': typ, 'half': half[int(k.split('/')[2])], 'dataset_box': None,
               'app_crop': None}
        if img is not None:
            for name, crop in (('dataset_box', dataset_crop(img, path)), ('app_crop', app(img))):
                if crop is not None:
                    row[name] = round(net.score(crop), 6)
        rows.append(row)
        if (n + 1) % 1000 == 0:
            print(f'  {n + 1} of {len(items)} images ({time.time() - t0:.0f}s)', flush=True)

    rep = {'meta': dict(version=__version__, opencv=cv2.__version__, model=antispoof.MODEL,
                        labels_in_protocol=len(labels), images_available=len(items), subjects=len(subjects),
                        bpcer_target=BPCER_TARGET, step=STEP,
                        note='subset of the CelebA-Spoof intra-dataset test set; pretrained AENet, nothing trained'),
           'crops': {}}
    print(f'{len(items)} of the {len(labels)} test images of the protocol are available '
          f'({len(subjects)} subjects: {sum(v == "dev" for v in half.values())} development, '
          f'{sum(v == "test" for v in half.values())} test)')

    def arr(name, hf, lab):
        return np.array([r[name] for r in rows if r['half'] == hf and r['spoof'] == lab and r[name] is not None])

    dev_live = arr('app_crop', 'dev', 0)
    T = choose(dev_live)
    rep['selection'] = {'rule': f'smallest multiple of {STEP} rejecting at most {100 * BPCER_TARGET:g} % of the live '
                                f'development images (application crop)', 'threshold': T,
                        'dev_live_images': int(len(dev_live))}
    print(f'threshold chosen on the development half: spoof probability >= {T:g} is rejected')
    for name in ('dataset_box', 'app_crop'):
        c = {}
        for hf in ('dev', 'test'):
            live, spoof = arr(name, hf, 0), arr(name, hf, 1)
            total = sum(1 for r in rows if r['half'] == hf)
            auc, eer = roc(live, spoof)
            c[hf] = dict(rates(live, spoof, T), auc=auc, eer=eer, images=total,
                         no_face=sum(1 for r in rows if r['half'] == hf and r[name] is None))
            x = c[hf]
            print(f"{name:11s} {hf:4s}: {x['live']} live, {x['attacks']} attack images, no face in {x['no_face']} | "
                  f"AUC {auc:.4f}  EER {100 * eer:.2f}% | at {T:g}: live rejected {100 * x['bpcer']:.2f}% "
                  f"[{100 * x['bpcer_ci'][0]:.2f}-{100 * x['bpcer_ci'][1]:.2f}], attacks accepted "
                  f"{100 * x['apcer']:.2f}% [{100 * x['apcer_ci'][0]:.2f}-{100 * x['apcer_ci'][1]:.2f}]")
        by = {}
        for typ, title in SPOOF_TYPES.items():
            s = np.array([r[name] for r in rows if r['half'] == 'test' and r['type'] == typ and r['spoof'] == 1
                          and r[name] is not None])
            if len(s):
                k = int(np.sum(s < T))
                by[title] = {'attacks': int(len(s)), 'accepted': k, 'apcer': k / len(s), 'apcer_ci': wilson(k, len(s))}
        c['test_by_type'] = by
        rep['crops'][name] = c
    print('attacks accepted on the test half by type (application crop): ' + ', '.join(
        f"{k} {v['accepted']}/{v['attacks']}" for k, v in rep['crops']['app_crop']['test_by_type'].items()))

    # live photographs from another source
    files, target, names = DS.lfw_files()
    target = np.asarray(target)
    ids = DS.split_ids({'names': names}, 'test')
    idx = np.flatnonzero(np.isin(target, ids))
    if a.limit:
        idx = idx[:a.limit]
    sc, none = [], 0
    for i in idx:
        crop = app(DS.read_photo(files[int(i)], color=True))
        if crop is None:
            none += 1
        else:
            sc.append(net.score(crop))
    sc = np.array(sc)
    k = int(np.sum(sc >= T))
    rep['lfw_live'] = {'photographs': int(len(idx)), 'no_face': none, 'scored': int(len(sc)), 'rejected': k,
                       'bpcer': k / max(1, len(sc)), 'bpcer_ci': wilson(k, len(sc)),
                       'median_spoof_probability': float(np.median(sc)) if len(sc) else None,
                       'quantiles': {q: float(np.quantile(sc, q / 100)) for q in (50, 90, 95, 99)} if len(sc) else {}}
    x = rep['lfw_live']
    print(f"LFW test half (live photographs, other source): {x['scored']} scored, rejected {100 * x['bpcer']:.2f}% "
          f"[{100 * x['bpcer_ci'][0]:.2f}-{100 * x['bpcer_ci'][1]:.2f}], median spoof probability "
          f"{x['median_spoof_probability']:.3f}")
    rep['meta']['seconds'] = round(time.time() - t0, 1)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'benchmark_pad.json'), 'w', encoding='utf-8') as f:
        json.dump(rep, f, indent=1)
    with open(os.path.join(a.out, 'benchmark_pad_scores.json'), 'w', encoding='utf-8') as f:
        json.dump(rows, f)
    print(f'saved ({time.time() - t0:.0f}s)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
