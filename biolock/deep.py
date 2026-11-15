"""Identity matching with a face-embedding network (the default matcher since 11.0).

Detection for the liveness steps stays with the Haar cascades of `engine.FaceEngine`
(their thresholds were calibrated on those boxes). For the match itself the face is
located again with YuNet (five landmarks), aligned, and described by SFace as a
128-number embedding. The score is the cosine similarity to the centroid of the
enrolled embeddings, on a 0-100 scale. Both models are OpenCV Zoo models (Apache 2.0)
and run through OpenCV's own DNN module, so no extra runtime is needed.

Only embeddings are stored for an enrolment (plain .npz, no pickle, no images).
"""

import io
import os
import sys
import json
import zipfile
import datetime

import cv2
import numpy as np

from . import winutil
from .engine import FaceEngine, EngineError, template_digest, MAX_MODEL_BYTES, MAX_SAMPLES

MODEL_VERSION = 3
DETECTOR = 'face_detection_yunet_2023mar.onnx'
EMBEDDER = 'face_recognition_sface_2021dec.onnx'
DIM = 128


def models_dir():
    base = getattr(sys, '_MEIPASS', None)
    if base and os.path.isdir(os.path.join(base, 'biolock', 'models')):
        return os.path.join(base, 'biolock', 'models')
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')


def available():
    d = models_dir()
    return all(os.path.isfile(os.path.join(d, n)) for n in (DETECTOR, EMBEDDER))


def _load(name):
    """Read the model through Python so that non-ASCII install paths work."""
    with open(os.path.join(models_dir(), name), 'rb') as f:
        return np.frombuffer(f.read(), np.uint8)


def _ascii_path(path):
    """OpenCV opens this model by file name and cannot handle non-ASCII names on Windows:
    use the 8.3 short name there."""
    try:
        path.encode('ascii')
        return path
    except UnicodeEncodeError:
        pass
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(1024)
        if ctypes.windll.kernel32.GetShortPathNameW(path, buf, 1024):
            return buf.value
    except Exception:
        pass
    return path


def _unit(v):
    v = np.asarray(v, np.float32).ravel()
    return v / (float(np.linalg.norm(v)) + 1e-9)


class DeepEngine(FaceEngine):
    kind = 'sface'

    def __init__(self, cfg, model_path=None):
        if not available():
            raise EngineError('The face-embedding models are missing from biolock/models.')
        empty = np.empty(0, np.uint8)       # models are read by Python, so non-ASCII install paths work
        self._det = cv2.FaceDetectorYN.create('onnx', _load(DETECTOR), empty, (320, 320), 0.6, 0.3, 20)
        self._emb = cv2.FaceRecognizerSF.create(_ascii_path(os.path.join(models_dir(), EMBEDDER)), '')
        self.last_face = None           # YuNet row of the face of the last successful extract()
        self.frame = None               # the BGR frame the current grey images were made from (set by the session)
        self._E = None                  # enrolled embeddings, unit length
        self._centroid = None
        super().__init__(cfg, model_path)

    @property
    def threshold(self):
        return self.cfg['sface_min_conf']

    @property
    def crop_shape(self):
        return (112, 112, 3)               # SFace's aligned colour crop

    # ---- alignment + embedding ------------------------------------------------
    def landmarks(self, frame, box):
        """YuNet row (box, 5 landmarks, score) of the face inside the Haar box, in frame coordinates; or None."""
        x, y, w, h = [int(v) for v in box]
        pad = int(0.35 * w)
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return None
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        self._det.setInputSize((crop.shape[1], crop.shape[0]))
        _n, faces = self._det.detect(np.ascontiguousarray(crop))
        if faces is None or not len(faces):
            return None
        cx, cy = x + w / 2.0 - x0, y + h / 2.0 - y0
        f = min(faces, key=lambda r: (r[0] + r[2] / 2 - cx) ** 2 + (r[1] + r[3] / 2 - cy) ** 2).copy()
        f[0:14:2] += x0
        f[1:14:2] += y0
        return f

    def extract(self, gray, gray_eq, box):
        """(aligned 112x112 BGR crop, its grey version, True) or None when the landmarks are not found."""
        frame = self.frame if self.frame is not None and self.frame.shape[:2] == gray.shape[:2] else gray
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        f = self.landmarks(frame, box)
        if f is None:
            return None
        self.last_face = f
        aligned = self._emb.alignCrop(frame, f)
        return aligned, cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY), True

    def features(self, roi):
        return _unit(self._emb.feature(roi))

    # ---- enrolment ---------------------------------------------------------------
    def train(self, rois, save=True):
        if not len(rois):
            raise EngineError('No samples to enrol')
        E = np.array([self.features(r) for r in rois], np.float32)
        if len(E) >= 20:                                    # drop the 10 % furthest from the centroid
            c = _unit(E.mean(axis=0))
            sim = E @ c
            E = E[sim >= np.percentile(sim, 10)]
        meta = {'version': MODEL_VERSION, 'kind': self.kind, 'embedder': EMBEDDER, 'dim': DIM, 'samples': int(len(E)),
                'created': datetime.datetime.now().isoformat(timespec='seconds')}
        self._install_deep(E, meta)
        if save and self.model_path:
            self.save()
        return int(len(E))

    def _install_deep(self, E, meta):
        self._E = np.ascontiguousarray(E, np.float32)
        self._centroid = _unit(self._E.mean(axis=0))
        self.meta = dict(meta)
        self._digest = template_digest(self.meta, self._E, self._centroid, np.zeros(1, np.float32))
        self.trained = True
        self.load_error = None

    def save(self):
        if not self.trained:
            raise EngineError('Nothing to save: no face is enrolled')
        buf = io.BytesIO()
        np.savez_compressed(buf, meta=np.array(json.dumps(self.meta, sort_keys=True)), emb=self._E)
        winutil.atomic_write(self.model_path, buf.getvalue())

    def load(self):
        self.forget()
        try:
            if os.path.getsize(self.model_path) > MAX_MODEL_BYTES:
                raise EngineError('template file is too large')
            with open(self.model_path, 'rb') as f:
                data = f.read()
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                if sum(i.file_size for i in zf.infolist()) > MAX_MODEL_BYTES:
                    raise EngineError('template file unpacks to too much data')
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                meta = json.loads(str(z['meta']))
                E = z['emb']
            if not isinstance(meta, dict) or meta.get('version') != MODEL_VERSION or meta.get('embedder') != EMBEDDER:
                raise EngineError('template version is not supported')
            if E.ndim != 2 or E.shape[1] != DIM or not 1 <= len(E) <= MAX_SAMPLES or not np.isfinite(E).all():
                raise EngineError('template arrays are not valid')
            self._install_deep(E, meta)
            return True
        except Exception as e:
            self.forget()
            self.load_error = f'{type(e).__name__}: {e}'
            return False

    def forget(self):
        super().forget()
        self._E = self._centroid = None

    # ---- matching --------------------------------------------------------------------
    def compare(self, feat):
        if not self.trained or feat is None:
            return {'lbph_distance': 1.0, 'hist_corr': 0.0, 'tmpl_corr': 0.0, 'lbph': 0.0, 'hist': 0.0,
                    'template': 0.0, 'cosine': 0.0}
        cos = float(feat @ self._centroid)
        s = 100.0 * min(1.0, max(0.0, cos))
        # the log keeps its column names: `lbph` holds the match score, `lbph_distance` holds 1 - cosine
        return {'lbph_distance': 1.0 - cos, 'hist_corr': 0.0, 'tmpl_corr': 0.0, 'lbph': s, 'hist': 0.0,
                'template': 0.0, 'cosine': cos}

    def components(self, roi):
        return self.compare(self.features(roi) if self.trained else None)

    def fuse(self, comp):
        return comp['lbph']

    def decide(self, scores):
        if not len(scores):
            return False, 0.0
        med = float(np.median(scores))
        return med >= self.threshold, med


def template_kind(path):
    """'lbph' or 'sface': which matcher wrote the template at `path`; None if there is none or it is unreadable.
    Only the metadata is read."""
    try:
        if not path or not os.path.isfile(path) or os.path.getsize(path) > MAX_MODEL_BYTES:
            return None
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z['meta']))
    except Exception:
        return None
    if not isinstance(meta, dict):
        return None
    if meta.get('version') == MODEL_VERSION and meta.get('embedder') == EMBEDDER:
        return 'sface'
    if meta.get('version') == 2:
        return 'lbph'
    return None


def make_engine(cfg, model_path=None):
    """The engine for this drive.

    A drive enrolled by version 10 holds an LBPH template. It is opened with the LBPH matcher
    (the only one that can verify it); when the configuration asks for the embedding matcher,
    `upgrade_to` is set so that the application can offer a re-enrolment after the next unlock.
    Without the embedding models everything falls back to LBPH."""
    want = cfg.get('matcher', 'sface')
    have = template_kind(model_path)
    if have == 'lbph' or not available() or (have is None and want == 'lbph'):
        engine = FaceEngine(cfg, model_path)
        engine.upgrade_to = 'sface' if (have == 'lbph' and want == 'sface' and available()) else None
        return engine
    engine = DeepEngine(cfg, model_path)
    engine.upgrade_to = None
    return engine
