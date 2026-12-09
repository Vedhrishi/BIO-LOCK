# BioLock SSD

[![tests](https://github.com/Vedhrishi/BIO-LOCK/actions/workflows/tests.yml/badge.svg)](https://github.com/Vedhrishi/BIO-LOCK/actions/workflows/tests.yml)

Face-recognition lock for **external drives** (USB flash drives, external SSD/HDD, SD cards). The app lives on
the drive and keeps a `SecureVault` folder **encrypted** while the drive is locked. It opens the folder only after
the enrolled face has passed three liveness steps and a face match. Windows desktop app: Python, OpenCV, Tkinter.

Authors: Ejjigani Sai Karthik, Gatta Tejasree, Pasupuleti Vedh Rishi
(CMR Technical Campus, Department of CSE · CSE-E · R-22)

## How it works

Every unlock runs four steps in order. A frame only counts if exactly one face is in it.

1. **Presence.** The picture inside the face box has to change from frame to frame (you are asked to move your
   head gently). Measured on block-averaged pixels so that camera noise does not count as movement.
2. **Blink.** Two blinks: the eyes are seen, disappear for a few frames, and come back, while the head stays
   where it is and the picture changes mainly around the eyes.
3. **Head movement.** The face moves 10 % of its width to the left, then to the right.
4. **Face match.** YuNet finds five landmarks in the detected face, the face is aligned, and SFace turns it into
   a 128-number embedding (both networks from the OpenCV Zoo, run by OpenCV, used as published). The score is
   100 x the cosine similarity to the average of the enrolled embeddings. The **median of 15 frames** must reach
   **55**, and so must the frames seen during the blink step, so the liveness steps and the match belong to the
   same face. The score is a similarity, not a probability.

   The LBPH matcher of version 10 (Haar detection, eye alignment, Tan-Triggs, LBPH radius 5, 8 neighbours, 6x6
   grid, threshold 35) is still in the code (`matcher = 'lbph'`) and opens drives enrolled by version 10.

Other behaviour:

- One enrolled face per drive: 100 quality-checked samples; only embeddings are stored, no images.
- **Passive anti-spoofing score (recorded, not enforced).** If the optional model file is present, a
  pretrained network (AENet, released by the authors of the CelebA-Spoof dataset; not trained here) looks at
  five of the match frames (in one pass, when the decision is made) and estimates whether the face is a print, a screen or a mask. By default the
  score is only written to the attempt log. `"antispoof": "enforce"` in `config.json` makes it reject (such a
  rejection is not counted as a failed match); `"off"` switches it off. See "What has not been measured".
- **Encrypted vault.** When the drive locks, every file in `SecureVault` is sealed into `SecureVault.locked`
  (X25519 key agreement, HKDF-SHA256, ChaCha20-Poly1305; file names are encrypted too) and the plain folder is
  removed. Sealing needs only the public key, so a drive pulled out while open is sealed at the next start.
- **Recovery code.** The vault's private key is stored twice: under a 25-character recovery code (scrypt) that is
  shown once after enrolment and never stored, and under Windows DPAPI for the PC and Windows account used. On
  another PC the face match is followed by the recovery code, once; that PC then gets its own entry.
- A key file ties the enrolment to its drive (template, drive identifier and volume serial number, PBKDF2-SHA256
  with 600,000 iterations, Fernet). A swapped template or a copy on another drive does not unlock.
- A drive enrolled by version 10 opens with its old enrolment. After the unlock BioLock offers to renew the
  enrolment, which switches it to the embedding matcher and starts encrypting the vault; nothing is lost if
  that is skipped or fails.
- Five failed face matches erase the enrolment and the vault. Liveness time-outs are not counted, but repeated
  ones cause a waiting period.
- The vault locks itself after 5 minutes without activity, and when the app starts.
- Audit log of enrolments, unlocks, failures and wipes.

### External drives only

BioLock refuses to run from an internal drive: *"This cannot be used to lock an internal drive, as it would
endanger the storage components of the system."* A drive counts as external only if Windows reports it as
removable, or as fixed but attached over USB, FireWire, SD or MMC. Anything else, including anything unknown,
is treated as internal.

## Run it

**Packaged app** (no Python needed, 64-bit Windows 10/11): copy `BioLock.exe`, or the `BioLock_Fast` folder, to
an external drive and start it there. SmartScreen may warn because the program is not code-signed: *More info*,
then *Run anyway*. `BioLock.exe --selftest report.json` checks an installation without using the camera.

**From source** (Python 3.11 or 3.12, Windows, a webcam):

```bash
pip install -r requirements.txt
python main.py
```

From source the external-drive check is off, so the code can be developed on an internal disk;
`BIOLOCK_ENFORCE_EXTERNAL=1` switches it on.

**Build the exe and the archives:**

```bash
pip install -r requirements.txt -r requirements-dev.txt
python build.py
```

## What has been measured

`python evaluate.py` produces every number in [`docs/RESULTS.md`](docs/RESULTS.md). In short:

<!-- results:start -->
**Identity verification, embedding matcher (shipped since version 11)**, test halves of two public face datasets, through the app's own front end, threshold chosen on the development halves. One photograph per decision, gallery of K photographs:

|  | Olivetti / ORL (controlled) | LFW (unconstrained) |
|---|---|---|
| Equal-error rate | 0.00 % | 0.47 % |
| Impostor photographs accepted at the shipped threshold (55) | 0 of 12,960 (95 % upper bound 0.03 %) | 0 of 13,950 (95 % upper bound 0.03 %) |
| Genuine photographs rejected at the shipped threshold | 0 of 510 (95 % upper bound 0.7 %) | 0.9 % (0.2 to 1.7 %) |
| Equal-error rate when the median of 5 photographs decides | 0.00 % | 0.00 % |

- The two networks (YuNet, SFace from the OpenCV Zoo) were trained by their authors on other data and are used unchanged. LFW is a common test set for such networks: this checks the shipped pipeline, not how the network generalises, and it says nothing about photographs or screens held up to the camera.

**LBPH matcher of version 10** (still selectable), same halves. Parameters were chosen on the development halves only. One photograph per decision, enrolment emulating the app's 100 frames, 95 % intervals in brackets:

|  | Olivetti / ORL (controlled) | LFW (unconstrained) |
|---|---|---|
| Equal-error rate | 2.5 % | 18.4 % |
| Impostor photographs accepted at the shipped threshold (35) | 1.47 % (0.47 to 2.76 %) | 0.47 % (0.28 to 0.69 %) |
| Genuine photographs rejected at the shipped threshold | 3.3 % (1.2 to 6.5 %) | 50.1 % (44.9 to 55.8 %) |
| Equal-error rate when the median of 5 photographs decides | 0.0 % | 6.8 % |
| Equal-error rate, version 9 matcher -> version 10 (gallery of K photographs) | 6.7 % -> 3.0 % | 25.3 % -> 19.9 % |

- The matcher works on controlled photographs and rejects about half of the genuine ones on unconstrained press photographs at this threshold. A webcam session is closer to the controlled case, but that has not been measured.
- On the test halves none of the other weightings tried has a lower equal-error rate than the shipped weights on both datasets. The weighted fusion described in the manuscript is not supported by these measurements.
- **Simulated sessions** (animated photographs of the test halves, not people; embedding matcher): a motionless photograph of the enrolled person was accepted in 0 of 93; a trembling one that never blinks in 0 of 93; liveness done by one face and the match by another in 0 of 66; the same with the identity binding switched off in 58 of 66; another person performing all cues in 0 of 204; an unseen photograph of the enrolled person performing all cues in 139 of 144 sessions.
- The eye check that the blink step depends on did not see the open eyes steadily in 62 of 397 photographs tried (16 %). Whether that also happens with a webcam has to be found out in the live trials.
- **Passive anti-spoofing network** (pretrained AENet of the CelebA-Spoof authors, nothing trained here; 4,339 available images of that dataset's test set, test half): at the threshold 0.05, 0.71 % of the attack images were accepted and 1.22 % of the live images rejected. On live photographs from another source (LFW) it rejected 55.9 %, so it is **recorded in the log only** and does not decide; no attack-detection rate is claimed for the application.
- **Speed** on a 11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz: 14 ms per frame in the blink step and 36 ms per frame while matching; 462 MB of memory.
<!-- results:end -->

## What has not been measured

Liveness and presentation attacks with real people and real attack material. No presentation-attack detector
was trained for this project. The pretrained anti-spoofing network was measured on the available part of its own
dataset's test set, where it works well, and on live photographs from another source, where it rejected more
than half of them (`docs/RESULTS.md` section 7). Its score therefore does not decide anything until live trials
show at which threshold, if any, it is useful with a webcam. The simulated sessions in
`docs/RESULTS.md` use animated photographs; they show that the session logic stops a photograph that does not
blink and that the steps are tied to one face, nothing more. A replayed video of the enrolled person that shows
the blinks and the head movement is **not** stopped by these cues. The protocol for the live trials is in
[`docs/TESTING_GUIDE.md`](docs/TESTING_GUIDE.md); each attempt is logged, and

```bash
python experiments/summarize_live_logs.py
```

turns the log into FAR, FRR and per-attack tables, and `python experiments/trial_report.py` files them with the
untouched log and its hashes as a dated evidence folder. The study is pre-registered: its protocol
([`docs/STUDY_PROTOCOL.md`](docs/STUDY_PROTOCOL.md)), the settings and the analysis code are frozen with
`python tools/freeze_protocol.py` before the first trial, and the report lists every deviation from that freeze. Three liveness thresholds were set from simulation and still
have to be confirmed by those trials.

## Tests

```bash
python -m unittest discover -s tests -t .
```

<!-- tests:start -->203 tests.<!-- tests:end --> They use drawn faces and fake cameras, so they run without a webcam, a dataset or a network connection.
They check that the software behaves as described, not how well it recognises people.

## What the encryption protects, and what it does not

| Situation | Protected? |
|---|---|
| The drive is lost or stolen while locked | Yes. The files are encrypted; reading them needs the recovery code (the DPAPI entry only works for the PC and Windows account that made it). |
| Someone copies the drive while locked and tries offline | Yes, as far as the recovery code is kept secret (125 random bits, scrypt). |
| Someone sits at your PC, logged in as you | Only by the face check, which is a convenience gate: software running in your account could ask DPAPI for the key without the app. |
| The vault is open | No. While unlocked the files are ordinary files in `SecureVault`; any program can read them. Lock when you are done (it also happens after 5 idle minutes). |
| A replayed video, a mask or a deepfake of you at the camera | Not established. The liveness cues are simple and are not stopped by a replay that shows them, and the anti-spoofing score is only recorded; see above. |
| Someone edits the files on the drive (attempt counter, template, key) | Tampering with the template or key makes unlocking fail; resetting the attempt counter is possible. |

Deleting the plain files at lock time is best effort on flash memory: it does not guarantee that the old blocks
are overwritten.

## Limitations

- Face recognition uses pretrained networks as published; nothing was trained or fine-tuned on this project's
  data. Their behaviour on people unlike their training data is not known from this work.
- The liveness cues are simple. They do not resist a replayed video, a 3-D mask or a deepfake. The pretrained
  anti-spoofing network is only recorded, because it has not been validated with a webcam.
- The anti-spoofing model file is licensed by its authors for non-commercial research and education only; the
  MIT licence of this project does not cover it (`biolock/models/README.md`).
- Windows only, 64-bit, not code-signed.
- Version 11 has so far only been run against simulated cameras. The first runs with a real webcam and a real
  USB drive are part of the live trials.

## Project layout

```
main.py                 launcher (also: --selftest)
biolock/                the application
  ui.py                 window
  controller.py         what an attempt's outcome does to the drive
  session.py            presence -> blink -> head -> face, frame by frame
  engine.py             detection, alignment, LBPH template and matching (version 10 matcher)
  deep.py               embedding matcher (YuNet + SFace) and the choice of matcher per drive
  antispoof.py          optional passive anti-spoofing network (score recorded per attempt)
  models/               the ONNX networks and their licences (README.md there)
  liveness.py           motion, blink and head-movement detectors
  camera.py             camera access on worker threads
  cryptvault.py         vault encryption, recovery code, key slots
  vault.py, storage.py  key file; files kept on the drive
  metrics.py            attempt log, FAR/FRR arithmetic
  sim.py                animated photographs for tests and simulations
  winutil.py            Windows specifics (attributes, drive type, DPI)
experiments/            benchmarks, simulation, performance, live-log summary
tools/                  conversion of the anti-spoofing checkpoint to ONNX
evaluate.py             runs all of them and writes docs/RESULTS.md
build.py                builds the exe and the archives
tests/                  unit tests
research/               the parameter search behind the matcher
docs/                   RESULTS, STUDY_PROTOCOL, TESTING_GUIDE, SESSION_SHEET, PAPER_ALIGNMENT, EXPERIMENTS, HISTORY
protocol/               the frozen study protocol (FREEZE.json, written by tools/freeze_protocol.py)
results/                raw output of evaluate.py
```

## History

The original source was lost and version 9 was rebuilt from a compiled build. Version 10 is a rewrite;
version 11 adds the encrypted vault and the embedding matcher. What changed and why is in
[`docs/HISTORY.md`](docs/HISTORY.md).

Licensed under the MIT License, except the optional anti-spoofing model file, which keeps its authors'
non-commercial research licence (`biolock/models/README.md`).
