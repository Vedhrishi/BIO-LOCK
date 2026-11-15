# Manuscript versus code

For `ICSCNA_298.docx`, "BioLock SSD: A Multi-Stage Biometric Authentication Framework for Secure Removable
Storage". The manuscript is not kept in this repository. The "Manuscript" column below comes from the check that
was made against it for version 9; read each line against the current text before editing. Every item has to be
true of both the shipped code and the paper before resubmission.

## 1. Where version 10 differs from what the manuscript describes

| # | Manuscript | Version 10 | What to do in the paper |
|---|---|---|---|
| 1 | Fused score C = 0.45 LBPH + 0.20 Hist + 0.35 Temp (Eq. 6, Table II) | The three scores are still computed, but the shipped weights are (1, 0, 0): LBPH alone. On the development data no weighting beat it, and the manuscript's weights were clearly worse (`RESULTS.md` sections 3 and 4) | Report the fusion as tested and not beneficial, or drop it. Do not claim that fusion "reduces dependence on a single recognition output" |
| 2 | LBPH radius 1, 8 neighbours, 8x8 grid | Radius 5, 8 neighbours, 6x6 grid | Update the parameters |
| 3 | Face crop from the detector box, histogram equalisation | Crop aligned on the eye positions (box geometry when the eyes are not found), Tan-Triggs illumination normalisation, 100x100 pixels | Describe the new preprocessing |
| 4 | "Histogram" score: correlation of grey-level histograms | Correlation of gradient-orientation (HOG) descriptors with the mean enrolled descriptor. The grey-level version was at chance | Correct the definition (it has weight 0 either way) |
| 5 | Threshold 40 on the fused score | Threshold 35 on a recalibrated 0-100 score (LBPH distance 60.6). Scores of versions 9 and 10 are not comparable | Update, and say how it was chosen (1 % single-photograph impostor rate on development data) |
| 6 | A frame at or above the threshold unlocks | The median of 15 frames must reach the threshold | Update the decision rule R |
| 7 | (not in the manuscript) | The frames seen during the blink step must match as well, so liveness and identity belong to one face | Add |
| 8 | Motion: mean absolute frame difference, threshold 0.03 over 20 observations | Same idea, measured inside one face box on 8x8 block-averaged pixels; threshold 0.009, window of 20, at least 10 observations. The old measure reacted to camera noise as much as to movement | Update the definition and the value, and say the value comes from simulation |
| 9 | Blink: eyes not detected for at least 2 frames, twice | Additionally the head must stay in place and the picture must change mainly in the eye band (ratio 2.5, minimum change 0.011) | Add the two conditions |
| 10 | Vault key derived from the enrolled face data | Derived from a digest of the whole template, a drive identifier and the volume serial number (PBKDF2-HMAC-SHA256, 600,000 iterations, Fernet: unchanged) | Update the description of stage K. Do not call the vault encrypted: the folder is hidden, the key file only detects tampering and copying |
| 11 | 5 failed attempts, then wipe | 5 failed face matches, then wipe. Liveness time-outs are not counted; repeated ones cause a waiting period | Make the wording precise |
| 12 | Detects removable drives | Refuses to run from internal drives | One sentence |
| 13 | Sections VI-VII read as if an evaluation had been run, without numbers | Measured matcher results on two public datasets, simulated sessions, timings (`RESULTS.md`). No live trials yet | See section 3 below |

## 1b. If the paper describes version 11

The manuscript describes the design of version 10 (LBPH, hidden vault). Version 11 changes two stages. Decide
which version the paper is about and keep the numbers apart: every figure in `RESULTS.md` says which matcher it
belongs to.

| # | Version 10 | Version 11 | What to do in the paper (only if it describes version 11) |
|---|---|---|---|
| 14 | Identity stage R: LBPH on aligned Tan-Triggs crops, threshold 35 | YuNet landmarks + SFace embedding (OpenCV Zoo networks, used as published, not trained or fine-tuned here), 100 x cosine to the enrolment centroid, median of 15 frames at least 55 | Describe the pretrained networks and cite them; say that nothing was trained; report `RESULTS.md` section 4 with its caveat (LFW is a common test set for such networks) |
| 15 | Vault: hidden folder; the key file only detects tampering and copying | Files encrypted while locked (X25519 + HKDF-SHA256 + ChaCha20-Poly1305 per file, names included); private key in a recovery-code slot (scrypt) and a per-PC DPAPI slot | Describe it as encryption at rest with the limits in the README threat-model table (not while unlocked; DPAPI is a convenience gate) |
| 16 | - | Drives enrolled by version 10 open with LBPH and are offered a renewed enrolment | Only if relevant |
| 17 | No presentation-attack network | Optional pretrained AENet (weights of the CelebA-Spoof authors, not trained here); its score is logged per verification and does not decide by default | If mentioned at all: as a pretrained third-party network, cited, with the subset result of `RESULTS.md` section 7 **and** the LFW finding next to it; not as a feature that stops attacks |

Liveness (presence, blink, head movement) and its thresholds are the same in both versions. Neither version has
a presentation-attack detector trained in this work, and in neither does such a detector take part in the
decision by default.

## 2. What still matches

Haar frontal-face detection; exactly one face per frame; 100x100 face crop; 100 enrolment samples; 2 blinks;
head movement of 10 % of the face width, left then right, baseline over 10 observations; face detection every
second frame during the liveness steps; PBKDF2-HMAC-SHA256 with 600,000 iterations and Fernet; application-level
wipe; 5-minute auto-lock; audit log.

In the code but, at the time of the version 9 check, not in the manuscript: camera and processing on worker
threads; the quality check on enrolment samples and the removal of the 10 % furthest from the mean face; time
limits (45 s for the liveness steps, 15 s for the match); one log row per attempt. Mention them if they are part
of the submitted system.

## 3. The evaluation sections

What the results support (all numbers are in `RESULTS.md`, generated by `python evaluate.py`):

<!-- wording:start -->
> To characterise the identity-verification stage independently of the camera, the matcher was run through the application code on two public datasets: LFW (the 62 people with at least 20 photographs; unconstrained) and Olivetti/ORL (40 people, 10 photographs each; controlled). Identities were divided into a development half and a test half. Score calibration, fusion weights and the acceptance threshold were chosen on the development halves; the test halves were used only to report.
> With an enrolment gallery that emulates the 100-frame enrolment and one photograph per decision, the equal-error rate on the test halves was 2.5 % (Olivetti) and 18.4 % (LFW). At the shipped threshold (35) the false-accept rate was 1.47 % (95 % interval 0.47 to 2.76 %) and 0.47 % (0.28 to 0.69 %), and the false-reject rate 3.3 % (1.2 to 6.5 %) and 50.1 % (44.9 to 55.8 %).
> A weighted fusion of the LBPH score with the histogram and template scores did not improve on LBPH alone: with the weights (0.45, 0.20, 0.35) the equal-error rate was 6.7 % and 24.3 %, against 3.0 % and 19.9 % for LBPH alone (gallery of K photographs).
> Compared with the earlier matcher (LBPH radius 1, 8x8 grid, histogram equalisation) the equal-error rate went from 6.7 % to 3.0 % (Olivetti) and from 25.3 % to 19.9 % (LFW) on the same detections.
> Liveness and presentation-attack performance were not measured with live subjects. Sessions built from animated photographs were used only to check the session logic: a motionless photograph of the enrolled person was accepted in 0 of 92; a trembling one that never blinks in 0 of 92; liveness done by one face and the match by another in 1 of 64; the same with the identity binding switched off in 39 of 63; another person performing all cues in 2 of 208; an unseen photograph of the enrolled person performing all cues in 104 of 147 sessions. A replayed video that shows the blinks and the head movement is not distinguished from a person by these cues.

Only if the manuscript is extended to the later version (it describes version 10): version 11 replaced LBPH by a pretrained face-embedding network (YuNet landmarks and SFace from the OpenCV Zoo, used unchanged; not trained for this work). On the same test halves its equal-error rate was 0.00 % (Olivetti) and 0.47 % (LFW); at its threshold (55) the impostor photographs accepted were 0 of 12,960 (95 % upper bound 0.03 %) (Olivetti) and 0 of 13,950 (95 % upper bound 0.03 %) (LFW), and the genuine photographs rejected 0 of 510 (95 % upper bound 0.7 %) and 0.9 % (0.2 to 1.7 %). LFW is a common test set for such networks, so these numbers are not evidence of generalisation.

Also only for version 11: a pretrained presentation-attack network (AENet with the weights released by the CelebA-Spoof authors; not trained for this work) was run inside the application code on the 4,339 available images of the CelebA-Spoof intra-dataset test set (51 subjects, split into a development and a test half). On the test half, at the threshold fixed on the development half (0.05), 0.71 % (0.42 to 1.22 %) of 1,824 attack images were accepted and 1.22 % (0.56 to 2.63 %) of 492 live images rejected. On 1,166 live photographs from another source (LFW) it rejected 55.9 %. This is an intra-dataset result on a subset; because the score did not transfer, the network is only logged by the application and no attack-detection rate may be stated for the system.
<!-- wording:end -->

What they do not support, and the paper must not say:

- any liveness-detection rate, presentation-attack detection rate or end-to-end FAR/FRR for live use;
- that the system resists replayed video (it does not; the simulated sessions show that an input with the cues
  is accepted);
- that the simulated sessions are experiments with people;
- that the vault of version 10 is encrypted (it is hidden; only version 11 encrypts it);
- that the anti-spoofing network was trained, fine-tuned or validated in this work, that its figures on the
  CelebA-Spoof subset are the system's attack-detection rate, or that they are the dataset's benchmark figures
  (4,339 of 67,170 test images; intra-dataset; 55.9 % of LFW live photographs rejected at the same threshold);
- that the version 11 matcher was trained or developed in this work, or that its LFW figures show how it
  generalises (the networks were trained by others; LFW is a common test set for them).

If the live trials of `TESTING_GUIDE.md` are run before resubmission, report them with the number of trials and
the interval for every rate.

## 4. Disclosure

The publisher's first concern was AI-generated content. If an AI assistant wrote or substantially edited the
manuscript, the code or the documentation, IEEE requires that to be stated in the acknowledgements. State it, and
make sure every number in the paper can be traced to a file in this repository.
