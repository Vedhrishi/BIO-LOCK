# Live trials

The scripts in `experiments/` measure the matcher on public photographs and run simulated sessions. They cannot
measure how the system behaves with real people, a real webcam and real attack material. That needs the trials
described here. Until they are done, no liveness or presentation-attack rate can be claimed.

## 1. What the app shows and logs

**Match score.** For every frame in the last step the app finds five landmarks in the face (YuNet), aligns it,
computes its SFace embedding and takes 100 x the cosine similarity to the average enrolled embedding. The
decision uses the **median of 15 frames**; it must reach **55**. The median score of the frames seen during the
blink step must reach 55 as well, so that the liveness steps and the match belong to the same face. The score is a
similarity, not a probability. (With the version 10 LBPH matcher, which still opens drives enrolled by version 10,
the score is the chi-square distance to the nearest enrolled sample mapped to 0-100, and the threshold is 35.)

The log columns keep their names for both matchers: with the embedding matcher `lbph` holds the match score,
`lbph_distance` holds 1 - cosine, and `hist`, `template` are 0. The `matcher` and `min_conf` columns say which
matcher and threshold produced a row.

**Log.** Each attempt adds one row to `logs/attempts.csv` next to the app:

| Column | Meaning |
|---|---|
| `trial_label`, `lighting_condition`, `movement_condition` | what you set in Testing mode |
| `outcome` | `accept`, `reject`, `timeout`, `cancelled` |
| `failed_stage` | `presence`, `blink`, `head`, `match`, `key`, or empty when accepted |
| `score`, `live_score` | median match score of the 15 match frames / of the blink-step frames |
| `spoof_score` | median spoof probability (0-1) of the passive anti-spoofing network over five match frames; empty if the model file is absent, the check is off, or the attempt did not reach the match. Recorded only: it does not change the outcome unless `antispoof` is `enforce` |
| `lbph`, `hist`, `template`, `lbph_distance` | medians of the three component scores and of the raw distance |
| `presence_pass`, `blink_pass`, `head_pass`, `liveness_pass` | which liveness steps were completed |
| `motion_avg`, `blinks` | the presence measure and the number of blinks counted |
| `blink_frames`, `eyes_seen_frames` | frames of the blink step, and in how many the eye check saw open eyes |
| `dropouts_moved`, `dropouts_not_local`, `dropouts_length` | times the eyes disappeared but no blink was counted: the head moved, the picture changed everywhere (or not at all), the gap was too short or too long |
| `faces_0`, `faces_1`, `faces_multi` | detection passes with no / one / several faces |
| `latency_ms`, `proc_ms`, `fps`, `cpu_percent`, `mem_mb` | time to decision, processing per frame, cost |
| `counted` | 1 if the attempt counted towards the lock-out |

Nothing is logged per frame, and no image is stored.

## 2. Before you start

0. **Freeze the protocol first.** Fill in `docs/STUDY_PROTOCOL.md`, run `python tools/freeze_protocol.py`, then
   commit and push `protocol/FREEZE.json`. Trials logged before that commit are reported as not part of the study.
1. Copy the app to an external drive and run it there. Pick the camera that shows your face in colour (a laptop's
   infrared camera is listed as "greyscale / infrared": do not use it).
2. Enrol in the light you normally work in. Follow the prompts until 100 samples are captured. Write down the
   recovery code that is shown afterwards; it is not stored anywhere.
3. Unlock once. Tick **Testing mode**, then **Do not count failed matches**. That switch can only be turned on
   while the vault is unlocked; without it five rejected trials erase the enrolment. Lock the vault again.
4. Write down the camera, the room, the lighting and who took part.

## 3. First check: do the liveness steps work for the enrolled person?

Three thresholds were set from simulated sessions only (`motion_thresh`, `blink_local_ratio`,
`blink_min_change`, see `docs/RESULTS.md` section 3). Check them before collecting numbers:

- **Presence.** Watch "Motion" under *Live signals*. Sitting still it should stay below the threshold shown next
  to it; moving your head gently from side to side should take it above within a second or two.
- **Blink.** Hold still and blink slowly. Each counted blink gives a short beep and raises the counter.
- **Head.** Move left until the prompt changes, then right.

Do ten genuine attempts. If a step regularly fails for a live person, note what you saw and report it rather
than changing a threshold by feel. The log helps: `motion_avg` for presence; for blinks, `eyes_seen_frames`
close to `blink_frames` with no drop-outs means the eye check never lost the eyes, a low `eyes_seen_frames` means
it does not see them reliably, and the three `dropouts_*` columns say why eyes that disappeared and came back
were not counted as a blink.

Thresholds are changed in `biolock/config.py`, from source, and every change has to be stated together with the
trials that justify it.

## 3a. Check the encrypted vault (once)

These are functional checks, not measurements; note what happened.

1. **Locking encrypts.** Put a few files in `SecureVault` (one large, one in a sub-folder), lock. `SecureVault`
   disappears and `SecureVault.locked` holds one file per vault file with a random name. Unlock: the files are
   back, unchanged.
2. **A file that is open elsewhere.** Keep one vault file open in another program and lock. The app should warn
   that it could not be encrypted; close the program, lock again, the warning should not come back.
3. **Pulled out while open.** Unlock, remove the drive without locking, plug it back in, start the app: the vault
   is sealed again at start-up (no face needed for that).
4. **Another PC or Windows account.** Unlock there: after the face match the app asks for the recovery code once.
   A wrong code is refused; the right one opens the vault, and the next unlock on that PC does not ask again.
5. **A drive enrolled by version 10.** It unlocks with the old enrolment (threshold 35), and afterwards the app
   offers to renew the enrolment. Renew it, write down the new recovery code, lock: from now on the vault is
   encrypted and the match uses the embedding matcher. Skipping the offer must leave the drive as it was.

## 4. Trials

Set **Trial label**, lighting and movement before each attempt, then press *Unlock with face ID*.

| Trial label | What is presented | Suggested number |
|---|---|---|
| `genuine` | the enrolled person, live | 30 or more, on more than one day |
| `impostor` | other people, live (at least 3 people) | 30 or more |
| `attack_photo` | a printed photograph of the enrolled person: held still, moved by hand, with the eyes covered and uncovered | 30 or more |
| `attack_phone` | the photograph on a phone or tablet screen, same variations | 30 or more |
| `attack_replay` | a video of the enrolled person blinking and moving, played on a screen | 30 or more |

Notes:
- After an accepted genuine trial the vault is open: lock it before the next trial.
- A trial that ends in a time-out is a rejection. It is logged with the step it stopped at.
- The replay attack matters most. The blink, motion and head cues do not tell a replayed video from a person;
  expect it to pass the liveness steps if the video shows them, and report what you measure.
- Repeat the genuine and impostor trials in a second lighting condition if you can.

## 5. Summary

```bash
python experiments/summarize_live_logs.py
```

It prints FAR and FRR with 95 % intervals, where each kind of trial stopped, the rates per lighting and movement
tag, what other thresholds would have given (from the logged scores), and the cost per attempt.

If the anti-spoofing model file is present, the summary also lists the recorded `spoof_score` per kind of trial:
how many genuine attempts the passive check would have turned away at the shipped threshold (0.05), and how many
photo, phone and replay attempts it would have caught. On photographs from outside its training data the network
rejected more than half of the live faces (`docs/RESULTS.md` section 7), so look at the genuine row first. Only
switch `"antispoof": "enforce"` on in `config.json` if the genuine attempts with your camera stay below the
threshold; otherwise leave it recording, or choose `antispoof_max` from your own trials and say so in the report.

## 5a. Evidence folder

```bash
python experiments/trial_report.py --participants 6 --camera "model" --place "room, lighting"
```

When each enrolled participant has their own drive (and so their own log, `logs/attempts.csv` in the folder
that holds the program on that drive), give every log with a code:

```bash
python experiments/trial_report.py --csv P1=E:/BioLock_Fast/logs/attempts.csv P2=F:/BioLock_Fast/logs/attempts.csv ...
```

The logs are copied unedited as `attempts_P1.csv`, ...; the tables are computed from their concatenation
(`attempts.csv`, with a `participant` column) and include the rates per participant and per camera.

This copies the log, the summary and a report into `evidence/live_trials/<date>/` together with a manifest
holding the SHA-256 of each file, so the tables can be traced to the log and the log can be shown to be
unaltered. The report lists what the log lacks compared with the numbers of section 4 (too few trials of a kind,
one day only, no attack trials). A folder is never overwritten. Fill in `docs/SESSION_SHEET.md` during each
session and keep it and the consent forms with the folder.

## 6. Reporting

- Report only what is in `logs/attempts.csv`, with the number of trials for every rate and the conditions.
- Give the interval, not just the rate. With 30 trials, 0 false accepts still allows a true rate of about 11 %.
- Say which app version and configuration produced the log (`app_version`, `min_conf` columns).
- "Failed face matches: x of 5" in the app is the lock-out counter, not the number of trials.
- Untick the testing switches when you have finished.
