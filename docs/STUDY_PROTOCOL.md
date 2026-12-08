# Study protocol: live evaluation of BioLock 11

This protocol is written, and frozen with `python tools/freeze_protocol.py`, **before** the first trial. The freeze
stores the SHA-256 of this file, of the application code and models, and of the analysis scripts, together with
the application's settings; its commit date on GitHub shows that none of them were chosen after seeing the data.
`experiments/trial_report.py` checks the trials against the freeze and lists every deviation in its report.
Changing anything below after the freeze is allowed only as a new, dated freeze, and the report then says which
trials belong to which.

**Version 2, 2026-12-08.** The first freeze of this protocol (frozen 2026-12-08 22:31 +05:30, committed in `9444711`)
was withdrawn **before any trial was made**: the two cameras were still disabled in Windows at that time. Changes:
trials per enrolled participant reduced from 150 to 100 (20 instead of 30 of each kind; 300 instead of 450 in
all) so that the study fits the time the team has; enrolment camera fixed; the resolution of the phone camera is
recorded instead of assumed. Nothing else was changed.

## 1. Questions

1. How often does the application accept the enrolled person, and how often another person, when both use it
   live in front of a webcam? (primary)
2. How often do a printed photograph, a photograph on a screen, and a replayed video of the enrolled person
   unlock the drive? (primary)
3. Where do attempts stop (presence, blink, head movement, match), and how long does an attempt take? (secondary)
4. Does the recorded score of the pretrained anti-spoofing network separate live attempts from attacks with a
   webcam, and at which threshold? (secondary; the network does not decide during the study)

## 2. Expectations, stated in advance

- Impostor attempts: accepted rarely; the embedding matcher accepted 0 of 13,950 impostor photographs on LFW.
- Printed photograph held still: stopped by the presence or blink step in most attempts.
- **Replayed video showing blinks and head movement: expected to pass the liveness steps and be accepted** in
  most attempts, because the cues cannot distinguish it from a person. Reported whatever the outcome.
- Genuine attempts: accepted in most attempts; the blink step is the expected main cause of rejections (the eye
  check did not see open eyes steadily in 16 % of dataset photographs in simulation).

**Known limits of this design, stated now:** the three participants are the authors. They know how the
application works and are not independent of the result, and three people do not describe users in general.
The rates measure how the application behaves for these three people with these two cameras, and are reported
as such. Impostors are only two people per enrolled participant, so the impostor rate says little about
look-alikes. With 20 trials of a kind per participant (60 pooled), 0 errors still allows a true rate of about
16 % per participant and 6 % pooled (upper 95 % Wilson limit).

## 3. Design

| Item | Value |
|---|---|
| Application | BioLock 11.0 from the frozen commit, packaged `BioLock.exe` or `BioLock_Fast`, run from an external drive |
| Settings | the shipped defaults (recorded in the freeze); no `config.json` next to the program |
| Enrolled participants | 3: the three members of the project team (codes P1, P2, P3). Each has their own external drive, enrols once on it at the start of their first session, with camera 1 (the built-in webcam), and so has their own log |
| Other participants (impostors) | the other two team members: for each enrolled participant, 10 impostor trials by each of the other two (5 per day, one impostor on each camera; they swap cameras on the second day) |
| Per enrolled participant | 20 genuine, 20 impostor, 20 printed photograph, 20 photograph on a phone, 20 replayed video (100 trials; 300 in all) |
| Sessions | two days per enrolled participant; every block is split evenly over the two days (10 of each kind per day) |
| Conditions | normal room light for all trials; no second lighting condition |
| Cameras | two, each used for half of every block (10 of each 20; 5 per day): camera 1, the laptop's built-in camera (Windows name "HD Webcam"), and camera 2, a phone used as a webcam through the Camo application. The application asks each for 640x480; the size it actually delivers is written by the application into the camera column of every log row and on the session sheet, together with the laptop and phone models |
| Attack material | photograph of the enrolled participant taken with a team member's phone (model written on the session sheet), printed at A4 on plain office paper; the same photograph shown full screen on that phone; video of 20 s recorded with that phone showing two blinks and a head movement left and right, played full screen on it. When the phone camera (Camo) is in use, the attack is shown on a different phone, also written on the sheet |
| Order | per participant and day: genuine, then impostor, then attacks, in blocks; within each block the two cameras take turns (5 trials each per day), and the camera used first, as well as the order of the attack blocks, alternates between the two days |
| Testing switches | Testing mode on, "Do not count failed matches" on, so that rejected trials do not wipe the enrolment |

The number of trials is fixed in advance. The study is not stopped early, and trials are not added because of
the results.

## 4. What counts as an attempt and as an outcome

- Every attempt started with a trial label set counts, including time-outs; a time-out is a rejection.
- An attempt counts as accepted only if the application unlocked (outcome `accept`).
- **No attempt is removed afterwards.** If something went wrong (a wrong label, a second person in the picture, a
  crash), the person running the session writes the time and the reason on the session sheet during the session,
  before looking at the outcome. Such attempts are reported in a separate table, never dropped silently.
- Enrolments are not trials.

## 5. Analysis (fixed now, run unchanged afterwards)

`python experiments/trial_report.py --participants 3 --csv P1=<log of P1> P2=<log of P2> P3=<log of P3>`, which
keeps each log unedited and runs `experiments/summarize_live_logs.py` on their concatenation:

- FRR = genuine attempts not accepted / genuine attempts; FAR = impostor attempts accepted / impostor attempts;
  for each attack kind, attacks accepted / attacks of that kind. Each with its 95 % Wilson interval. FAR and the
  attack rates are read from the `impostor` and `attack_*` rows of the per-label tables; the "FAR" column of the
  overall and per-group tables counts impostors and attacks together and is reported only under that name.
- Rates per enrolled participant and per camera as well as pooled, so that one participant or one camera cannot
  dominate unnoticed.
- Where attempts stopped, per trial label; time to decision; recorded spoof score per trial label.
- No other threshold is reported as the result. The threshold sweep that the summary prints is labelled as
  exploratory.

## 6. What will be reported

All of section 5, for all attempts, whatever the results, with the number of participants, days, camera, light,
and every deviation that the report lists. The evidence folder (log, tables, report, hashes), the session sheets
and a record that consent was given are kept. Participants are named only by codes.

## 7. Participants and consent

Adults who agree in writing to the consent text of `docs/SESSION_SHEET.md`. No images of participants are
stored by the application; the enrolment template is erased (Wipe & reset) after the study.
