# Study protocol: live evaluation of BioLock 11

This protocol is written, and frozen with `python tools/freeze_protocol.py`, **before** the first trial. The freeze
stores the SHA-256 of this file, of the application code and models, and of the analysis scripts, together with
the application's settings; its commit date on GitHub shows that none of them were chosen after seeing the data.
`experiments/trial_report.py` checks the trials against the freeze and lists every deviation in its report.
Changing anything below after the freeze is allowed only as a new, dated freeze, and the report then says which
trials belong to which.

Fill in the fields marked **[to decide]** before freezing.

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

## 3. Design

| Item | Value |
|---|---|
| Application | BioLock 11.0 from the frozen commit, packaged `BioLock.exe` or `BioLock_Fast`, run from an external drive |
| Settings | the shipped defaults (recorded in the freeze); no `config.json` next to the program |
| Enrolled participants | at least 5 **[to decide: number]**; each enrols once at the start of their first session |
| Other participants (impostors) | at least 3, each attempting against at least 2 enrolled participants |
| Per enrolled participant | 30 genuine, 30 impostor, 30 printed photograph, 30 photograph on a phone or tablet, 30 replayed video |
| Sessions | at least two days per enrolled participant; genuine trials split evenly over the days |
| Conditions | normal room light for all trials; **[to decide: a second lighting condition or none]** |
| Camera | **[to decide: model]**, 640x480 as opened by the application |
| Attack material | photograph taken with **[to decide: phone model]**, printed at **[size]** on **[paper]**; shown on **[device]**; video of 20 s recorded with **[device]** showing two blinks and a head movement left and right, played full screen |
| Order | per participant and day: genuine, then impostor, then attacks, in blocks; the order of the attack blocks rotates from day to day |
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

`python experiments/trial_report.py`, which runs `experiments/summarize_live_logs.py` on the untouched log:

- FRR = genuine attempts not accepted / genuine attempts; FAR = impostor attempts accepted / impostor attempts;
  for each attack kind, attacks accepted / attacks of that kind. Each with its 95 % Wilson interval.
- Rates per enrolled participant as well as pooled, so that one participant cannot dominate unnoticed.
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
