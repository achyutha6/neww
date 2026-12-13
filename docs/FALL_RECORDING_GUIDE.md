# Recording safe test clips for the fall monitor

The fall monitor has only been evaluated on SYNTHETIC skeletons. Real clips make the
numbers in `outputs/eval/results.md` (section H, "REAL labelled clips") meaningful. This
guide explains how to record them **without anyone actually falling**.

## Safety first (read before recording)

- **Never perform or stage a real fall.** No dropping, tripping, slipping or letting go.
- Use a **controlled lowering**: the actor sits down onto a thick exercise or crash mat, then
  rolls to lying, supporting themselves with their hands the whole time. It should look
  like slow-motion lying down, made a little faster only if it remains fully controlled.
- A **second person (spotter)** stands next to the actor at all times, ready to support them,
  and stops the recording if anything feels unsafe.
- The actor must be fit and willing; anyone with balance problems, osteoporosis, recent
  injury, pregnancy or dizziness must not act. Older adults should not be the actors.
- Clear the area: no furniture edges, hard floors without a mat, cables or pets.
- Get **written consent** from everyone who appears on camera, and keep the clips private
  (do not upload them). Delete them when they are no longer needed.

Because a lowering is slower than a real fall, the monitor may classify some clips as
"deliberately lying down" (no alarm). That is a known limit of testing safely, and it should
be reported, not hidden by changing thresholds until the clips pass.

## What to record

Webcam at the same place it will be used (about 2 m high, whole room in view, the whole body
visible). Each clip 20-90 s, 640x480 is enough. Useful clips:

| clip | what happens | expect_alarm |
|---|---|---|
| lowering_stay | controlled lowering onto the mat, then lie still (spotter beside) | true |
| lowering_get_up_10s | controlled lowering, get up within ~10 s | false |
| lowering_wave | controlled lowering, then both arms raised above the head for 3 s | false |
| sit_chair_fast | sit down on a chair briskly | false |
| bend_pick_up | bend to pick up an object | false |
| lie_down_slow | lie down slowly on a sofa or mat | false |
| walk_out | walk out of the camera view | false |

The evaluation keeps the last frame and lets the clock run on after a clip ends, so a clip
of a person lying on the mat does not have to last 60 s: 20 s of lying is enough.

## Labels

Put each video and a label file with the same name into `data/labeled/falls/`:

```
data/labeled/falls/lowering_stay.mp4
data/labeled/falls/lowering_stay.json
```

```json
{"fall_t": 6.5, "expect_alarm": true, "notes": "controlled lowering onto mat, spotter present"}
```

- `fall_t`: seconds from the start of the clip when the lowering starts (null if none).
- `expect_alarm`: whether the monitor should end in an alarm if nobody helps.

Then run `python scripts/evaluate.py --falls-only`. Each clip is processed with the real
pose model (YOLOv8n-pose) and reported separately as REAL in section H; the clips are
never used for training. Videos under `data/labeled/` are git-ignored (`*.mp4`, `*.mov`); do not
commit or share recordings of people.

## Disclaimer

This is an assistive aid, not a medical device. It can miss falls and can raise false
alarms; it needs the whole body in view and the consent of anyone filmed.
