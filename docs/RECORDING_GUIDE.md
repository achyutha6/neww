# Recording guide: real tea-making clips

Real clips turn the synthetic-only results into real ones. Record **5 to 10 clips** of
yourself (or volunteers, with their consent) making tea, then annotate them. Running
`python scripts/evaluate.py` picks them up automatically from `data/labeled/make_tea/`.

## 1. Setup

| Item | What to do |
|---|---|
| Camera | Phone or webcam on a tripod or a stack of books, **facing you across the table**, about 1.5–2 m away, roughly at chest height and tilted slightly down. Keep it still for the whole clip. |
| Framing | Your **upper body, head and both hands** must be visible all the time, plus the whole table top with every object. Leave some margin around the objects. |
| Orientation | Landscape. 720p or 1080p at 25–30 fps is plenty (the pipeline resizes to 640 px wide and samples 15 fps). |
| Lighting | Even, bright light from the front or side. Avoid a window behind you (backlight) and strong shadows over the hands. |
| Background | Plain and uncluttered. Remove unrelated cups, bottles and bowls from view, since the detector will track them. |
| Clothing | Short or rolled-up sleeves help the hand tracker. Avoid gloves. |
| Safety | Use **warm, not boiling, water** for recordings. |

## 2. Objects and where to put them

Place them as in the synthetic scene, with the same layout for every clip if you can:

- **Kettle** on your right side (the detector sees it as a *bottle*; a jug or flask works too).
- **Cup or mug** in front of you, in the middle.
- **Spoon** next to the cup on your left.
- **Tea** in a bowl or open container (tea bags or loose tea), and **sugar** in a second bowl,
  both further to your left. If you use a tea bag, still use the spoon to move it.

## 3. What to do (one clip = one session, about 30–60 s)

Move at a natural, slightly deliberate pace. Pause about one second between steps with your
hands on the table. **Do not talk over the actions**; if you want, say the step name *before*
doing it (for example "pour"), which makes annotation easier.

| Step | Action | Visible evidence the system looks for |
|---|---|---|
| 1. Pour | Pick up the kettle, hold it **above and beside the cup**, pour for 2–3 s, put it back. | hand holding the kettle; kettle above the cup |
| 2. Add tea | Pick up the spoon, dip it into the tea container, move it into the cup, tip it. | spoon held; spoon goes container → cup |
| 3. Sugar/milk (optional) | Dip the spoon into the sugar bowl, move it into the cup. | spoon container → cup again |
| 4. Stir | Stir in small circles inside the cup for 3–4 s, then put the spoon down. | spoon in cup; repetitive circular hand motion |
| 5. Drink/serve | Lift the cup to your mouth and hold it there for 2 s, then put it down. | cup held near the face |

Record these variants:

- **3–5 normal sessions** (all steps in order).
- **1–2 with a skipped step** (for example, no stirring).
- **1–2 out of order** (for example, add tea before pouring).
- **1 without sugar** (the optional step left out).

## 4. Annotation file

For every `clip.mp4` create `clip.json` next to it with the activity segments (seconds) and
which tea step each segment completes:

```json
{
  "segments": [
    {"activity": "idle",              "start_s": 0.0,  "end_s": 1.5},
    {"activity": "picking_up_object", "start_s": 1.5,  "end_s": 3.0},
    {"activity": "pouring",           "start_s": 3.0,  "end_s": 6.0, "step": "pour"},
    {"activity": "placing_object",    "start_s": 6.0,  "end_s": 7.5},
    {"activity": "adding_ingredient", "start_s": 9.0,  "end_s": 13.0, "step": "add_tea"},
    {"activity": "stirring",          "start_s": 15.0, "end_s": 19.0, "step": "stir"},
    {"activity": "drinking",          "start_s": 21.0, "end_s": 24.0, "step": "drink"}
  ]
}
```

Activity labels must come from `configs/activities.yaml`: `pouring`, `adding_ingredient`,
`stirring`, `drinking`, `picking_up_object`, `placing_object`, `idle`. Time not covered by a
segment counts as `idle`. Step ids come from `configs/tasks/make_tea.yaml`: `pour`, `add_tea`,
`add_sugar`, `stir`, `drink`. A free video player that shows the current time (VLC: *View →
Status bar*) is enough for annotation.

## 5. Use the clips

```
data/labeled/make_tea/session01.mp4
data/labeled/make_tea/session01.json
...
python scripts/build_dataset.py        # adds real windows to the classifier data
python scripts/train_classifier.py     # retrains on synthetic + real
python scripts/evaluate.py             # section F reports real-clip results separately
```

Real-clip runs need the detector and hand-model weights (downloaded on first use; or run
`python scripts/prefetch_models.py`). Keep the clips private: `.gitignore` excludes them.

## 6. Brushing teeth and taking medicine

The same setup works for the two other routines (a bathroom shelf or table in view, hands and
objects visible, even light):

| routine | steps (ids) | activities to annotate | notes |
|---|---|---|---|
| Brush teeth (`brush_teeth`) | `take_brush`, `brush`, `put_back` | `picking_up_object`, `brushing_teeth`, `placing_object` | `toothbrush` is a standard detector class; brush with a dry brush for the recording if you like |
| Take medicine (`take_medicine_reminder`) | `pour_water`, `take_pill`, `drink` | `pouring`, `taking_pill`, `drinking` | use a **sweet or a vitamin, never extra medicine**, for a "second dose" clip; a pill bottle is seen as a *bottle*, a jug as a *vase* |

Put the clips in `data/labeled/brush_teeth/` and `data/labeled/take_medicine_reminder/` with the
same annotation format. For falls, see [FALL_RECORDING_GUIDE.md](FALL_RECORDING_GUIDE.md) (never a
real fall).
