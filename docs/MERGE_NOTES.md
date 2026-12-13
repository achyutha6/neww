# Merge notes: hbu-assistive1 (old) + hbu-assistive (current) -> one project

Date: 2026-12-11. Base: the current project (`hbu-assistive`). Nothing was deleted.

## Backups made before the merge

- `..\hbu-current-before-merge.zip`: the current project without `.venv`, `build`, `dist`,
  `outputs`, caches and the nested `hbu-assistive1` (18,830 files). `.env` and `*.local.*`
  were excluded so no secret is copied. (The zip also contains the nested copy described below.)
- `..\hbu-old-before-merge.zip`: `hbu-assistive1` without `.venv` (238 files, `.env` excluded).
- `archive\merge_backup\current\<path>`: the pre-merge original of every file this merge changed,
  extracted from the zip above (the list is in the table at the end).
- `hbu-assistive1` was only read, never modified.

## How the two were compared

Both trees were listed with SHA-256 hashes (excluding `.venv`, caches, `outputs`, `build`, `dist`,
`.env`, `*.local.*`), then every differing file was diffed line by line.

| | files |
|---|---|
| old project (hbu-assistive1) | 145 |
| current project | 220 |
| identical in both | 130 |
| only in the old project | **0** |
| only in the current project | 75 (fall monitor, alarm, alerts, live, installer, client docs, ...) |
| in both but different | 15 |

Result: the old project is an earlier state of the current one. Every module the old
project had (tea / brush-teeth / take-medicine routines and their configs, strings, prompt
templates, the task state machine, the hand-object interaction layer, the activity classifier
and its training data, the VLM engine with adaptive prompts, evaluation scripts, sample videos,
tests, docs) is present **byte-identical** in the current project.

### The 15 files that differ: decision for each

| file | old-only lines | decision |
|---|---|---|
| `.env.example` | 0 | current (adds the SMTP placeholders) |
| `.gitignore` | 0 | current (also ignores build/, dist/, `*.local.*`) |
| `CLAUDE.md` | 0 | current (adds the extension rules) |
| `README.md` | 0 | current, then rewritten as one document (old text backed up) |
| `configs/default.yaml` | 0 | current (adds `safety_file`) |
| `docs/PROGRESS.md` | 0 | current (adds the fall-monitor stages) |
| `pyproject.toml` | 1 (old ruff exclude list) | current (excludes build, dist, archive, nested projects) |
| `scripts/evaluate.py` | 0 | current (adds sections H-K) |
| `scripts/prefetch_models.py` | 1 (old docstring) | current (also fetches the pose weights) |
| `src/hbu/app/api.py` | 3 (old imports/signature) | current (adds /live, /task, /setup, /alerts) |
| `src/hbu/app/ui.py` | 6 (page config at import, 5 tabs) | current (6 tabs, importable by the client UI) |
| `src/hbu/config.py` | 0 | current |
| `src/hbu/perception/stage.py` | 30 (old inline `PoseEstimator`) | current: that class moved to `hbu/pose/estimator.py` (tracking ids, mock) |
| `src/hbu/schemas.py` | 0 | current (adds `ActivityEvent.domain`) |
| `tests/test_ui.py` | 1 (`len(tabs) == 5`) | current (6 tabs) |

No old-only line carried a feature the current project lacks, so no code had to be merged by hand.

### Not merged

- The nested folder `hbu-assistive\hbu-assistive` (copied in at 17:04): 19 top-level files of an
  older state and a `.venv`, no source code. Left untouched during the merge; afterwards (with
  the owner's go-ahead) moved unchanged to `archive\nested_hbu-assistive` (32,802 files, nothing
  deleted). The application is the project root: `src\hbu`, `configs`, `models`, `data`,
  `requirements*.txt`, `.venv`.

## What the merge added (what was genuinely missing in both)

The old project's brush-teeth routine existed only as a configuration file: there was no
simulation, sample, activity or evaluation for it. The merge therefore added:

- **Brush teeth**: a SYNTHETIC simulation (`hbu/synthetic/brush_scenario.py`, variants `normal`
  and `skip_brush`), the `brushing_teeth` activity rule (`configs/activities.yaml`), sample videos
  `data/samples/brush_*.mp4` with ground truth, evaluation section I. The routine's brushing step now
  uses that activity (the old "toothbrush near the face" relation fired before the pick-up step
  completed; changed after a test showed a false "out of order"), and a closing message for a
  skipped step was added. The activity classifier was retrained with the brush sessions.
- **One camera, one pipeline**: `hbu/live/task_lane.py` runs the task pipeline (detection and
  tracking, hands, interactions, activities, task state machine, mock VLM, feedback) on the fall
  monitor's frames; see docs/ARCHITECTURE.md.
- **The client dashboard** (`hbu/app/client_ui.py`, `hbu/app/dashboard.py`).
- **Evaluation** sections I (brush teeth), J (frame-rate robustness), K (live pipeline frame rate).

## Files changed by the merge (originals in `archive\merge_backup\current\`)

Every file this merge changed is kept there in its pre-merge version, with the same relative path
(42 files):

- `configs/activities.yaml`
- `configs/safety.yaml`
- `configs/tasks/brush_teeth.yaml`
- `data/datasets/test_synthetic.npz`
- `data/datasets/train.npz`
- `docs/ARCHITECTURE.md`
- `docs/client/ACCEPTANCE_TEST.md`
- `docs/client/LIMITATIONS.md`
- `docs/client/PRIVACY_AND_CONSENT.md`
- `docs/client/QUICK_START.md`
- `docs/client/TROUBLESHOOTING.md`
- `docs/client/USER_GUIDE.md`
- `docs/EVALUATION.md`
- `docs/figures/ablation_f1.png`
- `docs/figures/confusion_hybrid.png`
- `docs/figures/latency.png`
- `docs/figures/timeline_example.png`
- `docs/PAPER_DRAFT.md`
- `docs/PROGRESS.md`
- `docs/RECORDING_GUIDE.md`
- `installer/uninstall.ps1`
- `models/activity_clf.joblib`
- `pyproject.toml`
- `README.md`
- `scripts/evaluate.py`
- `scripts/stability_test.py`
- `scripts/verify_installer.ps1`
- `src/hbu/activity/classifier.py`
- `src/hbu/activity/dataset.py`
- `src/hbu/app/api.py`
- `src/hbu/app/client_ui.py`
- `src/hbu/app/launcher.py`
- `src/hbu/app/live_page.html`
- `src/hbu/app/ui.py`
- `src/hbu/live/camera.py`
- `src/hbu/live/draw.py`
- `src/hbu/live/monitor.py`
- `src/hbu/safety/config.py`
- `src/hbu/synthetic/__init__.py`
- `src/hbu/synthetic/renderer.py`
- `tests/test_activity.py`
- `tests/test_client.py`
