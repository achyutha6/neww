# CLAUDE.md: project rules

Project: Human Behaviour Understanding for Intelligent Assistive Systems (package `hbu`, src layout).
Flagship scenario: **making tea** (demo, task guidance, synthetic data, separately reported evaluation).

## Engineering rules
1. Python 3.10+, type hints, dataclasses for schemas, `ruff` + `pytest`.
2. Runs on a CPU-only laptop; uses a GPU automatically when present (`hbu.utils.device`).
3. Every external model/service sits behind an interface with a Mock/offline implementation. Tests never need internet, keys or large downloads.
4. All settings live in `configs/default.yaml` (+ the YAML files it references), loaded by `hbu/config.py`. Env overrides: `HBU_SECTION__KEY=value`.
5. Every module has unit tests in `tests/`. Slow, real-model tests are marked `@pytest.mark.slow`.
6. After each phase, update `docs/PROGRESS.md`: what was built, how to run it, known limitations.
7. Never invent results. Every metric comes from a script in this repo. Synthetic results are always labelled synthetic.
8. Adapt to installed package versions (e.g. MediaPipe Tasks vs legacy API) and pin working versions in `requirements.txt`.
9. After each phase, run the tests and the phase demo command, and fix failures before reporting.
10. Clean, readable code; no placeholder TODOs.

## Common commands (Windows: use `.venv\Scripts\python.exe`)
- Tests: `python -m pytest -q` (fast) / `python -m pytest -q -m slow` (real models)
- Lint: `python -m ruff check .`
- Synthetic tea videos: `python scripts/make_synthetic_video.py`
- Demo: `python scripts/run_video.py --source data/samples/tea_normal.mp4`
- Evaluation: `python scripts/evaluate.py`
- UI: `streamlit run src/hbu/app/ui.py`; API: `uvicorn hbu.app.api:app`

## Extension rules

### Token rules
- Read only what you need (grep first, line ranges).
- Show command output as the last 15 lines or failures only.
- No long explanations; reuse existing code (schemas, feedback manager, VLM engine, overlay, API, UI).
- After every step run lint and the full test suite (fast, slow, frontend). After Steps 6, 7, 8, 9 and 11 also
  run the fall and alarm tests and the accelerated fall demo, and report the fall-monitor frame rate; it must
  stay at or above 4 fps. Keep reports short and clear.
- After each stage write at most 10 lines to `docs/PROGRESS.md`. Final report max 12 lines.
- If the user sends "resume", continue from `docs/PROGRESS.md`.

### Safety rules
- Never print, log or commit keys, passwords, emails or phone numbers; secrets only in `.env` (git-ignored), placeholders in `.env.example`.
- No video saved by default; only an alarm snapshot.
- Everything local; the network is used only for the email sink the user enables.
- Timers use real time, never frame counts (webcam is 2-4 fps).
- Never ask the user to fall.
- Label simulated results SYNTHETIC; never invent numbers.
- Don't break the tea scenario or existing tests.
- Disclaimers: assistive aid, not a medical device; can miss falls or false-alarm; needs the whole body in view; consent of anyone filmed.