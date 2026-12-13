# IEEE conference paper (IEEEtran, Overleaf-ready)

`main.tex` (IEEEtran `conference` class), `refs.bib` (26 references) and `figures/` (5 PNG files).
The architecture diagram, the fall state machine and the three charts are drawn in LaTeX
(TikZ / pgfplots), so no other tool is needed.

## Compile on Overleaf
1. Overleaf > New Project > Upload Project > choose `HBU_IEEE_paper_overleaf.zip` (in `paper/`).
2. Menu > Compiler: **pdfLaTeX** (the default). Main document: `main.tex`. Press Recompile.
   Overleaf runs BibTeX automatically.

Locally: `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
(No LaTeX is installed on the development PC, so the source was checked statically: balanced
braces and environments, every citation in `refs.bib`, every reference resolved, every image
present. The first Overleaf compile is the real test.)

## Before submitting
- Replace the author and affiliation placeholders in `main.tex`.
- Check the venue's policy on AI-assisted writing and keep or adapt the Acknowledgment.
- The venue may ask for a page limit (the paper is about 4,900 words, with 4 tables and 9 figures).

## Where every number comes from
| In the paper | Source in the project |
|---|---|
| Table I, Fig. 5 (activity accuracy) | `outputs/eval/results.md` sections A, G, H (body actions), I; `scripts/evaluate.py` |
| Fig. 6 confusion matrix, Fig. 7 timeline | `docs/figures/confusion_hybrid.png`, `timeline_example.png` (written by `scripts/evaluate.py`) |
| Table II (routine tracking, fall alarm) | results sections D, G, I, H |
| Fig. 8 (alarm delay vs frame rate) | results section J (alarm time minus expected time) |
| Feedback recall, VLM calls per minute | results sections E and C |
| Table III, Fig. 9 (frame rates) | `outputs/eval/lane_cap_*.json` (`scripts/live_merge_benchmark.py`, 2026-12-11/12) and the 5-minute webcam run in `docs/EVALUATION.md` |
| Table IV (task-lane settings) | results section L |
| Behaviour scan 33 ms, 8.7 fps | `docs/PROGRESS.md` (2026-12-12), `outputs/eval/behaviour_on.json` |
| Figs. 3 and 4 (dashboard, history); Figs. 1 and 2 (architecture, fall state machine) drawn in TikZ | `scripts/ui_screenshots.py`: the real UI against a stub API (illustrative status values, labelled as such in the captions), cropped |

All accuracy results are from simulated (SYNTHETIC) sessions; the frame rates are real
measurements on an Intel Core i5-8350U laptop. The paper says so wherever the numbers appear.
