"""Acceptance check against docs/CLIENT_REQUIREMENTS.pdf: runs, for every requirement, the tests that show it
and writes docs/ACCEPTANCE.md (requirement, verdict, test counts, what the evidence is and its limits).

    python scripts/acceptance_check.py            # about 6 minutes on a CPU laptop
    python scripts/acceptance_check.py --fast     # without the tests that load the real models

"PASS" means the requirement's tests pass on this PC. It does not mean real-world accuracy: most tests use
SYNTHETIC (simulated) data or fake models; the evidence column says which. Nothing here uses the webcam.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (id, area, requirement, tests, evidence and limits)
CHECKS: list[tuple[str, str, str, list[str], str]] = [
    ("1", "Human detection", "Detect and identify people in live camera feeds, images and videos.",
     ["tests/test_photo.py", "tests/test_live.py", "tests/test_pipeline.py"],
     "People with IDs live (pose model), in videos (detector + tracker) and in photos. Real models on a SYNTHETIC "
     "frame; real-room accuracy not measured."),
    ("2", "Object detection", "Detect surrounding objects (chairs, tables, bottles, bags, mobile phones, kitchen "
     "items) as reliably as humans.",
     ["tests/test_objects_live.py", "tests/test_open_vocab.py", "tests/test_around.py", "tests/test_client_gaps.py"],
     "80 COCO classes + YOLOE (125 household names) live, in photos and videos; objects around the person. Webcam "
     "2026-12-22: chair, curtain, first-aid kit, phone found; a pen was not. 'As reliably as humans' is not met "
     "and not claimed."),
    ("3", "Posture", "Analyse body posture and key points accurately, with a skeleton overlay.",
     ["tests/test_posture.py", "tests/test_pose.py", "tests/test_photo.py", "tests/test_client_gaps.py"],
     "Skeleton live, in videos and photos; smoothing; 'unclear' when the legs are out of view. SYNTHETIC only."),
    ("4", "Hands", "Identify hand positions, movements and interactions with nearby objects.",
     ["tests/test_client_gaps.py", "tests/test_interaction.py", "tests/test_perception.py"],
     "Live: hand position, moving, held object from the pose key points; videos: hand landmarks and interactions. "
     "SYNTHETIC only."),
    ("5", "Movements", "Monitor walking, sitting, standing, reaching and other physical activities.",
     ["tests/test_reaching.py", "tests/test_actions.py"],
     "Body actions incl. reaching: 0.99 per class on SYNTHETIC skeletons (docs/EVALUATION.md H)."),
    ("6", "Object interaction", "Recognise picking up, holding, placing and using objects.",
     ["tests/test_interaction.py", "tests/test_activity.py", "tests/test_client_gaps.py"],
     "Videos: picking up, placing, holding, using; live: in the hand, picked up, put down. SYNTHETIC only."),
    ("7", "Activity sequence", "Recognise activity flow, e.g. cutting -> mixing -> stirring -> cooking.",
     ["tests/test_food_prep.py"],
     "PROPOSED definitions (docs/ACTIVITY_DEFINITIONS.md, approval pending); flow found in order on a SYNTHETIC "
     "cooking scene; no real cooking clip yet."),
    ("8", "Uncertainty", "If an activity is unclear or cannot be analysed, say so clearly.",
     ["tests/test_assist.py", "tests/test_posture.py", "tests/test_finder.py"],
     "'unclear' activity and posture, 'I can't find ...', nothing said when nothing was detected."),
    ("9", "Prompts and assistance", "Auto-generate prompts, suggestions and assistance from the observed "
     "activity, behaviour and environment.",
     ["tests/test_assistance.py", "tests/test_finder.py", "tests/test_behaviour.py"],
     "Live description of activity and objects around, reminders, spoken object locations; speech / text / both."),
    ("10", "Video summary", "After a video is analysed, describe the whole analysis in text.",
     ["tests/test_summary.py", "tests/test_client_gaps.py", "tests/test_food_prep.py"],
     "Summary paragraph with activities, objects, where things were, the flow and the scene sentence."),
    ("11", "Records", "Keep records of detected activities, observations and generated prompts.",
     ["tests/test_records.py", "tests/test_client_gaps.py"],
     "30 days, CSV export; video analyses, live events, observations and prompts (text only, never video)."),
    ("12", "Speed", "Improve detection speed and responsiveness for real-time monitoring.",
     ["tests/test_profiles.py", "tests/test_task_lane.py"],
     "Speed profiles and the fall-priority gate. Webcam 2026-12-22 (mains): fall monitor 5.2-5.4 fps with both "
     "object scans, 100 % of samples >= 4 fps."),
    ("C1", "No routine to follow", "Analysis must work without selecting a routine.",
     ["tests/test_app.py", "tests/test_task_lane.py"], "Routines hidden in the app; analysis runs without one."),
    ("C2", "Fall Monitor", "Reduce the panel size and sound a buzzer alert when a fall is detected.",
     ["tests/test_live.py", "tests/test_fall.py"], "Compact panel; buzzer until I AM OK (stopping rule N2 to "
     "be confirmed); falls 1.0 / 1.0 on SYNTHETIC scenarios, never a real fall."),
    ("C3", "History", "Show a text description along with the table.", ["frontend (Vitest: status.test.ts)"],
     "Days and periods in words (Vitest)."),
    ("C4", "Video Analysis", "Add a text description of the results in the analysis section.",
     ["tests/test_summary.py"], "Summary card on the analysis page."),
    ("Ref", "Reference scenario", "Person preparing food: knife, vegetables, cutting board, cooking utensils; "
     "cutting -> mixing -> stirring -> cooking; 'The person is cutting vegetables and preparing food.'",
     ["tests/test_food_prep.py", "tests/test_client_gaps.py"],
     "On a SYNTHETIC scene; the client's reference video (Q6) and image (N5) were not received."),
]


def run_pytest(targets: list[str], fast: bool) -> tuple[int, int]:
    marker = "not slow" if fast else "slow or not slow"
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", marker, *targets]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", out)) else 0
    failed = sum(int(x) for x in re.findall(r"(\d+) (?:failed|error)", out))
    return passed, failed


def run_vitest() -> tuple[int, int]:
    npx = "npx.cmd" if sys.platform == "win32" else "npx"
    try:
        out = subprocess.run([npx, "vitest", "run"], cwd=ROOT / "frontend", capture_output=True, text=True).stdout
    except OSError:
        return 0, 0
    passed = int(m.group(1)) if (m := re.search(r"Tests\s+(\d+) passed", out)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", out)) else 0
    return passed, failed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="skip the tests that load the real models")
    args = ap.parse_args()
    rows, bad = [], 0
    for rid, area, text, tests, evidence in CHECKS:
        if tests[0].startswith("frontend"):
            passed, failed = run_vitest()
        else:
            passed, failed = run_pytest(tests, args.fast)
        verdict = "PASS" if passed and not failed else "FAIL" if failed else "NOT RUN"
        bad += verdict != "PASS"
        print(f"{rid:>4} {verdict:7} {passed:4} passed {failed:3} failed  {area}", flush=True)
        rows.append(f"| {rid} | {area} | {text} | **{verdict}** ({passed} passed, {failed} failed) | {evidence} |")
    when = datetime.now().strftime("%Y-%m-%d %H:%M")
    doc = [
        "# Acceptance check against the client requirements",
        "",
        f"Generated by `python scripts/acceptance_check.py{' --fast' if args.fast else ''}` on {when}. Each row runs"
        " the tests that show the requirement. PASS means those tests pass on this PC; it is not a measure of"
        " real-world accuracy: most tests use SYNTHETIC data or fake models, as the evidence column says.",
        "",
        "| # | Area | Requirement (docs/CLIENT_REQUIREMENTS.pdf) | Tests | Evidence and limits |",
        "|---|---|---|---|---|",
        *rows,
        "",
        "Open with the client: approval of the PROPOSED activity definitions (Q5), the reference video (Q6) and"
        " image (N5), the buzzer stopping rule (N2). Not claimed: detection 'as reliably as humans'.",
        "",
    ]
    (ROOT / "docs" / "ACCEPTANCE.md").write_text("\n".join(doc), encoding="utf-8")
    print(f"Wrote docs/ACCEPTANCE.md ({len(rows) - bad} of {len(rows)} PASS)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
