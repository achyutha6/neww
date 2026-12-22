# Activity definitions: PROPOSED, to be approved by the owner (Q5)

These definitions were written so that Steps 14 and 15 could be built while the owner was away.
They are in use in the code, but they are **proposals**: please confirm or correct them. Each
one says what the system must see; when it does not see it, it says "unclear" or nothing.
Checked only on SYNTHETIC scenes (no real food-preparation clip yet, Q6).

| Activity | What must be seen (all required unless marked "helps") | Where it is defined |
|---|---|---|
| **Cutting** | A knife held in the hand; the knife over food (carrot, apple, other COCO food) or over a cutting board or the table; *helps:* repeated up-and-down strokes. | `configs/activities.yaml` (`cutting`) |
| **Mixing** | A spoon (or fork) held; the spoon inside a bowl or container; *helps:* a circular, repeated movement. Stirring is the same movement in a cup. | `configs/activities.yaml` (`mixing`) |
| **Cooking** | A spoon inside a pan or pot, or holding the pan or pot; *helps:* stirring movement, the pan on a cooker or oven. Needs YOLO-World for "pan" and "pot" (COCO has neither). | `configs/activities.yaml` (`cooking`) |
| **Searching** | Within 20 seconds: at least 2 reaching or bending movements, at least 3 seconds of walking between places, and at least 2 head turns (looking around). | `configs/safety.yaml` (`finder`) |

**Activity flow.** The video summary lists the main activities in the order they happened, for
example "Activity flow: cutting → mixing → stirring → cooking." Picking up and putting down
objects, idle and unclear periods, and anything shorter than 2 seconds are left out.

**SYNTHETIC check (scripts in this repo, not real video).** On a simulated kitchen scene
(`hbu/synthetic/cooking_scenario.py`, 3 seeds) the analysis found cutting, mixing, stirring and
cooking in the right order on every seed; short "adding something" segments appear between the
steps. Adding these rules did not change the frame accuracy on the simulated tea, medicine and
brushing videos (0.9401 before and after, 2 seeds per variant).

**Limits.** "Cutting board", "pan" and "pot" are not COCO classes: without the optional
YOLO-World detector, cutting falls back to "knife over food or the table" and cooking is not
recognised. The rules have not been tuned on real people.
