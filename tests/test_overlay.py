import numpy as np

from hbu.assist.overlay import Overlay
from hbu.perception.hand_pose import make_hand_state
from hbu.schemas import (
    ActivityEvent,
    BBox,
    Feedback,
    FrameContext,
    Interaction,
    PersonState,
    Priority,
    TaskStatus,
    TaskStepStatus,
    Track,
)
from hbu.synthetic.hand_model import make_hand


def test_overlay_draws_all_layers(cfg):
    hand = make_hand_state(0, "right", make_hand((300, 300), "fist", 25, -90), cfg.hands)
    hand.person_id = 1
    ctx = FrameContext(
        5,
        0.3,
        (640, 480),
        persons=[PersonState(1, BBox(200, 20, 450, 480), hands=[hand])],
        objects=[Track(2, "kettle", BBox(240, 260, 290, 340), raw_label="bottle")],
        interactions=[Interaction(1, "right", 2, "kettle", "holding", 0.9, 1, hand_key=hand.key)],
        activity=ActivityEvent("pouring", 0.8, 0, 5),
        task=TaskStatus("make_tea", "Make tea", [TaskStepStatus("pour", "Pour water", "current")]),
        feedback=[
            Feedback(
                "Careful, the kettle is hot.",
                Priority.SAFETY,
                "safety",
                overlay_instructions={"highlight": [2]},
                modalities=["text", "visual"],
            )
        ],
    )
    ov = Overlay(cfg.overlay)
    frame = np.zeros((480, 640, 3), np.uint8)
    out = ov.draw(frame, ctx)
    assert out.shape == (480, 640 + cfg.overlay.side_panel_width, 3)
    assert out[:, :640].sum() > 0 and out[:, 640:].sum() > 0
    # caption persists on the following frame
    ctx2 = FrameContext(6, 0.4, (640, 480))
    out2 = ov.draw(frame, ctx2)
    assert out2[-40:, :640].sum() > 0
