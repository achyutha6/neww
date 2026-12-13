# Updated abstract

## Original abstract (unchanged)

Intelligent assistive systems need to understand human activities and interactions with
surrounding objects to give appropriate support. This project is a vision-based framework that
combines human activity understanding with contextual human-object interaction (HOI) analysis.
The system detects and tracks humans and objects in video, then analyzes spatial relationships,
hand-object interactions, motion and temporal information to recognize activities.
Vision-language models (VLMs) improve semantic understanding, and adaptive prompt generation
creates scene-specific prompts using the relevant humans, objects and context. The resulting
interaction information is converted into meaningful activity descriptions that drive
context-aware assistance through visual, textual or audio feedback. Target applications: task
assistance, object guidance, context-aware user support.

## Extended abstract (this project as built)

Intelligent assistive systems need to understand human activities and interactions with
surrounding objects to give appropriate support, and to notice when a person needs help. This
project is a vision-based framework that combines human activity understanding with contextual
human-object interaction (HOI) analysis and **body-pose-based fall monitoring**, running on one
webcam on an ordinary CPU laptop. The system detects and tracks humans and objects, analyzes
spatial relationships, hand-object interactions, motion and temporal information to recognize
activities, and follows three everyday routines step by step (making tea, brushing teeth and
taking medicine), flagging skipped, out-of-order and repeated steps such as a second dose.
Vision-language models (VLMs) can verify uncertain steps with adaptive, scene-specific prompts
built from the relevant humans, objects and context (an offline mock is the default). In
parallel, a **fall monitor** estimates body keypoints, detects a fast drop to the floor, and
escalates in real time (check-in, warning, alarm) when the person does not get up; **possible
injury indicators** that are observed, such as lying motionless, a hand held to the chest or
repeated failed attempts to rise, shorten the countdown without claiming any diagnosis. At an
alarm the system sounds a siren and a spoken warning on the PC, shows a red screen and keeps one
annotated snapshot in a local alert log; the person can cancel by a button, a key or by raising both arms.
The fall alarm always takes priority over task guidance. Feedback is given as text, speech and
visual overlays. The fall and task components were evaluated on simulated (SYNTHETIC) sessions
and skeletons with ground truth; their accuracy on real recordings has not yet been measured.
The system is an assistive aid, not a medical device: it can miss falls or raise false alarms,
needs the whole body in view and requires the consent of anyone filmed.

**Keywords:** Context-Aware AI, Human Activity Understanding, Interaction Analysis, Fall
Detection, Pose Estimation, Computer Vision, Vision-Language Models, Intelligent Assistive
Systems, Adaptive Prompt Generation, Caregiver Alerting.
