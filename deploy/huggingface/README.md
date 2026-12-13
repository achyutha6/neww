---
title: HBU Tea Assistant
emoji: 🍵
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Human behaviour understanding with tea-making guidance
---

# Human Behaviour Understanding for Intelligent Assistive Systems

Vision pipeline that detects and tracks people, hands and objects, analyses hand-object
interactions and motion, recognises activities, asks a vision-language model with
scene-specific (adaptive) prompts, and gives step-by-step guidance for **making tea**
as text, speech and visual overlays.

**Try it:** open the *Upload Video* tab and press **Analyse synthetic sample** (a simulated
tea-making session, runs in seconds), then look at *Task Mode* and *Results*. You can
also upload your own short clip (real perception: YOLOv8n + MediaPipe on CPU, so expect a
few frames per second).

The free CPU hardware is slow; keep uploads short (≤ 30 s). The VLM uses the offline mock
backend unless the Space owner sets an `ANTHROPIC_API_KEY` secret.
