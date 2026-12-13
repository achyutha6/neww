"""Live fall monitor: webcam or video file -> pose -> fall state machine -> alarm and alerts.

An assistive aid, not a medical device: it can miss falls or raise false alarms, needs the
whole body in view, and needs the consent of anyone filmed. No video is recorded.
"""

from hbu.live.monitor import DISCLAIMER, LiveMonitor, make_source

__all__ = ["DISCLAIMER", "LiveMonitor", "make_source"]
