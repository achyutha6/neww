"""Fall monitoring: a person falls and does not get up -> check-in, pre-alarm, alarm.

An assistive aid, not a medical device: it can miss falls or raise false alarms, needs the
whole body in view, and needs the consent of anyone filmed.
"""

from hbu.safety.config import FallCfg, fall_config, load_fall_config
from hbu.safety.fall_monitor import FallEvent, FallMonitor, FallState, PersonFallTracker

__all__ = [
    "FallCfg",
    "FallEvent",
    "FallMonitor",
    "FallState",
    "PersonFallTracker",
    "fall_config",
    "load_fall_config",
]
