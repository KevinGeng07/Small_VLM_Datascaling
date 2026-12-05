"""
actions.py: the action format, in one place, so training and evaluation always agree.

  - build_prompt(): the text the model sees next to the screenshot
  - normalize_action(): raw AndroidControl action -> the target the model learns to write
  - parse_output(): the model's text -> an action dict (or None)
  - is_correct(): step accuracy (action type + target)
"""

import json
import math
import re

import config


# AndroidControl actions look like {"action_type":"click","x":540,"y":390} with x, y in pixels.
# We rescale x, y to 0-1000 so labels do not depend on screen size (Qwen3-VL also uses 0-1000).

ACTION_TYPES = ["click", "long_press", "scroll", "input_text", "open_app",
                "navigate_home", "navigate_back", "wait"]

PROMPT_END = """
Answer with exactly one JSON object and nothing else. The possible actions are:
{"action_type": "click", "x": <0-1000>, "y": <0-1000>}
{"action_type": "long_press", "x": <0-1000>, "y": <0-1000>}
{"action_type": "scroll", "direction": "up" or "down" or "left" or "right"}
{"action_type": "input_text", "text": "<text to type>"}
{"action_type": "open_app", "app_name": "<name of the app>"}
{"action_type": "navigate_home"}
{"action_type": "navigate_back"}
{"action_type": "wait"}
x and y are screen positions from 0 to 1000; x=0, y=0 is the top-left corner."""


def build_prompt(example):
    prompt = ("You are controlling an Android phone. Look at the screenshot and choose the single "
              "next action that moves toward the goal.\n\nGoal: " + example["goal"] + "\n")
    if config.INSTRUCTION_LEVEL == "low":
        prompt += "Current step: " + example["step_instruction"] + "\n"
    return prompt + PROMPT_END


def normalize_action(raw, width, height):
    """Raw AndroidControl action (pixels) -> our action dict (0-1000 scale, fixed key order)."""
    kind = raw["action_type"]
    if kind in ["click", "long_press"]:
        return {"action_type": kind,
                "x": min(1000, max(0, round(raw["x"] / width * 1000))),
                "y": min(1000, max(0, round(raw["y"] / height * 1000)))}
    if kind == "scroll":
        return {"action_type": kind, "direction": raw["direction"]}
    if kind == "input_text":
        return {"action_type": kind, "text": raw["text"]}
    if kind == "open_app":
        return {"action_type": kind, "app_name": raw["app_name"]}
    return {"action_type": kind}   # navigate_home, navigate_back, wait


def parse_output(text):
    """Find the first {...} in the model's text and read it as an action. None = unusable (wrong)."""
    match = re.search(r"\{.*?\}", text or "", re.DOTALL)
    if match is None:
        return None
    try:
        action = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(action, dict) or action.get("action_type") not in ACTION_TYPES:
        return None
    return action


def clean_text(text):
    return re.sub(r"\s+", " ", str(text or "").lower().strip())


def is_correct(predicted, true):
    """Step accuracy: action type must match, and so must its target."""
    if predicted is None or predicted.get("action_type") != true["action_type"]:
        return False
    kind = true["action_type"]
    if kind in ["click", "long_press"]:
        try:
            dx = (float(predicted["x"]) - true["x"]) / 1000
            dy = (float(predicted["y"]) - true["y"]) / 1000
        except (KeyError, TypeError, ValueError):
            return False
        return math.sqrt(dx * dx + dy * dy) <= config.CLICK_THRESHOLD
    if kind == "scroll":
        return clean_text(predicted.get("direction")) == clean_text(true["direction"])
    if kind == "input_text":
        return clean_text(predicted.get("text")) == clean_text(true["text"])
    if kind == "open_app":
        return clean_text(predicted.get("app_name")) == clean_text(true["app_name"])
    return True
