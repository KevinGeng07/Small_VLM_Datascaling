"""
actions.py

Everything about ACTIONS lives in this file:

  1. The prompt we show the model (it explains the action format).
  2. Turning a raw AndroidControl action into the exact text the model should
     learn to write (the "target text").
  3. Reading the model's text output back into an action (parsing).
  4. Deciding whether a predicted action is correct (scoring).

Keeping these in one file means the training code and the evaluation code
are guaranteed to use the same format.

About AndroidControl actions
----------------------------
Each step in AndroidControl has one action, stored as a JSON string such as:

    {"action_type":"click","x":540,"y":390}
    {"action_type":"open_app","app_name":"Zoho Meeting"}
    {"action_type":"wait"}

The possible action types are:
    click, long_press        -> have "x" and "y" in PIXELS
    scroll                   -> has "direction" ("up", "down", "left", "right")
    input_text               -> has "text"
    open_app                 -> has "app_name"
    navigate_home, navigate_back, wait -> no extra fields

About coordinates
-----------------
Raw clicks are in pixels (screens are usually 1080 x 2400). We convert them
to a 0-1000 scale on each axis, so (0, 0) is the top-left corner and
(1000, 1000) is the bottom-right corner. This means:
  - the label does not depend on the screen resolution, and
  - resizing the screenshot does not change the label.
Qwen3-VL also uses a 0-1000 scale natively, which helps it zero-shot.
"""

import json
import math
import re

import config


# All action types the model is allowed to output.
ALL_ACTION_TYPES = [
    "click",
    "long_press",
    "scroll",
    "input_text",
    "open_app",
    "navigate_home",
    "navigate_back",
    "wait",
]


# -----------------------------------------------------------------------------
# 1. The prompt
# -----------------------------------------------------------------------------

PROMPT_TEMPLATE_START = """You are controlling an Android phone. Look at the screenshot and choose the single next action that moves toward the goal.

Goal: {goal}
"""

PROMPT_TEMPLATE_STEP_INSTRUCTION = """Current step: {step_instruction}
"""

PROMPT_TEMPLATE_END = """
Answer with exactly one JSON object and nothing else. The possible actions are:
{"action_type": "click", "x": <0-1000>, "y": <0-1000>}
{"action_type": "long_press", "x": <0-1000>, "y": <0-1000>}
{"action_type": "scroll", "direction": "up" or "down" or "left" or "right"}
{"action_type": "input_text", "text": "<text to type>"}
{"action_type": "open_app", "app_name": "<name of the app>"}
{"action_type": "navigate_home"}
{"action_type": "navigate_back"}
{"action_type": "wait"}
The x and y values are positions on the screen scaled from 0 to 1000, where x=0, y=0 is the top-left corner and x=1000, y=1000 is the bottom-right corner."""


def build_prompt(example):
    """
    Build the text prompt for one example.

    `example` is one row from our processed JSONL files (a Python dict).
    Whether the step-level instruction is included depends on
    config.INSTRUCTION_LEVEL ("high" or "low").
    """
    # We use .replace() instead of .format() for the last part, because the
    # last part contains curly braces { } that .format() would try to fill in.
    prompt = PROMPT_TEMPLATE_START.replace("{goal}", example["goal"])

    if config.INSTRUCTION_LEVEL == "low":
        prompt = prompt + PROMPT_TEMPLATE_STEP_INSTRUCTION.replace(
            "{step_instruction}", example["step_instruction"]
        )
    elif config.INSTRUCTION_LEVEL != "high":
        raise ValueError(
            "config.INSTRUCTION_LEVEL must be 'high' or 'low', got: "
            + str(config.INSTRUCTION_LEVEL)
        )

    prompt = prompt + PROMPT_TEMPLATE_END
    return prompt


# -----------------------------------------------------------------------------
# 2. Raw AndroidControl action  ->  target text
# -----------------------------------------------------------------------------

def pixel_to_scaled(pixel_value, screen_size_in_pixels):
    """Convert a pixel coordinate to the 0-1000 scale (rounded to an integer)."""
    scaled = pixel_value / screen_size_in_pixels * 1000.0
    scaled = int(round(scaled))
    # Keep the value inside 0..1000 in case of tiny rounding problems.
    if scaled < 0:
        scaled = 0
    if scaled > 1000:
        scaled = 1000
    return scaled


def raw_action_to_normalized_action(raw_action, screen_width, screen_height):
    """
    Convert one raw AndroidControl action (a dict, coordinates in pixels)
    into our normalized action (a dict, coordinates on the 0-1000 scale).

    The normalized action only keeps the fields that matter for that type,
    always in the same order, so the target text is always written the same way.
    """
    action_type = raw_action["action_type"]

    if action_type == "click" or action_type == "long_press":
        normalized = {
            "action_type": action_type,
            "x": pixel_to_scaled(raw_action["x"], screen_width),
            "y": pixel_to_scaled(raw_action["y"], screen_height),
        }
    elif action_type == "scroll":
        normalized = {
            "action_type": "scroll",
            "direction": raw_action["direction"],
        }
    elif action_type == "input_text":
        normalized = {
            "action_type": "input_text",
            "text": raw_action["text"],
        }
    elif action_type == "open_app":
        normalized = {
            "action_type": "open_app",
            "app_name": raw_action["app_name"],
        }
    elif action_type in ["navigate_home", "navigate_back", "wait"]:
        normalized = {"action_type": action_type}
    else:
        raise ValueError("Unknown AndroidControl action type: " + str(action_type))

    return normalized


def normalized_action_to_text(normalized_action):
    """
    Turn a normalized action dict into the exact string the model should write.
    Example output: {"action_type": "click", "x": 500, "y": 163}
    """
    # ensure_ascii=False keeps non-English text (e.g. app names) readable.
    return json.dumps(normalized_action, ensure_ascii=False)


# -----------------------------------------------------------------------------
# 3. Model output text  ->  action dict
# -----------------------------------------------------------------------------

def parse_model_output(output_text):
    """
    Try to read an action dict out of the model's generated text.

    Returns a dict like {"action_type": "click", "x": 500, "y": 163},
    or None if nothing usable could be found (this counts as wrong).

    We are a little forgiving: we look for the first {...} block in the text,
    so extra words before or after the JSON do not break parsing.
    """
    if output_text is None:
        return None

    # Find the first piece of text that starts with "{" and ends with "}".
    # re.DOTALL lets "." match newlines too.
    match = re.search(r"\{.*?\}", output_text, re.DOTALL)
    if match is None:
        return None

    json_text = match.group(0)

    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError:
        return None

    if not isinstance(parsed, dict):
        return None
    if "action_type" not in parsed:
        return None
    if parsed["action_type"] not in ALL_ACTION_TYPES:
        return None

    return parsed


# -----------------------------------------------------------------------------
# 4. Scoring: is the predicted action correct?
# -----------------------------------------------------------------------------

def normalize_free_text(text):
    """Lowercase, strip, and collapse repeated spaces, for text comparisons."""
    if text is None:
        return ""
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def is_action_correct(predicted_action, true_action):
    """
    Step-level action accuracy (type + target), as in the proposal.

    Both arguments are normalized action dicts (0-1000 coordinates).
    `predicted_action` may be None (unparseable output), which is wrong.

    Rules:
      - The action type must match exactly.
      - click / long_press: the predicted point must be within
        config.CLICK_DISTANCE_THRESHOLD of the true point, measured on a
        0-1 scale on each axis.
      - scroll: the direction must match.
      - input_text: the typed text must match (ignoring case and extra spaces).
      - open_app: the app name must match (ignoring case and extra spaces).
      - navigate_home / navigate_back / wait: matching the type is enough.
    """
    if predicted_action is None:
        return False

    predicted_type = predicted_action.get("action_type")
    true_type = true_action["action_type"]

    if predicted_type != true_type:
        return False

    if true_type == "click" or true_type == "long_press":
        try:
            predicted_x = float(predicted_action["x"]) / 1000.0
            predicted_y = float(predicted_action["y"]) / 1000.0
        except (KeyError, TypeError, ValueError):
            # Missing or non-numeric coordinates count as wrong.
            return False
        true_x = float(true_action["x"]) / 1000.0
        true_y = float(true_action["y"]) / 1000.0
        distance = math.sqrt((predicted_x - true_x) ** 2 + (predicted_y - true_y) ** 2)
        return distance <= config.CLICK_DISTANCE_THRESHOLD

    if true_type == "scroll":
        return normalize_free_text(predicted_action.get("direction")) == normalize_free_text(
            true_action["direction"]
        )

    if true_type == "input_text":
        return normalize_free_text(predicted_action.get("text")) == normalize_free_text(
            true_action["text"]
        )

    if true_type == "open_app":
        return normalize_free_text(predicted_action.get("app_name")) == normalize_free_text(
            true_action["app_name"]
        )

    # navigate_home, navigate_back, wait: type match is all we need.
    return True
