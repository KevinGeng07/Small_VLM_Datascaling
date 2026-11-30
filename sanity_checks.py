"""
sanity_checks.py

Quick checks of the parts of the pipeline that do not need a GPU or a model:
action formatting, parsing, scoring, nested subsets, and the statistics code.

Run it after you change any of those files:

    python sanity_checks.py

Every check prints "ok". If something is wrong, Python stops with an
AssertionError that points at the failing line.
"""

import math

import actions
import config
import make_subsets
import stats


def check_action_formatting():
    raw_click = {"action_type": "click", "x": 540, "y": 1200}
    normalized = actions.raw_action_to_normalized_action(raw_click, 1080, 2400)
    assert normalized == {"action_type": "click", "x": 500, "y": 500}, normalized
    text = actions.normalized_action_to_text(normalized)
    assert text == '{"action_type": "click", "x": 500, "y": 500}', text

    raw_open = {"action_type": "open_app", "app_name": "Zoho Meeting"}
    normalized = actions.raw_action_to_normalized_action(raw_open, 1080, 2400)
    assert normalized == raw_open

    raw_wait = {"action_type": "wait"}
    assert actions.raw_action_to_normalized_action(raw_wait, 1080, 2400) == raw_wait
    print("action formatting: ok")


def check_parsing():
    assert actions.parse_model_output('{"action_type": "wait"}') == {"action_type": "wait"}
    # Extra words around the JSON are fine.
    parsed = actions.parse_model_output('Sure! {"action_type": "click", "x": 10, "y": 20} done')
    assert parsed == {"action_type": "click", "x": 10, "y": 20}
    # Garbage, unknown types and broken JSON give None.
    assert actions.parse_model_output("I would tap the button") is None
    assert actions.parse_model_output('{"action_type": "fly"}') is None
    assert actions.parse_model_output('{"action_type": "click", "x": }') is None
    print("parsing: ok")


def check_scoring():
    true_click = {"action_type": "click", "x": 500, "y": 500}
    close_click = {"action_type": "click", "x": 550, "y": 550}   # distance ~0.07
    far_click = {"action_type": "click", "x": 800, "y": 800}     # distance ~0.42
    assert actions.is_action_correct(close_click, true_click)
    assert not actions.is_action_correct(far_click, true_click)
    assert not actions.is_action_correct({"action_type": "long_press", "x": 500, "y": 500}, true_click)
    assert not actions.is_action_correct(None, true_click)
    assert not actions.is_action_correct({"action_type": "click"}, true_click)  # missing x/y

    assert actions.is_action_correct(
        {"action_type": "open_app", "app_name": "zoho  meeting "},
        {"action_type": "open_app", "app_name": "Zoho Meeting"},
    )
    assert not actions.is_action_correct(
        {"action_type": "scroll", "direction": "up"},
        {"action_type": "scroll", "direction": "down"},
    )
    assert actions.is_action_correct({"action_type": "navigate_back"}, {"action_type": "navigate_back"})
    print("scoring: ok")


def check_prompt():
    example = {"goal": "Open the clock app", "step_instruction": "Tap the clock icon"}
    prompt = actions.build_prompt(example)
    assert "Open the clock app" in prompt
    assert '{"action_type": "wait"}' in prompt
    if config.INSTRUCTION_LEVEL == "high":
        assert "Tap the clock icon" not in prompt
    print("prompt: ok")


def check_nested_subsets():
    # A fake pool: 50 episodes with 3 to 7 steps each.
    pool = []
    for episode_id in range(50):
        number_of_steps = 3 + episode_id % 5
        for step_index in range(number_of_steps):
            pool.append({
                "example_id": str(episode_id) + "_" + str(step_index),
                "episode_id": episode_id,
                "step_index": step_index,
            })

    budgets = [10, 30, 100]
    subsets = make_subsets.make_random_nested_subsets(pool, budgets, data_seed=1)
    for budget in budgets:
        assert len(subsets[budget]) == budget
    # Nested: each subset is the beginning of the next one.
    ids_10 = [e["example_id"] for e in subsets[10]]
    ids_30 = [e["example_id"] for e in subsets[30]]
    ids_100 = [e["example_id"] for e in subsets[100]]
    assert ids_30[:10] == ids_10
    assert ids_100[:30] == ids_30

    # Same data seed -> same subset. Different data seed -> different subset.
    again = make_subsets.make_random_nested_subsets(pool, budgets, data_seed=1)
    other = make_subsets.make_random_nested_subsets(pool, budgets, data_seed=2)
    assert [e["example_id"] for e in again[30]] == ids_30
    assert [e["example_id"] for e in other[30]] != ids_30

    # Episodes are kept together: all full episodes except possibly the last one.
    episodes_in_order = []
    for example in subsets[30]:
        if not episodes_in_order or episodes_in_order[-1] != example["episode_id"]:
            episodes_in_order.append(example["episode_id"])
    assert len(episodes_in_order) == len(set(episodes_in_order)), "an episode was split into pieces"
    print("nested subsets: ok")


def check_statistics():
    correct = [1] * 70 + [0] * 30
    result = stats.bootstrap_accuracy_ci(correct)
    assert abs(result["accuracy"] - 0.7) < 1e-9
    assert result["ci_low"] < 0.7 < result["ci_high"]

    # A perfect log-linear curve: accuracy = 0.1 + 0.1 * log10(N).
    budgets = [100, 1000, 10000]
    accuracies = [0.3, 0.4, 0.5]
    intercept, slope = stats.fit_log_linear_curve(budgets, accuracies)
    assert abs(intercept - 0.1) < 1e-9 and abs(slope - 0.1) < 1e-9
    n_star = stats.solve_for_budget(intercept, slope, 0.45)
    assert abs(n_star - 10 ** 3.5) < 1e-6
    assert math.isinf(stats.solve_for_budget(0.2, 0.0, 0.5))
    print("statistics: ok")


if __name__ == "__main__":
    check_action_formatting()
    check_parsing()
    check_scoring()
    check_prompt()
    check_nested_subsets()
    check_statistics()
    print("All sanity checks passed.")
