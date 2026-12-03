import json

import numpy as np

from env.action_space import ACTION_NAMES
from env.coach import Coach, describe

RAW = {"obs": {"self": {"inventory_counts": {"dirt": 12}, "held_item": "air"},
               "nearby_entities": [{"type": "zombie", "distance": 3, "hostile": True}],
               "environment": {"can_see_sky": True}},
       "block_names": {"9": "grass_block", "0": "air"}}


def _obs(x=0.0, health=20.0):
    return {"self_position": np.array([x, 64.0, 0.0], dtype=np.float32),
            "self_health": np.array([health], dtype=np.float32),
            "self_food": np.array([20.0], dtype=np.float32),
            "env_time_of_day": np.array([18000.0], dtype=np.float32),
            "voxel_grid": np.full((11, 11, 7), 9.0, dtype=np.float32)}


def _coach(ollama="explore", claude="shelter"):
    coach = Coach(stuck_seconds=1, check_minutes=60)
    coach.asked = []
    coach._ask_ollama = lambda p: coach.asked.append("ollama") or json.dumps({"skill": ollama, "reason": "move"})
    coach._ask_claude = lambda p: coach.asked.append("claude") or json.dumps({"skill": claude, "reason": "hide"})
    return coach


def _run(coach, steps, obs_fn=lambda i: _obs(), skill=None):
    picks = []
    for i in range(steps):
        advice = coach.advise(obs_fn(i), RAW, skill)
        if coach.pending is not None:
            coach.pending.result()  # a real step is 50 ms; let the background answer land
        if advice:
            picks.append(advice)
    return picks


def test_stuck_bot_gets_an_ollama_rescue():
    coach = _coach()
    picks = _run(coach, 40)
    action, note, _ = picks[0]
    assert ACTION_NAMES[action] == "skill_explore"
    assert note.startswith("Ollama coached explore (stuck: has not moved")
    assert coach.asked == ["ollama"]


def test_moving_bot_is_left_alone():
    coach = _coach()
    assert _run(coach, 200, obs_fn=lambda i: _obs(x=i * 0.2)) == []
    assert coach.asked == []


def test_losing_health_counts_as_stuck():
    coach = _coach()
    picks = _run(coach, 40, obs_fn=lambda i: _obs(x=i * 0.2, health=20 - i * 0.5))
    assert "lost" in picks[0][1]


def test_claude_only_when_ollama_rescue_did_not_work():
    coach = _coach()
    picks = _run(coach, 200)  # stays stuck after the first rescue
    assert coach.asked[:2] == ["ollama", "claude"]
    assert picks[1][1].startswith("Claude coached shelter")


def test_falls_back_to_ollama_when_claude_unavailable():
    coach = _coach()
    coach._ask_claude = lambda p: None
    _run(coach, 200)
    assert coach.asked[:2] == ["ollama", "ollama"]


def test_keep_or_garbage_answers_change_nothing():
    for answer in ("keep", "dance"):
        coach = _coach(ollama=answer)
        assert _run(coach, 40) == []
    coach = Coach(stuck_seconds=1)
    coach._ask_ollama = lambda p: "not json"
    assert _run(coach, 40) == []


def test_routine_check_in_while_moving():
    coach = _coach()
    coach.check_steps = 50
    picks = _run(coach, 60, obs_fn=lambda i: _obs(x=i * 0.2), skill="gather")
    assert picks and "check-in" in picks[0][1]


def test_description_reads_like_a_situation():
    text = describe(_obs(), RAW, "gather", "has not moved in 10 seconds")
    assert "zombie 3 blocks away (hostile)" in text
    assert "dirt x12" in text and "grass_block" in text and "night" in text


def test_useless_answer_while_stuck_hands_the_next_call_to_claude():
    coach = _coach(ollama="keep")
    picks = _run(coach, 200)
    assert coach.asked[:2] == ["ollama", "claude"]
    assert picks[0][1].startswith("Claude coached shelter")


def test_description_says_what_he_is_touching():
    obs = _obs()
    obs["voxel_grid"][:] = 0
    obs["voxel_grid"][4:7, 4:7, 2:6] = 7  # a bedrock box
    obs["voxel_grid"][5, 5, 3:5] = 0      # with him inside
    raw = dict(RAW, block_names={"7": "bedrock", "0": "air"})
    text = describe(obs, raw, None, "has not moved in 10 seconds")
    assert "4 sides, feet and head): bedrock x8; above his head: bedrock; under his feet: bedrock" in text
