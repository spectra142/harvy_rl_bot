from unittest.mock import Mock

from common.benchmarks import Progress


def test_stone_requires_completed_stone_digs():
    info = {"inventory_counts": {"cobblestone": 64}, "reward_signal": {"stone_mined": 0}}
    obs = {"env_danger_level": [0]}
    progress = Progress("break_16_stone", None, info, obs)
    progress.update(obs, info, False)
    assert progress.value == 0
    info["reward_signal"]["stone_mined"] = 16
    progress.update(obs, info, False)
    assert progress.finish()


def test_kills_exclude_player_history():
    env = Mock()
    env.hostile_kill_count.side_effect = [10, 11]
    progress = Progress("kill_1_hostile", env, {}, {"env_danger_level": [0]})
    assert progress.finish()
    assert progress.value == 1


def test_combat_clock_resets_when_danger_passes(monkeypatch):
    times = iter([0, 40, 45, 60, 119, 120])
    monkeypatch.setattr("common.benchmarks.time.monotonic", lambda: next(times))
    danger = {"env_danger_level": [1]}
    progress = Progress("survive_combat_1min", None, {}, danger)
    progress.update(danger, {}, False)
    progress.update({"env_danger_level": [0]}, {}, False)
    progress.update(danger, {}, False)
    progress.update(danger, {}, False)
    assert not progress.finish()
    progress.update(danger, {}, False)
    assert progress.finish()


def test_log_pickup_does_not_count_dropped_logs_twice():
    info = {"inventory_counts": {"oak_log": 20}}
    obs = {"env_danger_level": [0]}
    progress = Progress("gather_8_logs", None, info, obs)
    for count in (24, 20, 24, 20, 24):
        progress.update(obs, {"inventory_counts": {"oak_log": count}}, False)
    assert progress.value == 4
    assert not progress.finish()
    progress.update(obs, {"inventory_counts": {"oak_log": 28}}, False)
    assert progress.finish()
