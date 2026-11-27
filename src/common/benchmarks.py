"""Shared metrics for the standalone evaluator and the baseline runner."""
import time

TASKS = {
    "survive_5min": {"max_steps": 6000, "target": 300, "kind": "survival"},
    "gather_8_logs": {"max_steps": 4000, "target": 8, "kind": "logs"},
    "break_16_stone": {"max_steps": 8000, "target": 16, "kind": "stone"},
    "kill_1_hostile": {"max_steps": 2000, "target": 1, "kind": "hostile"},
    "survive_combat_1min": {"max_steps": 6000, "target": 60, "kind": "combat"},
}


class Progress:
    def __init__(self, name, env, info, obs):
        self.task = TASKS[name]
        self.env = env
        self.kind = self.task["kind"]
        self.previous = self.count(info) if self.kind == "logs" else 0
        self.started = time.monotonic()
        self.danger_since = self.started if obs["env_danger_level"][0] >= .5 else None
        self.initial_kills = env.hostile_kill_count() if self.kind == "hostile" else 0
        self.value = 0.0

    def count(self, info):
        items = info["inventory_counts"]
        return sum(n for k, n in items.items() if k.endswith("_log"))

    def update(self, obs, info, died):
        now = time.monotonic()
        if self.kind == "stone":
            self.value += info["reward_signal"]["stone_mined"]
        elif self.kind == "logs":
            current = self.count(info)
            self.value += max(0, current - self.previous)
            self.previous = current
        elif self.kind == "survival":
            self.value = 0 if died else now - self.started
        elif self.kind == "combat":
            if died or obs["env_danger_level"][0] < .5:
                self.danger_since = None
                self.value = 0
            else:
                if self.danger_since is None:
                    self.danger_since = now
                self.value = now - self.danger_since

    def finish(self):
        if self.kind == "hostile":
            self.value = self.env.hostile_kill_count() - self.initial_kills
        return self.value >= self.task["target"]
