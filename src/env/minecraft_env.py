"""Gymnasium environment bridging Python RL to the Mineflayer bot."""

import gymnasium as gym
import socket
import json
import logging
import time
import numpy as np
from typing import Optional, Tuple, Dict, Any

from .observation import build_observation, get_observation_space
from .action_space import action_index_to_command, get_action_space, human_action, ACTION_NAMES
from .rewards import RewardCalculator
from skills.skill_executor import SkillExecutor
from skills.combat_skill import CombatSkill
from skills.build_skill import BuildSkill
from skills.gather_skill import GatherSkill
from skills.flee_skill import FleeSkill
from skills.craft_skill import CraftSkill
from skills.eat_skill import EatSkill
from skills.explore_skill import ExploreSkill
from skills.shelter_skill import ShelterSkill
from skills.mission_skills import HuntSkill, MineIronSkill, FarmSkill, SleepSkill, MineDiamondsSkill, FishSkill

logger = logging.getLogger(__name__)

# How long to wait for the Mineflayer bot to come back (respawn, kick, reconnect)
# before giving up on a step.
BOT_READY_WAIT_S = 60.0


class MinecraftEnv(gym.Env):
    """Low-level Minecraft RL environment."""

    metadata = {"render_modes": ["human"], "render_fps": 20}

    def __init__(
        self,
        host: str = "localhost",
        port: int = 9876,
        max_episode_steps: int = 6000,
        tcp_timeout: float = 30.0,
        reward_config: Optional[Dict[str, Any]] = None,
        render_mode: Optional[str] = None,
        coach: Any = None,
    ):
        super().__init__()
        self.host = host
        self.port = port
        self.max_episode_steps = max_episode_steps
        self.tcp_timeout = tcp_timeout
        self.render_mode = render_mode

        self.action_space = get_action_space()
        self.observation_space = get_observation_space()

        reward_config = reward_config or {}
        self.reward_calculator = RewardCalculator(**reward_config)

        self.sock: Optional[socket.socket] = None
        self.current_step = 0
        self.episode_reward = 0.0
        self._last_obs: Optional[Dict[str, np.ndarray]] = None
        self._last_raw_obs: Optional[Dict[str, Any]] = None
        self._last_info: Optional[Dict[str, Any]] = None
        self._recv_buffer = b""
        self._recv_queue: list = []
        # Human demonstrations from the dashboard, handed to the training
        # callback through the next step's info["demonstrations"].
        self._demos: list = []
        self.demo_count = 0
        self.learning_stats: Optional[Dict[str, Any]] = None
        self.coach = coach
        self._coach_note: Optional[str] = None

        # Skill framework.
        self.skill_executor = SkillExecutor([
            CombatSkill(), BuildSkill(), GatherSkill(), FleeSkill(),
            CraftSkill(), EatSkill(), ExploreSkill(), ShelterSkill(),
            HuntSkill(), MineIronSkill(), FarmSkill(), SleepSkill(), MineDiamondsSkill(), FishSkill(),
        ])

    # ------------------------------------------------------------------
    # Connection helpers
    # ------------------------------------------------------------------
    def _connect(self) -> None:
        if self.sock is not None:
            return

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self.tcp_timeout)
        try:
            sock.connect((self.host, self.port))
            logger.info("Connected to bot at %s:%s", self.host, self.port)
            self.sock = sock
        except OSError as e:
            sock.close()
            self.sock = None
            logger.error("Failed to connect to bot: %s", e)
            raise

    def _mark_socket_dead(self) -> None:
        sock, self.sock = self.sock, None
        self._recv_buffer = b""
        self._recv_queue.clear()
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def _send(self, payload: Dict[str, Any]) -> None:
        if not self.sock:
            return
        try:
            msg = json.dumps(payload) + "\n"
            self.sock.sendall(msg.encode("utf-8"))
        except (BrokenPipeError, ConnectionResetError, OSError) as e:
            logger.error("Failed to send: %s", e)
            self._mark_socket_dead()

    def _recv(self) -> Optional[Dict[str, Any]]:
        if not self.sock:
            return None

        # Drain any complete messages already queued.
        while self._recv_queue:
            payload = self._recv_queue.pop(0)
            if payload is not None:
                return payload

        try:
            while True:
                data = self.sock.recv(8192)
                if not data:
                    self._mark_socket_dead()
                    return None
                self._recv_buffer += data
                while b"\n" in self._recv_buffer:
                    line, self._recv_buffer = self._recv_buffer.split(b"\n", 1)
                    try:
                        payload = json.loads(line.decode("utf-8", errors="replace"))
                        self._recv_queue.append(payload)
                    except json.JSONDecodeError:
                        continue
                if self._recv_queue:
                    return self._recv_queue.pop(0)
        except (socket.timeout, ConnectionResetError, OSError) as e:
            logger.error("Failed to receive: %s", e)
            self._mark_socket_dead()
            return None

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        self.reward_calculator.reset()
        self.current_step = 0
        self.episode_reward = 0.0
        self.skill_executor.reset()

        if self.sock is None:
            self._connect()

        # Tell the bot to reset control state.
        raw, obs = self._exchange({"reset": True, "seq": 0, "status": self._status("reset")})
        if self._control_mode(raw) != "bot":
            raw, obs = self._human_control(raw, obs)
        self.reward_calculator.prev_health = float(obs["self_health"][0])
        self.reward_calculator.prev_inventory_sum = float(obs["inventory"].sum())
        info = self._build_info(raw)
        return obs, info

    def step(
        self, action: int
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        self.current_step += 1
        action = int(np.clip(action, 0, self.action_space.n - 1))

        action = self._coach_override(action)

        # Resolve high-level skill actions to low-level commands.
        low_action = action
        skill_reward = 0.0
        skill_done = False
        skill_info: Dict[str, Any] = {}
        if self.skill_executor.is_skill_action(action) or self.skill_executor.active_skill:
            if self._last_obs is not None and self._last_raw_obs is not None:
                low_action, skill_reward, skill_done, skill_info = self.skill_executor.step(
                    action, self._last_obs, self._last_raw_obs
                )

        command = {**action_index_to_command(low_action), **skill_info.get("command", {})}
        raw, obs = self._exchange({
            "action": command, "seq": self.current_step,
            "status": self._status(ACTION_NAMES[low_action], skill_info.get("action")),
        })

        reward_signal = raw.get("reward_signal", {})
        reward = self.reward_calculator.compute(obs, reward_signal) + skill_reward
        self.episode_reward += reward

        # A dashboard user took over: pause the policy until they hand control back.
        if self._control_mode(raw) != "bot" and not raw.get("terminated"):
            raw, obs = self._human_control(raw, obs)

        terminated = bool(raw.get("terminated", False))
        truncated = self.current_step >= self.max_episode_steps

        info = self._build_info(raw)
        info["step"] = self.current_step
        info["episode_reward"] = self.episode_reward
        info["reward_signal"] = reward_signal
        info["termination_reason"] = (
            "death" if terminated else ("timeout" if truncated else None)
        )
        info["skill_info"] = skill_info
        info["hostiles_killed"] = reward_signal.get("hostiles_killed", 0)
        if skill_done:
            info["skill_done"] = True
        if self._demos:
            info["demonstrations"], self._demos = self._demos, []
        return obs, reward, terminated, truncated, info

    def note_learning(self, stats: Dict[str, Any]) -> None:
        """Called by the training callback after it learns from demonstrations."""
        self.learning_stats = stats

    def hostile_kill_count(self):
        self._send({"query": "hostile_kills"})
        reply = self._recv()
        if not reply or "kills" not in reply:
            raise ConnectionError("Missing server kill statistics")
        return int(reply["kills"])

    def render(self) -> None:
        if self.render_mode != "human" or self._last_raw_obs is None:
            return
        obs = self._last_raw_obs.get("obs", {}).get("self", {})
        logger.info(
            "Step %s | Health %.1f | Reward %.2f",
            self.current_step,
            obs.get("health", 0),
            self.episode_reward,
        )

    def close(self) -> None:
        self._mark_socket_dead()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _exchange(self, payload: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        """Send one message and return (raw, obs), waiting out bot reconnects."""
        deadline = time.monotonic() + BOT_READY_WAIT_S
        while True:
            self._send(payload)
            raw = self._recv()
            if raw is None:
                raise ConnectionError(f"No response from bot at {self.host}:{self.port}")
            if raw.get("error") != "bot_not_ready" or time.monotonic() > deadline:
                break
            # The bot is respawning or reconnecting and did not apply the action.
            time.sleep(1.0)
        obs = build_observation(raw)
        if obs is None:
            raise ConnectionError(f"Invalid observation from bridge: {raw.get('error', 'missing obs')}")
        self._last_obs = obs
        self._last_raw_obs = raw
        return raw, obs

    def _status(self, action_name: str, skill_action: Optional[str] = None) -> Dict[str, Any]:
        """Trainer state the bot shows on its dashboard."""
        skill = self.skill_executor.active_skill
        return {
            "action": action_name,
            "skill": skill.name if skill else None,
            "skill_action": skill_action,
            "step": self.current_step,
            "episode_reward": round(self.episode_reward, 3),
            "demos": self.demo_count,
            "learning": self.learning_stats,
            "coach": self._coach_note,
        }

    def _coach_override(self, action: int) -> int:
        """Let the AI coach pick a skill when Harvy is stuck; the pick is a demonstration."""
        if self.coach is None or self._last_obs is None:
            return action
        active = self.skill_executor.active_skill
        advice = self.coach.advise(self._last_obs, self._last_raw_obs, active.name if active else None)
        if advice is None:
            return action
        action, self._coach_note, judged_obs = advice
        logger.info(self._coach_note)
        self._demos.append((judged_obs, action))
        self.demo_count += 1
        return action

    @staticmethod
    def _control_mode(raw: Dict[str, Any]) -> str:
        return (raw.get("control") or {}).get("mode", "bot")

    def _human_control(self, raw: Dict[str, Any], obs: Dict[str, np.ndarray]):
        """Let the dashboard user drive until they hand control back.

        These ticks are not PPO steps: the policy is paused and earns no reward.
        Each (observation, action) the human takes is kept as a demonstration
        for the training callback to imitate. Idle ticks are not recorded, so
        the bot does not learn to stand still.
        """
        # A human interrupts the policy's skill; a mission was started by the
        # craft skill, which must stay active to see the result.
        if self._control_mode(raw) != "mission":
            self.skill_executor.reset()
        tick = 0
        while self._control_mode(raw) != "bot" and not raw.get("terminated"):
            action = human_action(raw["control"].get("keys", []), tick)
            tick += 1
            if action is not None:
                self._demos.append((obs, action))
                self.demo_count += 1
            raw, obs = self._exchange({
                "action": action_index_to_command(action or 0),
                "seq": self.current_step,
                "status": self._status(self._control_mode(raw)),
            })
            # Keep health/inventory baselines current so the next policy step
            # is not rewarded for what the human did.
            self.reward_calculator.compute(obs, raw.get("reward_signal", {}))
        return raw, obs

    def _build_info(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        obs = raw.get("obs", {})
        self_data = obs.get("self", {})
        return {
            "health": self_data.get("health", 20.0),
            "food": self_data.get("food", 20.0),
            "position": list(self_data.get("position", [0.0, 64.0, 0.0])),
            "held_item": self_data.get("held_item", "air"),
            "inventory_counts": dict(self_data.get("inventory_counts", {})),
            "overridden": raw.get("overridden", False),
        }
