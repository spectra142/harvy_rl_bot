"""Coach: an AI model that steps in when Harvy is stuck, and checks on him now and then.

The coach never plays key by key (a model takes seconds to answer). It picks one
of Harvy's skills, the same choice the policy makes, so every pick is recorded
as a demonstration and the policy learns to make it on its own. Models take
5-20 s to answer, so the question runs in the background while Harvy keeps
playing (a bot frozen for 20 s next to a zombie dies).

Ollama (local, free) answers every call. Claude is asked only when Harvy is
stuck again soon after an Ollama rescue, and only if Anthropic credentials are
set up (ANTHROPIC_API_KEY or an `ant auth login` profile).
"""

import json
import logging
import math
import urllib.request
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .action_space import LOW_LEVEL_ACTION_COUNT, SKILL_ACTION_NAMES

logger = logging.getLogger(__name__)

SKILLS = [name.removeprefix("skill_") for name in SKILL_ACTION_NAMES]
SKILL_HELP = {
    "combat": "fight the nearest hostile mob",
    "build": "place blocks from a small saved blueprint",
    "gather": "walk to nearby logs or coal ore and mine them",
    "flee": "run away from hostile mobs",
    "craft": "get materials for and craft the next better pickaxe",
    "eat": "eat food from the inventory",
    "explore": "pick a direction and run that way for a few seconds",
    "shelter": "dig three blocks down and seal the hole above (safe from mobs)",
    "hunt": "kill a nearby animal and cook its meat (when hungry)",
    "mine_iron": "find and mine iron ore, then smelt iron ingots",
    "farm": "harvest ripe wheat, replant it and bake bread",
    "sleep": "walk home and sleep in a bed (night only)",
    "mine_diamonds": "dig down to diamond level, mine a diamond, climb back up (needs an iron pickaxe)",
    "fish": "catch fish with a rod in nearby water (food when there are no animals)",
}
SYSTEM = (
    "You coach Harvy, a Minecraft bot. You get his situation and pick the one skill "
    "he should run next. Answer with JSON only: {\"skill\": ..., \"reason\": ...}. "
    "Use \"keep\" if what he is doing is fine. If he is stuck, what he is doing is not "
    "working: never answer keep or the running skill. Keep the reason under 15 words.\n"
    + "\n".join(f"- {name}: {text}" for name, text in SKILL_HELP.items())
)
SCHEMA = {
    "type": "object",
    "properties": {
        "skill": {"type": "string", "enum": SKILLS + ["keep"]},
        "reason": {"type": "string"},
    },
    "required": ["skill", "reason"],
    "additionalProperties": False,
}
TICKS_PER_SECOND = 20


class Coach:
    def __init__(self, ollama_model: str = "qwen3.5:4b", ollama_url: str = "http://127.0.0.1:11434",
                 claude_model: str = "claude-opus-5-5", stuck_seconds: float = 10,
                 check_minutes: float = 5, timeout: float = 60):
        self.ollama_model = ollama_model
        self.ollama_url = ollama_url.rstrip("/")
        self.claude_model = claude_model
        self.timeout = timeout
        window = int(stuck_seconds * TICKS_PER_SECOND)
        self.positions: deque = deque(maxlen=window)
        self.healths: deque = deque(maxlen=window)
        self.check_steps = int(check_minutes * 60 * TICKS_PER_SECOND)
        # A rescued skill needs time to work before the coach judges it.
        self.cooldown_steps = window + 5 * TICKS_PER_SECOND
        self.steps = 0
        self.last_call = -self.cooldown_steps  # the first rescue need not wait
        self.last_rescue: Optional[Tuple[str, int]] = None  # (who, step)
        self.claude = None  # created on first escalation
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="coach")
        self.pending: Optional[Future] = None
        self.claude_off = False
        self.warned = set()

    def stuck_reason(self, obs: Dict[str, np.ndarray]) -> Optional[str]:
        position = obs["self_position"]
        self.positions.append((float(position[0]), float(position[2])))
        self.healths.append(float(obs["self_health"][0]))
        if len(self.positions) < self.positions.maxlen:
            return None
        seconds = len(self.positions) // TICKS_PER_SECOND
        lost = max(self.healths) - self.healths[-1]
        if lost >= 6:
            return f"lost {lost:.0f} health in the last {seconds} seconds"
        x, z = self.positions[-1]
        if max(math.dist((x, z), p) for p in self.positions) < 1.5:
            return f"has not moved in {seconds} seconds"
        return None

    def advise(self, obs: Dict[str, np.ndarray], raw: Dict[str, Any],
               current_skill: Optional[str]) -> Optional[Tuple[int, str, Dict[str, np.ndarray]]]:
        """Return (skill action index, note for the activity feed, the observation
        the model judged) once an answer is ready, else None."""
        self.steps += 1
        reason = self.stuck_reason(obs)
        if self.pending is not None:
            if not self.pending.done():
                return None
            answer, self.pending = self.pending.result(), None
            return self._decide(*answer, current_skill)
        since = self.steps - self.last_call
        if since < self.cooldown_steps or (reason is None and since < self.check_steps):
            return None
        self.last_call = self.steps
        self.positions.clear()
        self.healths.clear()
        recent_ollama = (self.last_rescue and self.last_rescue[0] == "Ollama"
                         and self.steps - self.last_rescue[1] < 3 * self.cooldown_steps)
        prompt = describe(obs, raw, current_skill, reason)
        self.pending = self.pool.submit(self._consult, prompt, bool(reason and recent_ollama), reason, obs)
        return None

    def _consult(self, prompt: str, escalate: bool, reason: Optional[str], obs):
        answer = self._ask_claude(prompt) if escalate else None
        if answer is not None:
            return "Claude", answer, reason, obs
        return "Ollama", self._ask_ollama(prompt), reason, obs

    def _decide(self, who: str, answer: Optional[str], reason: Optional[str], obs,
                current_skill: Optional[str]):
        skill, why = parse(answer)
        situation = f"stuck: {reason}" if reason else "check-in"
        logger.info("Coach (%s): %s answered %s", situation, who, answer)
        if reason:
            # A useless answer is a failed rescue too, so Claude gets the next one.
            self.last_rescue = (who, self.steps)
        if skill in (None, "keep", current_skill):
            return None
        return LOW_LEVEL_ACTION_COUNT + SKILLS.index(skill), f"{who} coached {skill} ({situation}): {why}", obs

    def _warn(self, key: str, message: str) -> None:
        if key not in self.warned:
            self.warned.add(key)
            logger.warning(message)

    def _ask_ollama(self, prompt: str) -> Optional[str]:
        body = json.dumps({
            "model": self.ollama_model, "stream": False, "format": SCHEMA, "think": False,
            "options": {"temperature": 0},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        }).encode()
        request = urllib.request.Request(f"{self.ollama_url}/api/chat", body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read())["message"]["content"]
        except Exception as exc:  # Ollama down or model missing: the coach just sits out
            self._warn("ollama", f"Coach: Ollama at {self.ollama_url} did not answer ({exc})")
            return None

    def _ask_claude(self, prompt: str) -> Optional[str]:
        if self.claude_off:
            return None
        try:
            import anthropic
            if self.claude is None:
                self.claude = anthropic.Anthropic(timeout=self.timeout, max_retries=1)
            response = self.claude.beta.messages.create(
                model=self.claude_model,
                max_tokens=16000,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                system=SYSTEM,
                messages=[{"role": "user", "content": prompt}],
                output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
            )
        except ImportError:
            self.claude_off = True
            self._warn("claude", "Coach: install the anthropic package to let Claude step in")
            return None
        except Exception as exc:  # anthropic.AuthenticationError and friends
            if type(exc).__name__ in ("AuthenticationError", "PermissionDeniedError") or "credentials" in str(exc).lower():
                self.claude_off = True
            self._warn("claude", f"Coach: Claude unavailable, using Ollama ({exc})")
            return None
        if response.stop_reason == "refusal":
            return None
        return next((b.text for b in response.content if b.type == "text"), None)


def parse(answer: Optional[str]) -> Tuple[Optional[str], str]:
    try:
        data = json.loads(answer or "")
        skill = data.get("skill")
        return (skill if skill in SKILLS + ["keep"] else None), str(data.get("reason", ""))[:120]
    except (json.JSONDecodeError, AttributeError):
        return None, ""


def describe(obs: Dict[str, np.ndarray], raw: Dict[str, Any], current_skill: Optional[str],
             reason: Optional[str]) -> str:
    """Harvy's situation in plain words for the model."""
    me = (raw.get("obs") or {}).get("self", {})
    env = (raw.get("obs") or {}).get("environment", {})
    time_of_day = float(obs["env_time_of_day"][0])
    inventory = sorted(me.get("inventory_counts", {}).items(), key=lambda kv: -kv[1])[:15]
    creatures = [
        f"{e.get('type')} {e.get('distance', 0):.0f} blocks away{' (hostile)' if e.get('hostile') else ''}"
        for e in (raw.get("obs") or {}).get("nearby_entities", [])[:6]
    ]
    names = raw.get("block_names", {})
    grid = obs["voxel_grid"]
    name = lambda x, z, y: names.get(str(int(grid[x, z, y])), "unknown")  # noqa: E731
    # The grid is (x, z, y) with his feet at (5, 5, 3).
    sides = Counter(name(5 + dx, 5 + dz, y) for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)) for y in (3, 4))
    blocks = Counter(names.get(str(int(v)), "unknown") for v in grid.ravel())
    for air in ("air", "cave_air", "void_air"):
        blocks.pop(air, None)
    lines = [
        f"Why you were called: {reason or 'routine check on what he is doing'}.",
        f"Running skill: {current_skill or 'none'}.",
        f"Health {obs['self_health'][0]:.0f}/20, food {obs['self_food'][0]:.0f}/20, height y={obs['self_position'][1]:.0f}.",
        f"Time: {'night' if 12500 < time_of_day < 23500 else 'day'}"
        f"{', in water' if env.get('in_water') else ''}{', can see the sky' if env.get('can_see_sky') else ', underground or covered'}.",
        f"Holding: {me.get('held_item', 'air')}.",
        "Inventory: " + (", ".join(f"{n} x{c}" for n, c in inventory) or "empty") + ".",
        "Nearby creatures: " + ("; ".join(creatures) or "none") + ".",
        "Right next to him (4 sides, feet and head): " + ", ".join(f"{n} x{c}" for n, c in sides.most_common())
        + f"; above his head: {name(5, 5, 5)}; under his feet: {name(5, 5, 2)}.",
        "Blocks within 5 blocks: " + (", ".join(f"{n} x{c}" for n, c in blocks.most_common(10)) or "only air") + ".",
    ]
    return "\n".join(lines)
