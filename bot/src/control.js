"use strict";

/**
 * Who drives the bot: the RL policy, or a human on the dashboard.
 *
 * Modes reported to Python with every observation:
 *   "bot"      autopilot on, no recent human input; the policy acts.
 *   "takeover" autopilot on, but a control key was pressed within the last
 *              takeover_seconds; the human drives until they go quiet.
 *   "manual"   autopilot switched off; the human drives until it is switched on.
 *
 * With src/train.py running, Python translates the held keys into the bot's
 * own discrete actions, so everything the human does is something the policy
 * can learn to repeat. Without it, index.js applies the keys directly.
 */

const { log } = require("./activity");

const KEYS = new Set([
  "forward", "back", "left", "right", "jump", "sprint",
  "turn_left", "turn_right", "look_up", "look_down",
  "attack", "mine", "use", "place", "eat",
  "hotbar_1", "hotbar_2", "hotbar_3", "hotbar_4", "hotbar_5",
  "hotbar_6", "hotbar_7", "hotbar_8", "hotbar_9",
]);

// Held keys expire unless the page keeps refreshing them, so a closed tab or a
// dropped connection never leaves the bot walking forever.
const KEY_TTL_MS = 1000;

// Without a trainer the bot applies held keys itself: all at once, every tick.
const TURN_DEGREES_PER_TICK = 5;
// The trainer turns in the policy's own 15-degree steps, so demonstrations stay learnable.
const TRAINER_TURN_STEP = 15;
const MAX_LOOK_PER_POST = 90;
function keysToAction(keys) {
  const k = new Set(keys);
  const hotbar = [...k].find((key) => key.startsWith("hotbar_"));
  return {
    forward: k.has("forward"), back: k.has("back"), left: k.has("left"), right: k.has("right"),
    jump: k.has("jump"), sprint: k.has("sprint"),
    attack: k.has("attack"), mine: k.has("mine"), use: k.has("use"),
    place_block: k.has("place"), eat: k.has("eat"),
    hotbar: hotbar ? Number(hotbar.slice("hotbar_".length)) - 1 : null,
    yaw_delta: (k.has("turn_left") - k.has("turn_right")) * TURN_DEGREES_PER_TICK,
    pitch_delta: (k.has("look_up") - k.has("look_down")) * TURN_DEGREES_PER_TICK,
  };
}

class Control {
  constructor(takeoverSeconds = 5) {
    this.takeoverMs = Math.max(0, Number(takeoverSeconds) || 0) * 1000;
    this.autopilot = true;
    this.keys = [];
    this.keysAt = 0;
    this.lastInputAt = -Infinity;
    this.tapped = new Set();
    this.lastMode = "bot";
    this.look = { yaw: 0, pitch: 0 }; // mouse movement not yet applied, in degrees
  }

  setAutopilot(on) {
    this.autopilot = Boolean(on);
    if (this.autopilot) {
      // Switching autopilot on hands control straight back to the bot.
      this.keys = [];
      this.lastInputAt = -Infinity;
    }
  }

  setKeys(keys) {
    if (!Array.isArray(keys)) return;
    this.keys = [...new Set(keys.filter((k) => KEYS.has(k)))];
    this.keysAt = Date.now();
    if (this.keys.length) this.lastInputAt = this.keysAt;
    for (const k of this.keys) this.tapped.add(k);
  }

  /** Mouse look from the dashboard: degrees left (+yaw) and up (+pitch). */
  addLook(yaw, pitch) {
    const clamp = (v) => Math.max(-MAX_LOOK_PER_POST, Math.min(MAX_LOOK_PER_POST, Number(v) || 0));
    if (!Number.isFinite(Number(yaw)) || !Number.isFinite(Number(pitch))) return;
    this.look.yaw += clamp(yaw);
    this.look.pitch = Math.max(-180, Math.min(180, this.look.pitch + clamp(pitch)));
    this.lastInputAt = Date.now();
  }

  /** All pending mouse look, for applying directly when no trainer runs. */
  takeLook() {
    const look = this.look;
    this.look = { yaw: 0, pitch: 0 };
    return look;
  }

  heldKeys() {
    return Date.now() - this.keysAt > KEY_TTL_MS ? [] : this.keys;
  }

  mode() {
    if (!this.autopilot) return "manual";
    return Date.now() - this.lastInputAt < this.takeoverMs ? "takeover" : "bot";
  }

  snapshot() {
    const mode = this.mode();
    if (mode !== this.lastMode) {
      log({ bot: "Harvy is back in control", takeover: "You took over", manual: "Autopilot off: you have control" }[mode]);
      this.lastMode = mode;
    }
    return {
      mode,
      autopilot: this.autopilot,
      keys: mode === "bot" ? [] : this.heldKeys(),
      takeover_remaining: mode === "takeover"
        ? Math.max(0, (this.takeoverMs - (Date.now() - this.lastInputAt)) / 1000)
        : 0,
    };
  }

  /** Snapshot for the trainer: held keys plus any tapped since the last tick,
   *  so a press shorter than one tick still becomes one action. */
  observe() {
    const state = this.snapshot();
    if (state.mode !== "bot") {
      const keys = new Set([...state.keys, ...this.tapped]);
      // One 15-degree turn per tick until the mouse movement is used up.
      const step = (axis, plus, minus) => {
        if (Math.abs(this.look[axis]) < TRAINER_TURN_STEP) return;
        keys.add(this.look[axis] > 0 ? plus : minus);
        this.look[axis] -= Math.sign(this.look[axis]) * TRAINER_TURN_STEP;
      };
      step("yaw", "turn_left", "turn_right");
      step("pitch", "look_up", "look_down");
      state.keys = [...keys];
    }
    this.tapped.clear();
    return state;
  }
}

module.exports = { Control, KEYS, keysToAction };
