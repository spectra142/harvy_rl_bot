"use strict";

const assert = require("node:assert");
const test = require("node:test");
const { Control, keysToAction } = require("../src/control");

test("a tap shorter than one tick still reaches the trainer once", () => {
  const c = new Control(5);
  assert.strictEqual(c.observe().mode, "bot");
  c.setKeys(["attack", "not_a_key"]);
  c.setKeys([]);
  const state = c.observe();
  assert.strictEqual(state.mode, "takeover");
  assert.deepStrictEqual(state.keys, ["attack"]);
  assert.deepStrictEqual(c.observe().keys, []);
});

test("autopilot switch: off keeps control with the human, on hands it back", () => {
  const c = new Control(5);
  c.setAutopilot(false);
  assert.strictEqual(c.observe().mode, "manual");
  c.setKeys(["forward"]);
  c.setAutopilot(true);
  assert.strictEqual(c.observe().mode, "bot");
});

test("held keys expire when the page stops refreshing them", () => {
  const c = new Control(5);
  c.setAutopilot(false);
  c.setKeys(["forward"]);
  assert.deepStrictEqual(c.snapshot().keys, ["forward"]);
  c.keysAt -= 2000;
  assert.deepStrictEqual(c.snapshot().keys, []);
});

test("held keys become one combined action when no trainer is running", () => {
  const a = keysToAction(["forward", "sprint", "turn_left", "look_down", "place", "hotbar_3"]);
  assert.strictEqual(a.forward, true);
  assert.strictEqual(a.sprint, true);
  assert.strictEqual(a.place_block, true);
  assert.strictEqual(a.hotbar, 2);
  assert.ok(a.yaw_delta > 0 && a.pitch_delta < 0);
  assert.deepStrictEqual(keysToAction([]).yaw_delta, 0);
});

test("mouse look counts as taking over and turns in 15-degree steps for the trainer", () => {
  const c = new Control(5);
  c.addLook(40, -20);
  assert.strictEqual(c.mode(), "takeover");
  assert.deepStrictEqual(c.observe().keys.sort(), ["look_down", "turn_left"]);
  assert.deepStrictEqual(c.observe().keys, ["turn_left"]);
  assert.deepStrictEqual(c.observe().keys, []); // 10 degrees left over, under one step
  c.addLook("nope", 5);
  assert.deepStrictEqual(c.takeLook(), { yaw: 10, pitch: -5 });
  assert.deepStrictEqual(c.takeLook(), { yaw: 0, pitch: 0 });
});
