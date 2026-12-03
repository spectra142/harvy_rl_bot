"use strict";
const test = require("node:test");
const assert = require("node:assert");
const os = require("os");
const path = require("path");
const Vec3 = require("vec3");
const { nextGoal, held, wornTool } = require("../src/autoplay");
const { Places } = require("../src/places");

test("goals start at wooden tools and skip what is carried or beaten", () => {
  assert.deepStrictEqual(nextGoal({}), { item: "wooden_pickaxe", missing: 1 });
  // An iron pickaxe covers the wooden and stone pickaxe goals.
  assert.strictEqual(nextGoal({ iron_pickaxe: 1 }).item, "stone_sword");
  assert.strictEqual(held({ bread: 2, cooked_beef: 3 }, "food"), 5);
  assert.strictEqual(held({ red_bed: 1 }, "white_bed"), 1);
  assert.strictEqual(held({ water_bucket: 1 }, "bucket"), 1); // filled for obsidian, still the bucket
  const kit = { stone_pickaxe: 1, stone_sword: 1, stone_axe: 1, furnace: 1, bread: 8, red_bed: 1, torch: 5 };
  assert.deepStrictEqual(nextGoal(kit), { item: "torch", missing: 27 });
});

test("a failed goal waits while the next one is tried", () => {
  const now = 1000;
  assert.strictEqual(nextGoal({}, { wooden_pickaxe: now + 1 }, now).item, "stone_pickaxe");
  assert.strictEqual(nextGoal({}, { wooden_pickaxe: now - 1 }, now).item, "wooden_pickaxe");
});

test("places remembers one spot per area, returns the nearest, and persists", () => {
  const file = path.join(os.tmpdir(), `harvy-places-${process.pid}.json`);
  const places = new Places(file);
  places.remember("iron_ore", new Vec3(100, 20, 100));
  places.remember("iron_ore", new Vec3(102, 20, 101)); // same area
  places.remember("iron_ore", new Vec3(10, 20, 10));
  assert.strictEqual(places.spots.iron_ore.length, 2);
  assert.deepStrictEqual(places.nearest(["iron_ore", "deepslate_iron_ore"], new Vec3(0, 20, 0)).spot, [10, 20, 10]);
  places.forget("iron_ore", [10, 20, 10]);
  places.save();
  assert.deepStrictEqual(new Places(file).nearest(["iron_ore"], new Vec3(0, 20, 0)).spot, [102, 20, 101]);
});

test("a nearly broken tool with no spare is replaced; a healthy one or one with a spare is not", () => {
  const tool = (used) => ({ name: "iron_pickaxe", maxDurability: 250, durabilityUsed: used });
  const bot = (items) => ({ inventory: { items: () => items } });
  assert.strictEqual(wornTool(bot([tool(240)])), "iron_pickaxe");
  assert.strictEqual(wornTool(bot([tool(100)])), null);
  assert.strictEqual(wornTool(bot([tool(240), tool(0)])), null);
});

test("run milestones follow the inventory, and the journal survives a restart", () => {
  const { milestonesReached } = require("../src/autoplay");
  const { RunJournal } = require("../src/run");
  assert.deepStrictEqual(milestonesReached({}), []);
  assert.deepStrictEqual(milestonesReached({ oak_log: 3 }), ["wood_collected"]);
  const basic = { stone_pickaxe: 1, stone_sword: 1, cooked_beef: 8 };
  assert.deepStrictEqual(milestonesReached(basic), ["wood_collected", "basic_kit_ready"]);
  const file = path.join(os.tmpdir(), `harvy-run-${process.pid}.json`);
  const run = new RunJournal(file);
  assert.strictEqual(run.record("wood_collected", new Vec3(1.5, 64, -2.5)), true);
  assert.strictEqual(run.record("wood_collected"), false); // recorded once
  const again = new RunJournal(file);
  assert.deepStrictEqual(again.snapshot().milestones, ["wood_collected"]);
  assert.deepStrictEqual(again.milestones.wood_collected.position, [1, 64, -3]);
});

test("a new world starts with empty memory, and the old world's memory comes back", () => {
  const { RunJournal } = require("../src/run");
  const { loadHome, setHome, getHome } = require("../src/home");
  const dir = (w) => path.join(os.tmpdir(), `harvy-worlds-${process.pid}`, w);
  const places = new Places(path.join(dir("old"), "places.json"));
  const run = new RunJournal(path.join(dir("old"), "run.json"));
  loadHome(path.join(dir("old"), "home.json"));
  places.remember("diamond_ore", new Vec3(5, -50, 5));
  run.record("nether_portal_lit");
  setHome(new Vec3(1, 64, 1));

  places.load(path.join(dir("new"), "places.json")); // saves the old world first
  run.load(path.join(dir("new"), "run.json"));
  loadHome(path.join(dir("new"), "home.json"));
  assert.deepStrictEqual(places.spots, {});
  assert.deepStrictEqual(run.snapshot().milestones, []);
  assert.strictEqual(getHome(), null);

  places.load(path.join(dir("old"), "places.json"));
  run.load(path.join(dir("old"), "run.json"));
  loadHome(path.join(dir("old"), "home.json"));
  assert.deepStrictEqual(places.spots.diamond_ore, [[5, -50, 5]]);
  assert.deepStrictEqual(run.snapshot().milestones, ["nether_portal_lit"]);
  assert.deepStrictEqual(getHome(), { x: 1, y: 64, z: 1 });
});
