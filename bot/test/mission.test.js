"use strict";

const assert = require("node:assert");
const test = require("node:test");
const registry = require("prismarine-registry")("1.21.1");
const { plan, describe } = require("../src/mission");

const kinds = (steps) => steps.map((s) => `${s.kind}:${s.item}`);

test("already holding the goal means nothing to do", () => {
  assert.deepStrictEqual(plan(registry, { wooden_pickaxe: 1 }, "wooden_pickaxe"), []);
});

test("wooden pickaxe from nothing: logs, planks, sticks, table, pickaxe", () => {
  const steps = plan(registry, {}, "wooden_pickaxe");
  assert.deepStrictEqual(kinds(steps), [
    "mine:log", "craft:oak_planks", "craft:stick", "mine:log", "craft:oak_planks",
    "craft:crafting_table", "craft:wooden_pickaxe",
  ]);
  assert.ok(steps[0].blocks.includes("birch_log"), "any log type counts");
});

test("uses the wood it already holds", () => {
  const steps = plan(registry, { birch_log: 3 }, "wooden_pickaxe");
  assert.ok(steps.every((s) => s.kind !== "mine"));
  assert.ok(kinds(steps).includes("craft:birch_planks"));
});

test("a placed crafting table is used instead of crafting another", () => {
  const steps = plan(registry, { oak_planks: 3, stick: 2 }, "wooden_pickaxe", 1, { crafting_table: true });
  assert.deepStrictEqual(kinds(steps), ["craft:wooden_pickaxe"]);
});

test("iron pickaxe needs a stone pickaxe, a furnace and smelting", () => {
  const k = kinds(plan(registry, {}, "iron_pickaxe"));
  for (const step of ["craft:stone_pickaxe", "mine:raw_iron", "craft:furnace", "smelt:iron_ingot", "craft:iron_pickaxe"]) {
    assert.ok(k.includes(step), step);
  }
  assert.ok(k.indexOf("craft:stone_pickaxe") < k.indexOf("mine:raw_iron"), "tool before ore");
  assert.ok(!k.some((s) => s.includes("deepslate")), "no deepslate detours");
});

test("mob drops are hunted, but never from pets", () => {
  const [step] = plan(registry, {}, "string");
  assert.strictEqual(step.kind, "hunt");
  assert.ok(step.mobs.includes("spider") && !step.mobs.includes("cat"));
});

test("Nether and End items explain why they are out of reach", () => {
  assert.throws(() => plan(registry, {}, "blaze_rod"), /Nether or End/);
  assert.throws(() => plan(registry, {}, "quartz"), /Nether or End/);
  assert.throws(() => plan(registry, {}, "not_an_item"), /not an item/);
});

test("steps read as plain instructions", () => {
  assert.strictEqual(describe({ kind: "smelt", item: "iron_ingot", count: 3, input: "raw_iron" }), "Smelt raw iron into 3× iron ingot");
});

test("wool for a bed comes from sheep, not crafted from spider string", () => {
  const steps = plan(registry, {}, "white_bed", 1);
  const wool = steps.find((s) => s.item === "white_wool");
  assert.strictEqual(wool.kind, "hunt");
  assert.deepStrictEqual(wool.mobs, ["sheep"]);
});

test("cod comes from fishing with a rod, and the rod from sticks and string", () => {
  const steps = plan(registry, {}, "cooked_cod", 1);
  const kinds = steps.map((s) => `${s.kind}:${s.item}`);
  assert.ok(kinds.includes("fish:cod"));
  assert.ok(kinds.includes("craft:fishing_rod"));
  assert.ok(kinds.indexOf("craft:fishing_rod") < kinds.indexOf("fish:cod"));
  assert.deepStrictEqual(plan(registry, { fishing_rod: 1 }, "cod", 2).map((s) => s.kind), ["fish"]);
});

test("home building refuses to dig or wall over anything someone built", () => {
  const { homeObstacle } = require("../src/mission");
  const Vec3 = require("vec3");
  const c = new Vec3(0, 64, 0);
  const world = (extra = {}) => (p) => ({ name: extra[p.toString()] || (p.y < 64 ? "dirt" : "air") });
  assert.strictEqual(homeObstacle(world(), c), null);
  // A chest inside the room, where the hut has no chest: stop.
  const chest = homeObstacle(world({ [c.offset(-1, 0, -1).toString()]: "chest" }), c);
  assert.strictEqual(chest.name, "chest");
  // Its own walls, door and furniture are fine (finishing or re-furnishing its hut).
  assert.strictEqual(homeObstacle(world({ [c.offset(2, 1, 0).toString()]: "cobblestone",
    [c.offset(0, 0, -2).toString()]: "oak_door", [c.offset(1, 0, 1).toString()]: "chest" }), c), null);
  // Planks in the middle of the room are someone's build.
  assert.strictEqual(homeObstacle(world({ [c.offset(0, 1, 0).toString()]: "oak_planks" }), c).name, "oak_planks");
  assert.strictEqual(homeObstacle(() => null, c).name, "an unloaded block");
});

test("cobblestone is mined from stone, never from cobblestone blocks (someone's walls)", () => {
  const steps = plan(registry, { wooden_pickaxe: 1 }, "cobblestone", 3);
  assert.strictEqual(steps[0].kind, "mine");
  assert.ok(steps[0].blocks.includes("stone"));
  assert.ok(!steps[0].blocks.includes("cobblestone"));
});

test("a portal frame is 10 obsidian and 4 corners around a 2x3 inside, and needs open flat ground", () => {
  const { portalFrame, portalProblem } = require("../src/mission");
  const Vec3 = require("vec3");
  const s = new Vec3(0, 64, 0);
  const { parts, inside } = portalFrame(s);
  assert.strictEqual(parts.filter(([, k]) => k === "obsidian").length, 10);
  assert.strictEqual(parts.filter(([, k]) => k === "corner").length, 4);
  assert.strictEqual(inside.length, 6);
  // Every block after the first two goes against one placed before it or the floor.
  const placed = new Set();
  for (const [p] of parts) {
    const touches = [[0, -1, 0], [1, 0, 0], [-1, 0, 0]].some(([x, y, z]) => p.y === 64 || placed.has(p.offset(x, y, z).toString()));
    assert.ok(touches, `nothing to place ${p} against`);
    placed.add(p.toString());
  }
  const world = (extra = {}) => (p) => {
    const name = extra[p.toString()] || (p.y < 64 ? "dirt" : "air");
    return { name, boundingBox: /air|grass|water/.test(name) ? "empty" : "block" };
  };
  assert.strictEqual(portalProblem(world(), s), null);
  assert.strictEqual(portalProblem(world({ [s.offset(0, 2, 2).toString()]: "short_grass" }), s), null);
  assert.match(portalProblem(world({ [s.offset(1, 1, 2).toString()]: "oak_planks" }), s), /oak_planks/);
  assert.match(portalProblem(world({ [s.offset(0, 0, 2).toString()]: "water" }), s), /water/);
  assert.strictEqual(portalProblem(world({ [s.offset(2, -1, 2).toString()]: "air" }), s), "no flat ground");
});

test("a replaced mission stops before the new one starts, and its late result never ends the new one", async () => {
  const { Mission } = require("../src/mission");
  const bot = { registry, entity: {}, health: 20, setControlState() {}, clearControlStates() {},
    pathfinder: { setMovements() {}, stop() {}, setGoal() {} } };
  const mission = new Mission();
  let releaseFirst;
  const order = [];
  mission.launch(bot, "first", async () => {
    await new Promise((r) => { releaseFirst = r; });
    order.push("first ends");
    return "first result";
  });
  await new Promise((r) => setImmediate(r));
  mission.launch(bot, "second", async () => { order.push("second starts"); mission.check(); return "second result"; });
  await new Promise((r) => setImmediate(r));
  assert.deepStrictEqual(order, []); // the second waits
  releaseFirst();
  await mission.current;
  assert.deepStrictEqual(order, ["first ends", "second starts"]);
  assert.strictEqual(mission.state.label, "second");
  assert.strictEqual(mission.state.message, "Mission done: second result");
});
