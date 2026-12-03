"use strict";

const assert = require("node:assert");
const test = require("node:test");
const Vec3 = require("vec3");
const registry = require("prismarine-registry")("1.21.1");
const { armorUpgrade, needsTorch } = require("../src/reflexes");
const { parseCommand, runCommand, HELP } = require("../src/chat");

const item = (name) => ({ name });

test("wears better armor, keeps better armor", () => {
  const slots = [];
  const bot = { inventory: { slots, items: () => [item("iron_helmet"), item("leather_boots"), item("stick")] } };
  assert.deepStrictEqual(armorUpgrade(bot), { item: item("iron_helmet"), destination: "head" });
  slots[5] = item("diamond_helmet");
  assert.deepStrictEqual(armorUpgrade(bot), { item: item("leather_boots"), destination: "feet" });
  slots[8] = item("iron_boots");
  assert.strictEqual(armorUpgrade(bot), null);
});

function darkBot({ light = 0, skyLight = 0, isDay = true, torches = true, torchNearby = false }) {
  return {
    registry, time: { isDay },
    entity: { position: new Vec3(0.5, 64, 0.5) },
    inventory: { items: () => (torches ? [item("torch")] : []) },
    blockAt: (p) => (p.y === 64 ? { name: "air", light, skyLight } : { name: "stone", boundingBox: "block" }),
    findBlock: () => (torchNearby ? {} : null),
  };
}

test("places torches only where it is dark and none is close", () => {
  assert.strictEqual(needsTorch(darkBot({})), true, "cave");
  assert.strictEqual(needsTorch(darkBot({ light: 3 })), false, "already lit");
  assert.strictEqual(needsTorch(darkBot({ skyLight: 15 })), false, "outside by day");
  assert.strictEqual(needsTorch(darkBot({ skyLight: 15, isDay: false })), true, "outside at night");
  assert.strictEqual(needsTorch(darkBot({ torchNearby: true })), false, "torch within range");
  assert.strictEqual(needsTorch(darkBot({ torches: false })), false, "no torches");
});

test("chat commands parse, and others' messages are ignored", () => {
  assert.deepStrictEqual(parseCommand("harvy get iron_pickaxe 2"), { cmd: "get", item: "iron_pickaxe", count: 2 });
  assert.deepStrictEqual(parseCommand("Harvy follow me"), { cmd: "follow", player: null });
  assert.deepStrictEqual(parseCommand("harvy goto 1 64 -3"), { cmd: "goto", target: [1, 64, -3] });
  assert.deepStrictEqual(parseCommand("harvy dance"), { cmd: "help" });
  assert.deepStrictEqual(parseCommand("harvy trust Alex"), { cmd: "help" }); // no trust levels any more
  assert.strictEqual(parseCommand("hello harvy"), null);
});

test("chat commands drive missions and answer", () => {
  const calls = [];
  const mission = new Proxy({ running: false }, { get: (t, k) => (k in t ? t[k] : (...a) => calls.push([k, ...a.slice(1)])) });
  const bot = { health: 19.6, food: 18, entity: { position: new Vec3(10.4, 64, -2.2) }, players: { Owner: { entity: { position: new Vec3(1, 64, 1) } } } };
  let home = null;
  const ctx = { bot, username: "Owner", mission, getHome: () => home, setHome: (p) => (home = { x: Math.floor(p.x), y: p.y, z: Math.floor(p.z) }) };
  assert.match(runCommand({ cmd: "home" }, ctx), /No home yet/);
  assert.strictEqual(runCommand({ cmd: "sethome" }, ctx), "Home set at 10 64 -3");
  runCommand({ cmd: "home" }, ctx);
  runCommand({ cmd: "follow", player: null }, ctx);
  runCommand({ cmd: "come" }, ctx);
  assert.deepStrictEqual(calls.map((c) => c[0]), ["goTo", "follow", "goTo"]);
  assert.deepStrictEqual(calls[1], ["follow", "Owner"]);
  assert.strictEqual(runCommand({ cmd: "status" }, ctx), "Health 20/20, food 18/20, at 10 64 -3, idle");
  assert.strictEqual(runCommand({ cmd: "help" }, ctx), HELP);
});

test("guard and build chat commands", () => {
  const { parseCommand } = require("../src/chat");
  assert.deepStrictEqual(parseCommand("harvy guard"), { cmd: "guard", player: null });
  assert.deepStrictEqual(parseCommand("harvy guard Alex"), { cmd: "guard", player: "Alex" });
  assert.deepStrictEqual(parseCommand("harvy build"), { cmd: "build" });
  assert.deepStrictEqual(parseCommand("harvy portal"), { cmd: "portal" });
});
