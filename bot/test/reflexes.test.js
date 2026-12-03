"use strict";

const assert = require("node:assert");
const test = require("node:test");
const Vec3 = require("vec3");
const registry = require("prismarine-registry")("1.21.1");
const { chooseReflex } = require("../src/reflexes");

function fakeBot({ health = 20, food = 20, items = [], mobs = [] }) {
  const entities = mobs.map(([name, dist], id) => ({ id, name, position: new Vec3(dist, 64, 0), height: 1.9 }));
  return {
    health, food, registry,
    entity: { position: new Vec3(0, 64, 0) },
    inventory: { items: () => items.map((n) => ({ name: n })) },
    nearestEntity: (match) => entities.filter(match).sort((a, b) => a.position.x - b.position.x)[0] || null,
    world: { raycast: () => null }, // clear line of sight
  };
}

test("fights a close hostile, runs when health is low", () => {
  assert.strictEqual(chooseReflex(fakeBot({ mobs: [["zombie", 2]] })).kind, "fight");
  assert.strictEqual(chooseReflex(fakeBot({ health: 4, mobs: [["zombie", 2]] })).kind, "flee");
  assert.strictEqual(chooseReflex(fakeBot({ mobs: [["zombie", 10], ["cow", 1]] })), null);
});

test("eats the most filling safe food when hungry", () => {
  const r = chooseReflex(fakeBot({ food: 10, items: ["rotten_flesh", "bread", "cooked_beef"] }));
  assert.strictEqual(r.kind, "eat");
  assert.strictEqual(r.item.name, "cooked_beef");
  assert.strictEqual(chooseReflex(fakeBot({ food: 10, items: ["rotten_flesh"] })), null);
  assert.strictEqual(chooseReflex(fakeBot({ food: 18, items: ["bread"] })), null);
});

test("keeps raw meat for cooking unless starving", () => {
  assert.strictEqual(chooseReflex(fakeBot({ food: 10, items: ["beef"] })), null);
  assert.strictEqual(chooseReflex(fakeBot({ food: 5, items: ["beef"] })).item.name, "beef");
});

test("shoots a far hostile only with a bow and arrows, never an enderman", () => {
  const bow = ["bow", "arrow"];
  assert.strictEqual(chooseReflex(fakeBot({ items: bow, mobs: [["skeleton", 12]] })).target.name, "skeleton");
  assert.strictEqual(chooseReflex(fakeBot({ items: ["bow"], mobs: [["skeleton", 12]] })), null);
  assert.strictEqual(chooseReflex(fakeBot({ items: bow, mobs: [["enderman", 12]] })), null);
  assert.strictEqual(chooseReflex(fakeBot({ items: bow, mobs: [["skeleton", 40]] })), null);
});

test("eats to heal when hurt even if not very hungry", () => {
  assert.strictEqual(chooseReflex(fakeBot({ health: 10, food: 16, items: ["bread"] })).kind, "eat");
  assert.strictEqual(chooseReflex(fakeBot({ health: 10, food: 19, items: ["bread"] })), null);
});
