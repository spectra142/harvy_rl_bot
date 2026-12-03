"use strict";

/**
 * The run: Harvy's default first mission, beating the Ender Dragon from a fresh
 * spawn (README: "The dragon run"). With nothing else to do, Harvy
 * works through it one goal at a time; any mission you start comes first.
 * Built so far: the Overworld preparation, in the plan's order, then a lit Nether
 * portal near home (Mission.buildPortal, run by the reflexes). The first phase
 * not built yet is NEXT_PHASE. Goals it already meets (counting worn
 * armor, the shield in its off hand and better tiers) are skipped; a goal that
 * fails waits RETRY_MS before it is tried again, so Harvy moves on instead of
 * repeating it.
 */

const RETRY_MS = 10 * 60_000;
const TIERS = ["wooden", "golden", "stone", "iron", "diamond", "netherite"];
const COOKED = ["cooked_beef", "cooked_porkchop", "cooked_chicken", "cooked_mutton", "cooked_cod",
  "cooked_salmon", "bread", "baked_potato", "golden_carrot"];

// [item to get, how many]. "food" is cooked meat (see Mission.start).
const GOALS = [
  // First day: tools, furnace, food, a bed, light.
  ["wooden_pickaxe", 1], ["stone_pickaxe", 1], ["stone_sword", 1], ["stone_axe", 1], ["furnace", 1],
  ["food", 8], ["white_bed", 1], ["torch", 32],
  // Iron kit for the Nether.
  ["shield", 1], ["iron_pickaxe", 1], ["bucket", 1], ["iron_sword", 1], ["flint_and_steel", 1],
  ["iron_helmet", 1], ["iron_chestplate", 1], ["iron_leggings", 1], ["iron_boots", 1],
  ["bow", 1], ["arrow", 32],
  // Diamonds (obsidian needs a diamond pickaxe), blocks and food for the trip.
  ["diamond_pickaxe", 1], ["cobblestone", 128], ["food", 24],
];
const NEXT_PHASE = "go through the portal and find a Nether fortress";

// Run milestones (the plan's event names) that the inventory alone can show.
const IRON_KIT = ["iron_pickaxe", "iron_sword", "shield", "bucket", "flint_and_steel",
  "iron_helmet", "iron_chestplate", "iron_leggings", "iron_boots"];
const MILESTONES = [
  ["wood_collected", (c) => Object.keys(c).some((n) => /_(log|planks)$/.test(n)) || held(c, "wooden_pickaxe") > 0],
  ["basic_kit_ready", (c) => held(c, "stone_pickaxe") > 0 && held(c, "stone_sword") > 0 && held(c, "food") >= 8],
  ["iron_kit_ready", (c) => IRON_KIT.every((i) => held(c, i) > 0)],
  ["diamond_pickaxe_ready", (c) => held(c, "diamond_pickaxe") > 0],
  ["overworld_preparation_done", (c) => nextGoal(c) === null],
];

/** Milestones the carried items show, in order. */
function milestonesReached(counts) {
  return MILESTONES.filter(([, met]) => met(counts)).map(([name]) => name);
}

/** Everything carried, worn or in the off hand, by name. */
function carried(bot) {
  const counts = {};
  for (const item of bot.inventory.slots) if (item) counts[item.name] = (counts[item.name] || 0) + item.count;
  return counts;
}

function held(counts, item) {
  if (item === "food") return COOKED.reduce((sum, name) => sum + (counts[name] || 0), 0);
  // A bucket full of water (for obsidian) is still the bucket.
  if (item === "bucket") return ["bucket", "water_bucket", "lava_bucket"].reduce((s, n) => s + (counts[n] || 0), 0);
  if (item.endsWith("_bed")) return Object.keys(counts).filter((n) => n.endsWith("_bed")).reduce((s, n) => s + counts[n], 0);
  const tier = TIERS.findIndex((t) => item.startsWith(t + "_"));
  if (tier < 0) return counts[item] || 0;
  // A stone pickaxe is done once any pickaxe of stone tier or better is carried.
  const kind = item.slice(TIERS[tier].length);
  return TIERS.slice(tier).reduce((sum, t) => sum + (counts[t + kind] || 0), 0);
}

/** A tool about to break (under 15% left) with no spare of the same kind, by name, or null. */
function wornTool(bot) {
  for (const item of bot.inventory.items()) {
    if (!/^(wooden|stone|iron|diamond|netherite)_(pickaxe|axe|sword|shovel)$/.test(item.name) || !item.maxDurability) continue;
    const left = 1 - (item.durabilityUsed || 0) / item.maxDurability;
    const spares = bot.inventory.items().filter((i) => i.name === item.name).length;
    if (left < 0.15 && spares < 2) return item.name;
  }
  return null;
}

/** The first goal not yet met and not waiting after a failure, as {item, missing}, or null. */
function nextGoal(counts, blocked = {}, now = Date.now()) {
  for (const [item, count] of GOALS) {
    const have = held(counts, item);
    if ((blocked[item] || 0) > now || have >= count) continue;
    return { item, missing: count - have };
  }
  return null;
}

module.exports = { nextGoal, carried, held, wornTool, milestonesReached, GOALS, NEXT_PHASE, RETRY_MS };
