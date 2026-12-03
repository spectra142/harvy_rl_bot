"use strict";

/**
 * Small automatic behaviours.
 *
 * Always: wear the best armor carried (it never fights the policy for control).
 * When the policy is not driving (no trainer, or during a mission): fight a mob
 * that comes close, run when health is low, eat when hungry, light dark spots.
 * When idle as well: go back for items after dying, and at night head home and
 * sleep. While the policy drives, those choices are its job.
 */

const Vec3 = require("vec3");
const { goals } = require("mineflayer-pathfinder");
const { HOSTILE_MOBS } = require("./constants");
const { fightTick, bowTarget, shieldToEquip } = require("./combat");
const { nextGoal, carried, wornTool, milestonesReached, RETRY_MS, GOALS, NEXT_PHASE } = require("./autoplay");
const { log } = require("./activity");

const THREAT_RANGE = 4;   // blocks
const FLEE_HEALTH = 6;    // 3 hearts
const HUNGRY = 14;        // of 20
const HEAL_BELOW = 14;    // health under this: top up food so it regenerates
const TICK_MS = 250;
const BAD_FOOD = new Set(["rotten_flesh", "spider_eye", "poisonous_potato", "pufferfish", "chicken", "suspicious_stew"]);
// Raw meat is worth cooking first (and a "get food" mission may be about to);
// eat it raw only when starving.
const RAW_MEAT = new Set(["beef", "porkchop", "mutton", "rabbit", "cod", "salmon"]);
const STARVING = 6;
const ARMOR_SLOTS = { helmet: ["head", 5], chestplate: ["torso", 6], leggings: ["legs", 7], boots: ["feet", 8] };
const ARMOR_TIERS = ["leather", "golden", "chainmail", "turtle", "iron", "diamond", "netherite"];
const TORCH_SPACING = 7;          // blocks between torches
const RECOVER_WITHIN_MS = 270_000; // dropped items despawn after 5 minutes
const NIGHT_RETRY_MS = 60_000;
const GOAL_GAP_MS = 5_000;        // pause between goals when playing on its own
const FULL_SLOTS = 3;             // empty slots left when it goes to store things

const GOAL_INDEX = Object.fromEntries(GOALS.map(([item], i) => [item, i]));

/** Whether the hut from Mission.buildHome stands at home (roof and a wall). Unknown (far away) counts as built. */
function homeBuilt(bot, home) {
  const c = new Vec3(Math.floor(home.x), Math.floor(home.y), Math.floor(home.z));
  const roof = bot.blockAt(c.offset(0, 3, 0));
  const wall = bot.blockAt(c.offset(2, 1, 0));
  return !roof || !wall || (roof.boundingBox === "block" && wall.boundingBox === "block");
}

/** Pick at most one reflex for this moment. */
function chooseReflex(bot) {
  const me = bot.entity.position;
  const threat = bot.nearestEntity((e) => HOSTILE_MOBS.has(e.name) && e.position.distanceTo(me) < THREAT_RANGE);
  if (threat) return { kind: bot.health < FLEE_HEALTH ? "flee" : "fight", target: threat };
  // A skeleton or zombie further off: shoot it if a bow and arrows are carried.
  const ranged = bot.health >= FLEE_HEALTH && bowTarget(bot, HOSTILE_MOBS);
  if (ranged) return { kind: "fight", target: ranged };
  // Eat when hungry, or to heal: health only regenerates with hunger at 18 or more.
  if ((bot.food <= HUNGRY || (bot.health < HEAL_BELOW && bot.food < 18)) && !bot.harvyConsuming) {
    const foods = bot.registry.foodsByName;
    const food = bot.inventory.items()
      .filter((i) => foods[i.name] && !BAD_FOOD.has(i.name) && (bot.food <= STARVING || !RAW_MEAT.has(i.name)))
      .sort((a, b) => foods[b.name].foodPoints - foods[a.name].foodPoints)[0];
    if (food) return { kind: "eat", item: food };
  }
  return null;
}

/** Best armor piece in the inventory that beats what is worn, or null. */
function armorUpgrade(bot) {
  const tier = (name) => ARMOR_TIERS.findIndex((t) => name.startsWith(t + "_"));
  for (const item of bot.inventory.items()) {
    const kind = Object.keys(ARMOR_SLOTS).find((k) => item.name.endsWith("_" + k));
    if (!kind) continue;
    const [destination, slot] = ARMOR_SLOTS[kind];
    const worn = bot.inventory.slots[slot];
    if (!worn || tier(item.name) > tier(worn.name)) return { item, destination };
  }
  return null;
}

/** Monsters spawn at block light 0: torch the spot unless one is already close. */
function needsTorch(bot) {
  if (!bot.inventory.items().some((i) => i.name === "torch")) return false;
  const feet = bot.blockAt(bot.entity.position.floored());
  const floor = bot.blockAt(bot.entity.position.floored().offset(0, -1, 0));
  if (!feet || feet.name !== "air" || floor?.boundingBox !== "block" || feet.light > 0) return false;
  if (feet.skyLight > 7 && bot.time.isDay) return false;
  const torches = ["torch", "wall_torch"].map((n) => bot.registry.blocksByName[n].id);
  return !bot.findBlock({ matching: torches, maxDistance: TORCH_SPACING });
}

function startReflexes({ getBot, someoneDriving, mission, getHome, autoplay = false, run = null }) {
  let busy = false;
  let lastTarget = null;
  let lastNightTry = 0;
  let goal = null;         // the goal mission autoplay started last
  let goalState = null;
  let goalEndedAt = 0;
  const blocked = {};      // goal item -> time it may be tried again
  return setInterval(async () => {
    const bot = getBot();
    if (busy || !bot?.harvyReady || !bot.entity) return;
    busy = true;
    try {
      await tick(bot);
    } catch {
      // A failed equip, attack or placement just means trying again next tick.
    } finally {
      busy = false;
    }
  }, TICK_MS);

  async function tick(bot) {
    const armor = armorUpgrade(bot);
    if (armor) {
      log(`Putting on ${armor.item.name.replace(/_/g, " ")}`);
      return bot.equip(armor.item, armor.destination);
    }
    const shield = shieldToEquip(bot);
    if (shield) {
      log("Holding a shield in the off hand");
      return bot.equip(shield, "off-hand");
    }
    if (someoneDriving()) return;
    const reflex = chooseReflex(bot);
    // Switching the held item cancels a dig on the server, and mineflayer then
    // waits forever: eating and torches wait until the block is broken.
    if (reflex && !(reflex.kind === "eat" && bot.targetDigBlock)) return act(bot, reflex);
    if (bot.targetDigBlock) return;
    if (needsTorch(bot)) {
      log("Dark here: placing a torch");
      await bot.equip(bot.inventory.items().find((i) => i.name === "torch"), "hand");
      return bot.placeBlock(bot.blockAt(bot.entity.position.floored().offset(0, -1, 0)), new Vec3(0, 1, 0));
    }
    if (mission.running) return;
    const death = bot.harvyLastDeath;
    if (death) {
      delete bot.harvyLastDeath;
      if (Date.now() - death.time < RECOVER_WITHIN_MS) return mission.recover(bot, death.position);
    }
    if (!bot.time.isDay && Date.now() - lastNightTry > NIGHT_RETRY_MS) {
      lastNightTry = Date.now();
      const home = getHome();
      const homeFar = home && bot.entity.position.distanceTo(new Vec3(home.x, home.y, home.z)) > 16;
      const beds = bot.registry.blocksArray.filter((b) => b.name.endsWith("_bed")).map((b) => b.id);
      if (homeFar || bot.findBlock({ matching: beds, maxDistance: 16 }) || bot.inventory.items().some((i) => i.name.endsWith("_bed"))) {
        return mission.rest(bot, home);
      }
    }
    if (autoplay) return playOnItsOwn(bot);
  }

  function playOnItsOwn(bot) {
    if (goal) {
      // Every goal it ran waits before it is tried again: a "done" store or home
      // build can leave its trigger unchanged (a bag full of kept gear) and would
      // otherwise repeat every few seconds. A mission you started is yours, not judged.
      if (mission.state === goalState) blocked[goal] = Date.now() + RETRY_MS;
      goal = null;
      goalEndedAt = Date.now();
    }
    if (Date.now() - goalEndedAt < GOAL_GAP_MS || bot.health < HEAL_BELOW) return;
    const home = getHome();
    const ready = (name) => (blocked[name] || 0) < Date.now();
    const begin = (name, text, start) => {
      log(text);
      goal = name;
      start();
      goalState = mission.state;
    };
    // Housekeeping first, like a player: empty a full bag, replace a tool before it breaks.
    if (bot.inventory.emptySlotCount() <= FULL_SLOTS && ready("store")) {
      return begin("store", "Bag nearly full: storing things", () => mission.store(bot, home));
    }
    const worn = wornTool(bot);
    if (worn && ready(worn)) {
      return begin(worn, `My ${worn.replace(/_/g, " ")} is about to break: making a new one`, () => mission.start(bot, worn, 1, 1, home));
    }
    const counts = carried(bot);
    for (const name of milestonesReached(counts)) run?.record(name, bot.entity.position);
    const next = nextGoal(counts, blocked);
    // A lit portal near by (Harvy's or one already standing) is a run milestone.
    const portal = run && !run.milestones.nether_portal_lit &&
      bot.findBlock({ matching: bot.registry.blocksByName.nether_portal.id, maxDistance: 32 });
    if (portal) run.record("nether_portal_lit", portal.position);
    // Once it has a bed, a house at home comes next.
    if (home && ready("home_base") && (!next || GOAL_INDEX[next.item] > GOAL_INDEX.white_bed) && !homeBuilt(bot, home)) {
      return begin("home_base", "Next goal: build a home", () => mission.buildHome(bot, home));
    }
    // Ready for the Nether: a lit portal near home.
    if (!next && run && !run.milestones.nether_portal_lit && ready("nether_portal") && !nextGoal(counts)) {
      run.next = "build a Nether portal";
      return begin("nether_portal", "Next goal: build a Nether portal", () => mission.buildPortal(bot, home));
    }
    if (!next) {
      // Everything built so far is done (or waiting after a failure).
      const text = nextGoal(counts) || !run?.milestones.nether_portal_lit ? "waiting to retry a goal that failed" : `${NEXT_PHASE} (not built yet)`;
      if (run && run.next !== text) log(`The run: next is to ${text}`);
      if (run) run.next = text;
      return;
    }
    if (run) run.next = next.item.replace(/_/g, " ");
    begin(next.item, `Next goal: ${next.item.replace(/_/g, " ")}`, () => mission.start(bot, next.item, 1, next.missing, home));
  }

  async function act(bot, reflex) {
    if (reflex.kind === "eat") {
      log(`Hungry: eating ${reflex.item.name.replace(/_/g, " ")}`);
      await bot.equip(reflex.item, "hand");
      bot.harvyConsuming = true;
      await bot.consume().finally(() => { bot.harvyConsuming = false; });
      bot.emit("harvyFoodConsumed");
    } else if (reflex.kind === "fight") {
      if (lastTarget !== reflex.target.id) log(`Defending against a ${reflex.target.name}`);
      lastTarget = reflex.target.id;
      await fightTick(bot, reflex.target);
    } else {
      log(`Low health: running from a ${reflex.target.name}`);
      bot.pathfinder.setGoal(new goals.GoalInvert(new goals.GoalFollow(reflex.target, 16)), true);
      await bot.waitForTicks(60);
      bot.pathfinder.setGoal(null);
    }
  }
}

module.exports = { chooseReflex, armorUpgrade, needsTorch, homeBuilt, startReflexes };
