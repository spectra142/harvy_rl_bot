"use strict";

/**
 * Missions: "have N of item X in the inventory".
 *
 * plan() works out how from what Harvy already carries, using the server
 * version's own recipes, block drops, harvest tools and mob loot from
 * minecraft-data. Mission runs it: before every step it re-plans from the real
 * inventory, so lucky drops, a different wood type or a lost item are handled
 * by simply planning again.
 */

const Vec3 = require("vec3");
const { goals, Movements } = require("mineflayer-pathfinder");
const { inventoryCounts } = require("./observations");
const { releaseAllControls } = require("./actions");
const { log } = require("./activity");
const { bestWeapon, fightTick } = require("./combat");
const { HOSTILE_MOBS } = require("./constants");

// minecraft-data has no furnace recipes.
// shortcut: common smelts only; add rows when a mission needs another one.
const SMELTS = {
  iron_ingot: "raw_iron", gold_ingot: "raw_gold", copper_ingot: "raw_copper",
  stone: "cobblestone", smooth_stone: "stone", glass: "sand", brick: "clay_ball",
  charcoal: "oak_log", cooked_beef: "beef", cooked_porkchop: "porkchop",
  cooked_chicken: "chicken", cooked_mutton: "mutton", cooked_cod: "cod",
  cooked_salmon: "salmon", baked_potato: "potato",
};

// minecraft-data has no dimension info.
// shortcut: hand list of Nether/End-only sources; travelling there is not supported.
const OTHER_DIMENSION = new Set([
  "blaze", "ghast", "wither_skeleton", "piglin", "piglin_brute", "hoglin", "magma_cube",
  "strider", "zoglin", "shulker", "ender_dragon", "wither",
  "nether_quartz_ore", "nether_gold_ore", "ancient_debris", "glowstone", "soul_sand",
  "soul_soil", "netherrack", "nether_wart", "crimson_stem", "warped_stem", "basalt",
  "blackstone", "magma_block", "shroomlight", "end_stone", "chorus_plant", "chorus_flower",
]);

// Pets, villagers and golems are never hunted for drops.
// Farm animals: what they drop is got from them first (wool from sheep, not string).
const PASSIVE = new Set(["sheep", "cow", "pig", "chicken", "rabbit", "mooshroom"]);
// minecraft-data leaves sheep wool out of its loot tables (the colour varies).
// shortcut: white wool only, the common colour; add rows for dyed sheep if needed.
const EXTRA_LOOT = { white_wool: ["sheep"] };
const NEVER_HUNT = new Set([
  "player", "cat", "wolf", "parrot", "horse", "donkey", "mule", "llama", "trader_llama", "fox",
  "axolotl", "allay", "villager", "wandering_trader", "iron_golem", "snow_golem",
]);

const TOOL_TIERS = ["wooden", "stone", "iron", "diamond", "netherite", "golden"];
// Crop block -> what to plant back after harvesting it.
const SEEDS = { wheat: "wheat_seeds", carrots: "carrot", potatoes: "potato", beetroots: "beetroot_seeds" };
const CROPS = new Set(Object.keys(SEEDS));
// Kept back when storing items in a chest.
// Kept out of "store": what a player carries around, stations included, so the
// next mission does not craft a fresh crafting table or furnace.
const KEEP = /(_pickaxe|_axe|_shovel|_hoe|_sword|_helmet|_chestplate|_leggings|_boots|_bed|bucket)$|^(torch|shield|bow|arrow|crafting_table|furnace|chest|flint_and_steel|obsidian)$/;
// "food" means cooked meat: from raw meat already carried, or the nearest animal.
const COOKED = { beef: "cooked_beef", porkchop: "cooked_porkchop", chicken: "cooked_chicken", mutton: "cooked_mutton", cod: "cooked_cod", salmon: "cooked_salmon" };
const MEAT_FROM = { cow: "beef", pig: "porkchop", chicken: "chicken", sheep: "mutton" };
const CHESTS = ["chest", "trapped_chest", "barrel"];
const PLACED_LOOKING = new Set(["cobblestone", "cobbled_deepslate", "mossy_cobblestone"]);
const FISH = new Set(["cod", "salmon"]);
// "store" leaves this much behind: dirt to build with, cobblestone for tools.
// The run carries 128 cobblestone into the Nether, so "store" leaves that much.
const KEEP_SOME = { dirt: 32, cobblestone: 128 };
const GUARD_RANGE = 10;      // hostiles this close to the guarded player get attacked
// Building blocks for the home, best first.
const BUILD_BLOCKS = ["cobblestone", "cobbled_deepslate", "stone", "andesite", "granite", "diorite", "tuff",
  "oak_planks", "spruce_planks", "birch_planks", "dirt"];
// Terrain the home may be built over; anything else means someone built there.
const NATURAL = /^(air|cave_air|grass_block|dirt|coarse_dirt|rooted_dirt|podzol|mycelium|mud|clay|sand|red_sand|gravel|stone|deepslate|tuff|andesite|granite|diorite|calcite|snow|snow_block|ice|water|torch|wall_torch|short_grass|tall_grass|fern|large_fern|dead_bush|vine|moss_block|moss_carpet|sweet_berry_bush|sugar_cane|.*_(log|leaves|ore|flower|tulip|mushroom|sapling)|dandelion|poppy|azure_bluet|allium|oxeye_daisy|cornflower|lily_of_the_valley)$/;

/**
 * The first block in the 5x5x5 home footprint around `c` that neither is
 * natural terrain nor already what the hut puts there, as {position, name};
 * null when building is safe. `blockAt` returns null for unloaded blocks.
 */
function homeObstacle(blockAt, c) {
  const furniture = { "0,0": /_bed$/, "0,1": /_bed$/, "1,1": /^chest$/, "-1,1": /^furnace$/, "1,0": /^crafting_table$/ };
  for (let y = -1; y <= 3; y++) {
    for (let x = -2; x <= 2; x++) {
      for (let z = -2; z <= 2; z++) {
        const position = c.offset(x, y, z);
        const block = blockAt(position);
        if (!block) return { position, name: "an unloaded block" };
        if (NATURAL.test(block.name)) continue;
        const edge = Math.max(Math.abs(x), Math.abs(z)) === 2;
        const doorway = x === 0 && z === -2 && (y === 0 || y === 1);
        const own = doorway ? /_door$/ : y === -1 || y === 3 || edge ? null : y === 0 ? furniture[`${x},${z}`] : undefined;
        if (own === null ? BUILD_BLOCKS.includes(block.name) : own?.test(block.name)) continue;
        return { position, name: block.name };
      }
    }
  }
  return null;
}
/**
 * A Nether portal frame for a player standing at `s`, two blocks in front of it
 * (+z): 10 obsidian and 4 corner blocks of anything, in an order where each
 * block has a neighbour to go against. The 2x3 inside is where the portal forms.
 */
function portalFrame(s) {
  const at = (x, y) => s.offset(x, y, 2);
  const parts = [[at(-1, 0), "corner"], [at(2, 0), "corner"], [at(0, 0), "obsidian"], [at(1, 0), "obsidian"]];
  for (let y = 1; y <= 3; y++) parts.push([at(-1, y), "obsidian"], [at(2, y), "obsidian"]);
  parts.push([at(-1, 4), "corner"], [at(2, 4), "corner"], [at(0, 4), "obsidian"], [at(1, 4), "obsidian"]);
  const inside = [0, 1].flatMap((x) => [1, 2, 3].map((y) => at(x, y)));
  const floor = [-1, 0, 1, 2].map((x) => at(x, -1));
  return { parts, inside, floor };
}

/**
 * Why a portal can't go up for a player standing at `s`, or null: it needs flat,
 * open, dry ground (nothing to dig, so nothing built gets broken).
 */
function portalProblem(blockAt, s) {
  const { parts, inside, floor } = portalFrame(s);
  for (const p of [s, s.offset(0, 1, 0), ...parts.map(([q]) => q), ...inside]) {
    const block = blockAt(p);
    if (!block) return "not loaded";
    if (block.name === "obsidian") continue; // a frame started before
    if (block.boundingBox !== "empty" || /water|lava/.test(block.name)) return `${block.name} in the way`;
  }
  for (const p of [s.offset(0, -1, 0), ...floor]) if (blockAt(p)?.boundingBox !== "block") return "no flat ground";
  return null;
}

// Where each ore is most common (Minecraft 1.18+). With none in sight, a mission
// digs down to this height before searching; it climbs back up when it ends.
const ORE_DEPTH = { diamond: -58, redstone: -58, lapis_lazuli: 0, raw_gold: -16, raw_iron: 16, emerald: 100 };
const MAX_DEPTH = 12;
const MAX_STEPS = 80;        // re-plans per mission
const SEARCH_RANGE = 48;     // blocks
const STATION_RANGE = 32;  // a table or furnace this close is used, not re-crafted
const HOME_RANGE = 16;     // stations placed this close to home stay there
const MAX_EXPLORES = 6;      // random walks per step before giving up
const LOW_HEALTH = 6;
const isLog = (name) => name.endsWith("_log") && !name.startsWith("stripped_");

/**
 * Returns the steps that turn `inventory` into one holding `count` of `item`.
 * `stations` says which of crafting_table / furnace are already placed nearby.
 * Throws an Error whose message explains why it cannot be done.
 */
function plan(registry, inventory, item, count = 1, stations = {}) {
  const { Recipe } = require("prismarine-recipe")(registry);
  if (!registry.itemsByName[item]) throw new Error(`"${item}" is not an item in Minecraft ${registry.version.minecraftVersion}`);
  const inv = { ...inventory };
  const steps = [];
  const error = obtain(item, count, []);
  if (error) throw new Error(error);
  return steps;

  // Each method edits inv/steps and returns null, or returns why it failed
  // after rolling its edits back.
  function obtain(name, n, path) {
    if (have(name) >= n) return null;
    if (path.includes(name)) return `circular recipe for ${name}`;
    if (path.length > MAX_DEPTH) return `${item} needs too many steps`;
    const sub = [...path, name];
    let firstError = null;
    const fromAnimal = (EXTRA_LOOT[name] || []).some((m) => PASSIVE.has(m)) ||
      registry.entityLootArray.some((loot) => PASSIVE.has(loot.entity) && loot.drops.some((d) => d.item === name && d.dropChance >= 0.5));
    const methods = FISH.has(name) ? [fish, hunt] : fromAnimal ? [hunt, craft, smelt, mine] : [craft, smelt, hunt, mine];
    for (const method of methods) {
      const error = attempt(() => method(name, n - have(name), sub));
      if (!error) return null;
      firstError = pickError(firstError, error);
    }
    return firstError;
  }

  function attempt(fn) {
    const savedInv = { ...inv };
    const savedLen = steps.length;
    const error = fn();
    if (error) {
      for (const k of Object.keys(inv)) delete inv[k];
      Object.assign(inv, savedInv);
      steps.length = savedLen;
    }
    return error;
  }

  function have(name) {
    return inv[name] || 0;
  }

  function craft(name, need, path) {
    const recipes = Recipe.find(registry.itemsByName[name].id);
    if (!recipes.length) return `no recipe for ${name}`;
    let firstError = null;
    for (const recipe of rankRecipes(recipes)) {
      const error = attempt(() => {
        const result = recipe.delta.find((d) => d.count > 0);
        const crafts = Math.ceil(need / result.count);
        for (const d of recipe.delta.filter((d) => d.count < 0)) {
          const error = obtain(registry.items[d.id].name, -d.count * crafts, path);
          if (error) return error;
        }
        if (recipe.requiresTable && !stations.crafting_table) {
          const error = obtain("crafting_table", 1, path);
          if (error) return error;
        }
        for (const d of recipe.delta) add(registry.items[d.id].name, d.count * crafts);
        steps.push({ kind: "craft", item: name, count: result.count * crafts, crafts, table: recipe.requiresTable });
        return null;
      });
      if (!error) return null;
      firstError = pickError(firstError, error);
    }
    return firstError;
  }

  // Prefer recipes whose ingredients we hold, or can make from what we hold,
  // so birch logs become birch planks rather than a trip for oak. Ties go to
  // the lowest item ids: the basic materials (oak, cobblestone) over cherry or
  // bamboo. Deepslate is avoided outright: it only appears deep underground.
  function rankRecipes(recipes) {
    const score = (recipe) => recipe.delta.filter((d) => d.count < 0).reduce((sum, d) => {
      const name = registry.items[d.id].name;
      if (have(name) >= -d.count) return sum + 2;
      const madeFromHeld = Recipe.find(d.id).some((r) => r.delta.every((x) => x.count > 0 || have(registry.items[x.id].name) > 0));
      return sum + (madeFromHeld ? 1 : 0);
    }, 0);
    const ids = (recipe) => recipe.delta.filter((d) => d.count < 0).reduce((sum, d) => sum + d.id, 0);
    const deep = (recipe) => recipe.delta.some((d) => registry.items[d.id].name.includes("deepslate"));
    return recipes.map((r) => [score(r) - (deep(r) ? 0.5 : 0), ids(r), r])
      .sort((a, b) => b[0] - a[0] || a[1] - b[1]).map((x) => x[2]);
  }

  function smelt(name, need, path) {
    const input = SMELTS[name];
    if (!input) return `${name} cannot be smelted`;
    const error = obtain(input, need, path);
    if (error) return error;
    const fuel = ["coal", "charcoal"].find((f) => have(f) > 0) ||
      Object.keys(inv).find((k) => inv[k] > 0 && (k.endsWith("_planks") || isLog(k))) || "coal";
    const fuelCount = Math.ceil(need / (fuel === "coal" || fuel === "charcoal" ? 8 : 1.5));
    const fuelError = obtain(fuel, fuelCount + (fuel === input ? need : 0), path);
    if (fuelError) return fuelError;
    if (!stations.furnace) {
      const error = obtain("furnace", 1, path);
      if (error) return error;
    }
    add(input, -need);
    add(fuel, -fuelCount);
    add(name, need);
    steps.push({ kind: "smelt", item: name, count: need, input, fuel, fuelCount });
    return null;
  }

  function hunt(name, need) {
    const mobs = [...(EXTRA_LOOT[name] || []), ...registry.entityLootArray
      .filter((loot) => loot.drops.some((d) => d.item === name && d.dropChance >= 0.5))
      .map((loot) => loot.entity)]
      .filter((mob) => !NEVER_HUNT.has(mob));
    if (!mobs.length) return `no mob drops ${name}`;
    const here = mobs.filter((m) => !OTHER_DIMENSION.has(m));
    if (!here.length) return `${name} comes from ${mobs.join(" / ")} in the Nether or End, and I can't travel there yet`;
    add(name, need);
    steps.push({ kind: "hunt", item: name, count: need, mobs: here });
    return null;
  }

  function fish(name, need, path) {
    const error = obtain("fishing_rod", 1, path);
    if (error) return error;
    add(name, need);
    steps.push({ kind: "fish", item: name, count: need });
    return null;
  }

  function mine(name, need, path) {
    // Blocks crafted from more items than they yield (iron_block, crafting_table,
    // furnace) are not found in the world; wheat (un-crafted from hay) still is.
    const crafted = (b) => Recipe.find(registry.itemsByName[b.name]?.id ?? -1)
      .some((r) => r.delta.reduce((sum, d) => sum + d.count, 0) < 0);
    // blockLoot knows crops and silk-touch drops; older block.drops covers the rest.
    const drops = (b) => registry.blockLoot?.[b.name]?.drops.filter((d) => !d.silkTouch).map((d) => d.item) ??
      b.drops.map((i) => registry.items[i]?.name);
    const sources = registry.blocksArray.filter((b) => drops(b).includes(name) && !crafted(b));
    if (!sources.length) return `I don't know where to find ${name}`;
    let here = sources.filter((b) => !OTHER_DIMENSION.has(b.name));
    if (!here.length) return `${name} is found in the Nether or End, and I can't travel there yet`;
    // Cobblestone blocks in the world are nearly always someone's walls: get it from stone.
    if (PLACED_LOOKING.has(name) && here.some((b) => b.name !== name)) here = here.filter((b) => b.name !== name);
    const primary = here.find((b) => b.name === name) || here[0];
    const tools = Object.keys(primary.harvestTools || {}).map((t) => registry.items[t].name);
    if (tools.length && !tools.some((t) => have(t) > 0)) {
      const tier = (t) => TOOL_TIERS.findIndex((p) => t.startsWith(p + "_"));
      const made = tools.sort((a, b) => tier(a) - tier(b)).find((t) => !attempt(() => obtain(t, 1, path)));
      if (!made) return `cannot make a tool to mine ${primary.name}`;
    }
    add(name, need);
    // Any log type will do in the world; re-planning then picks matching planks.
    steps.push(isLog(name)
      ? { kind: "mine", item: "log", count: need, blocks: registry.blocksArray.filter((b) => isLog(b.name)).map((b) => b.name) }
      : { kind: "mine", item: name, count: need, blocks: here.map((b) => b.name) });
    return null;
  }

  function add(name, n) {
    inv[name] = (inv[name] || 0) + n;
  }
}

function foodTarget(bot, places = null) {
  const inventory = inventoryCounts(bot);
  const raw = Object.keys(COOKED).find((meat) => inventory[meat] > 0);
  if (raw) return COOKED[raw];
  const animal = bot.nearestEntity((e) => MEAT_FROM[e.name] && e.position.distanceTo(bot.entity.position) < SEARCH_RANGE);
  if (animal) return COOKED[MEAT_FROM[animal.name]];
  const remembered = places?.nearest(Object.keys(MEAT_FROM), bot.entity.position);
  if (remembered) return COOKED[MEAT_FROM[remembered.name]];
  // No animals anywhere it knows of: fish, if there is open water.
  if (bot.findBlock({ matching: bot.registry.blocksByName.water.id, maxDistance: SEARCH_RANGE })) return "cooked_cod";
  return "cooked_beef";
}

// "Can't travel to the Nether" explains more than "no recipe".
function pickError(current, next) {
  return !current || (next.includes("can't travel") && !current.includes("can't travel")) ? next : current;
}

function describe(step) {
  if (step.kind === "fish") return `Fish for ${step.count}× ${pretty(step.item)}`;
  const what = `${step.count}× ${step.item.replace(/_/g, " ")}`;
  if (step.kind === "mine") return `Mine ${what}`;
  if (step.kind === "craft") return `Craft ${what}${step.table ? " at a crafting table" : ""}`;
  if (step.kind === "smelt") return `Smelt ${step.input.replace(/_/g, " ")} into ${what}`;
  return `Hunt ${step.mobs.join(" / ")} for ${what}`;
}

const pretty = (name) => name.replace(/_/g, " ");
const tier = (name) => TOOL_TIERS.findIndex((p) => name.startsWith(p + "_"));


// Solid, non-falling blocks safe to stand on while pillaring up.
const SCAFFOLD = new Set(["dirt", "cobblestone", "cobbled_deepslate", "andesite", "diorite", "granite", "tuff", "netherrack", "stone"]);

// The pathfinder pillars and bridges with blocks it carries. Left to itself it
// spends cobblestone a tool recipe needs; a player builds with dirt.
function missionMovements(bot) {
  const movements = new Movements(bot);
  movements.scafoldingBlocks = ["dirt", "netherrack"].map((n) => bot.registry.itemsByName[n]?.id).filter((id) => id != null);
  return movements;
}

/** Runs one mission at a time on the live bot. */
class Mission {
  constructor(places = null) {
    this.places = places; // remembered spots to try before exploring at random
    this.state = null;
    this.bot = null;
    this.cancelled = false;
  }

  get running() {
    return this.state?.status === "running";
  }

  snapshot() {
    return this.state && { ...this.state };
  }

  /** Get `count` of `item` into the inventory, or `more` on top of what it holds. */
  start(bot, item, count, more = 0, home = null) {
    this.home = home;
    item = String(item || "").trim().toLowerCase().replace(/\s+/g, "_");
    if (item === "food" && bot?.entity) item = foodTarget(bot, this.places);
    count = parseInt(count, 10) || 1;
    if (more > 0 && bot?.entity) count = (inventoryCounts(bot)[item] || 0) + Number(more);
    count = Math.max(1, Math.min(576, count));
    this.launch(bot, `get ${count}× ${pretty(item)}`, async () => {
      try {
        return await this.obtain(item, count);
      } finally {
        await this.packUp(home);
        await this.climbBack();
      }
    });
  }

  /** Walk home (when one is set and far away), then sleep. */
  rest(bot, home) {
    this.launch(bot, "go home and sleep", async () => {
      if (home && this.bot.entity.position.distanceTo(new Vec3(home.x, home.y, home.z)) > 8) {
        this.state.message = "Walking home";
        await this.goto(new goals.GoalNear(home.x, home.y, home.z, 2), 300_000);
      }
      return this.sleepNow();
    });
  }

  goTo(bot, x, y, z) {
    const target = [x, y, z].map(Number);
    if (!target.every(Number.isFinite)) throw new Error("go to needs three numbers: x y z");
    const where = target.map(Math.round).join(" ");
    this.launch(bot, `go to ${where}`, async () => {
      this.state.message = `Walking to ${where}`;
      await this.goto(new goals.GoalNear(...target, 1), 300_000);
      return `arrived at ${where}`;
    });
  }

  follow(bot, name) {
    name = String(name || "").trim();
    if (!name) throw new Error("follow needs a player name");
    this.launch(bot, `follow ${name}`, async () => {
      // Runs until stopped; losing sight of the player for 10 s ends it.
      let followed = null;
      for (let lost = 0; lost < 50;) {
        this.check();
        const entity = this.bot.players[name]?.entity;
        this.state.message = entity ? `Following ${name}` : `Looking for ${name}`;
        if (entity) {
          lost = 0;
          // A dynamic GoalFollow tracks the player itself; re-setting it every
          // tick throws the path away before the bot can move.
          if (entity !== followed) this.bot.pathfinder.setGoal(new goals.GoalFollow(entity, 2), true);
          followed = entity;
        } else {
          lost++;
          followed = null;
        }
        await this.bot.waitForTicks(4);
      }
      throw new Error(`lost sight of ${name}`);
    });
  }

  /** Walk back to where Harvy died and pick its dropped items up. */
  recover(bot, position) {
    const where = `${Math.floor(position.x)} ${Math.floor(position.y)} ${Math.floor(position.z)}`;
    this.launch(bot, `recover items at ${where}`, async () => {
      this.state.message = `Walking back to ${where}`;
      // The death spot may be up a tree or mid-air; the drops fall to the ground below it.
      await this.goto(new goals.GoalNear(position.x, position.y, position.z, 2), 120_000)
        .catch(() => this.goto(new goals.GoalNearXZ(position.x, position.z, 2), 120_000));
      const carried = () => this.bot.inventory.items().reduce((sum, i) => sum + i.count, 0);
      const before = carried();
      const tried = new Set();
      for (let i = 0; i < 30; i++) {
        this.check();
        // Skip drops already walked to: they may be stuck in leaves or out of reach.
        const drop = this.bot.nearestEntity((e) => e.name === "item" && !tried.has(e.id) && e.position.distanceTo(position) < 16);
        if (!drop) break;
        tried.add(drop.id);
        this.state.message = "Picking up items";
        await this.pickUp(drop.position);
      }
      const gained = carried() - before;
      if (gained > 0) return `got ${gained} items back at ${where}`;
      if (tried.size) throw new Error(`couldn't reach the ${tried.size} dropped stacks at ${where}`);
      return `nothing left to pick up at ${where}`;
    });
  }

  /** Sleep in a bed nearby, placing one from the inventory if needed. */
  sleep(bot) {
    this.launch(bot, "sleep", () => this.sleepNow());
  }

  async sleepNow() {
    const beds = this.bot.registry.blocksArray.filter((b) => b.name.endsWith("_bed")).map((b) => b.id);
    let bed = this.bot.findBlock({ matching: beds, maxDistance: STATION_RANGE });
    if (!bed) {
      const carried = this.bot.inventory.items().find((i) => i.name.endsWith("_bed"));
      if (!carried) throw new Error("no bed nearby or in the inventory");
      bed = await this.station(carried.name);
    }
    await this.goto(new goals.GoalNear(bed.position.x, bed.position.y, bed.position.z, 2));
    this.state.message = "Sleeping";
    await this.bot.sleep(bed);
    while (this.bot.isSleeping) {
      this.check();
      await this.bot.waitForTicks(20);
    }
    return "slept through the night";
  }

  /** Put everything except tools, armor, food and torches into a chest (at home, when one is set). */
  store(bot, home = null) {
    this.launch(bot, home ? "store items at home" : "store items in a chest", async () => {
      if (home && this.bot.entity.position.distanceTo(new Vec3(home.x, home.y, home.z)) > 8) {
        this.state.message = "Walking home to store items";
        await this.goto(new goals.GoalNear(home.x, home.y, home.z, 2), 300_000);
      }
      const chestId = this.bot.registry.blocksByName.chest.id;
      if (!this.bot.findBlock({ matching: chestId, maxDistance: STATION_RANGE }) && !this.have("chest")) {
        await this.obtain("chest", 1);
      }
      const block = await this.station("chest");
      // Decide amounts first: the inventory is not refreshed while a chest is open.
      const foods = this.bot.registry.foodsByName;
      const amounts = Object.entries(inventoryCounts(this.bot))
        .filter(([name]) => !KEEP.test(name) && !foods[name])
        .map(([name, n]) => [name, n - (KEEP_SOME[name] || 0)]) // a stack of dirt and cobblestone stays
        .filter(([, n]) => n > 0);
      const chest = await this.bot.openContainer(block);
      let stored = 0;
      try {
        for (const [name, n] of amounts) {
          this.check();
          await chest.deposit(this.bot.registry.itemsByName[name].id, null, n).then(() => { stored += n; }).catch(() => {});
        }
      } finally {
        chest.close();
      }
      return `stored ${stored} items`;
    });
  }

  /** Stay near a player and fight hostile mobs that come close to them. */
  guard(bot, name) {
    name = String(name || "").trim();
    if (!name) throw new Error("guard needs a player name");
    this.launch(bot, `guard ${name}`, async () => {
      const bot = this.bot;
      let followed = null;
      for (let lost = 0; lost < 50;) {
        this.check();
        const player = bot.players[name]?.entity;
        if (!player) {
          lost++;
          followed = null;
          this.state.message = `Looking for ${name}`;
          await bot.waitForTicks(4);
          continue;
        }
        lost = 0;
        const threat = bot.nearestEntity((e) => HOSTILE_MOBS.has(e.name) && e.position.distanceTo(player.position) < GUARD_RANGE);
        if (threat) {
          this.state.message = `Protecting ${name} from a ${pretty(threat.name)}`;
          followed = null;
          if (bot.entity.position.distanceTo(threat.position) > 3) {
            bot.pathfinder.setGoal(new goals.GoalFollow(threat, 2), true);
            await bot.waitForTicks(4);
          } else {
            bot.pathfinder.setGoal(null);
            await fightTick(bot, threat);
          }
          continue;
        }
        this.state.message = `Guarding ${name}`;
        if (player !== followed) bot.pathfinder.setGoal(new goals.GoalFollow(player, 3), true);
        followed = player;
        await bot.waitForTicks(4);
      }
      throw new Error(`lost sight of ${name}`);
    });
  }

  /** Build a 5x5 stone hut at home: walls, roof, a door, and its bed, chest and furnace inside. */
  buildHome(bot, home) {
    if (!home) throw new Error("set a home first");
    this.launch(bot, "build a home", async () => {
      const bot = this.bot;
      const c = new Vec3(Math.floor(home.x), Math.floor(home.y), Math.floor(home.z));
      if (bot.entity.position.distanceTo(c) > 32) {
        this.state.message = "Walking home to build";
        await this.goto(new goals.GoalNear(c.x, c.y, c.z, 3), 300_000);
      }
      // Never dig into or wall over something already built at the home point.
      const obstacle = homeObstacle((p) => bot.blockAt(p), c);
      if (obstacle) {
        const { x, y, z } = obstacle.position;
        throw new Error(`${pretty(obstacle.name)} at ${x} ${y} ${z} is in the way; not building a home here`);
      }
      const at = (x, y, z) => c.offset(x, y, z);
      const solid = (p) => bot.blockAt(p)?.boundingBox === "block";
      const parts = [];
      for (let y = -1; y <= 3; y++) {
        for (let x = -2; x <= 2; x++) {
          for (let z = -2; z <= 2; z++) {
            const edge = Math.max(Math.abs(x), Math.abs(z)) === 2;
            const doorway = x === 0 && z === -2 && (y === 0 || y === 1);
            if (y === -1 || y === 3 || (edge && !doorway)) parts.push(at(x, y, z));
          }
        }
      }
      // Bottom up; the roof from the walls inwards, so every block has a neighbour to go against.
      const ring = (p) => Math.max(Math.abs(p.x - c.x), Math.abs(p.z - c.z));
      const todo = parts.filter((p) => !solid(p)).sort((a, b) => a.y - b.y || ring(b) - ring(a));
      const blocks = () => bot.inventory.items().filter((i) => BUILD_BLOCKS.includes(i.name)).reduce((s, i) => s + i.count, 0);
      if (blocks() < todo.length) await this.obtain("cobblestone", this.have("cobblestone") + todo.length - blocks());
      if (!bot.inventory.items().some((i) => i.name.endsWith("_door"))) await this.obtain("oak_door", 1);

      // Work from just inside the doorway: everything is within reach from there.
      const spot = at(0, 0, -1);
      this.state.message = "Clearing the inside";
      await this.goto(new goals.GoalNear(spot.x, spot.y, spot.z, 1), 300_000);
      for (let x = -1; x <= 1; x++) for (let z = -2; z <= 1; z++) for (let y = 0; y <= 2; y++) {
        if (z === -2 && (x !== 0 || y === 2)) continue; // the front wall, except the doorway
        await this.clearBlock(at(x, y, z));
      }
      await this.goto(new goals.GoalBlock(spot.x, spot.y, spot.z), 30_000);
      this.state.message = `Building walls and roof (${todo.length} blocks)`;
      let missed = 0;
      for (const p of todo) {
        this.check();
        if (!(await this.placeAt(p, (i) => BUILD_BLOCKS.includes(i.name)))) missed++;
      }
      this.state.message = "Putting in the door and furniture";
      await this.placeAt(at(0, 0, -2), (i) => i.name.endsWith("_door"));
      // The bed runs from where it is placed away from the bot: (0,0,0) to (0,0,1).
      const furniture = [[at(0, 0, 0), (i) => i.name.endsWith("_bed")], [at(1, 0, 1), (i) => i.name === "chest"],
        [at(-1, 0, 1), (i) => i.name === "furnace"], [at(1, 0, 0), (i) => i.name === "crafting_table"]];
      for (const [p, match] of furniture) await this.placeAt(p, match);
      return missed ? `built the home, but ${missed} blocks could not be placed` : "built the home";
    });
  }

  /** Place an item matching `match` at `p` against any solid neighbour. Returns whether it is there now. */
  async placeAt(p, match) {
    const bot = this.bot;
    const item = bot.inventory.items().find(match);
    if (!item) return false;
    const here = bot.blockAt(p);
    if (here?.boundingBox === "block") return true;
    // Grass and flowers are in the way; water and air are not.
    if (here && !here.name.endsWith("air") && !/water|lava/.test(here.name)) await bot.dig(here).catch(() => {});
    for (const face of [new Vec3(0, 1, 0), new Vec3(1, 0, 0), new Vec3(-1, 0, 0), new Vec3(0, 0, 1), new Vec3(0, 0, -1), new Vec3(0, -1, 0)]) {
      const ref = bot.blockAt(p.minus(face));
      if (ref?.boundingBox !== "block") continue;
      await bot.equip(item, "hand");
      await bot.placeBlock(ref, face).catch(() => {});
      await bot.waitForTicks(2);
      if (bot.blockAt(p)?.name !== here?.name) return true;
    }
    return false;
  }

  /** Get 10 obsidian, build a portal frame on open ground near home, and light it. */
  buildPortal(bot, home) {
    this.launch(bot, "build a Nether portal", async () => {
      const bot = this.bot;
      this.home = home;
      if (this.have("obsidian") < 10) await this.obtain("obsidian", 10);
      if (!this.have("flint_and_steel")) await this.obtain("flint_and_steel", 1);
      const blocks = () => bot.inventory.items().filter((i) => BUILD_BLOCKS.includes(i.name)).reduce((s, i) => s + i.count, 0);
      if (blocks() < 4) await this.obtain("cobblestone", this.have("cobblestone") + 4);
      const centre = home ? new Vec3(Math.floor(home.x), Math.floor(home.y), Math.floor(home.z)) : bot.entity.position.floored();
      if (bot.entity.position.distanceTo(centre) > 24) {
        this.state.message = "Walking home to build the portal";
        await this.goto(new goals.GoalNear(centre.x, centre.y, centre.z, 3), 300_000);
      }
      // Just outside the hut (and inside the home range, so missions never mine the frame).
      let s = null;
      for (let r = 5; r <= 12 && !s; r++) {
        for (let dx = -r; dx <= r && !s; dx++) for (let dz = -r; dz <= r && !s; dz++) {
          if (Math.max(Math.abs(dx), Math.abs(dz)) !== r) continue;
          for (const dy of [0, -1, 1, -2, 2]) {
            const spot = centre.offset(dx, dy, dz);
            if (!portalProblem((p) => bot.blockAt(p), spot)) { s = spot; break; }
          }
        }
      }
      if (!s) throw new Error("found no flat, open ground near home for a portal");
      const { parts, inside } = portalFrame(s);
      this.state.message = `Building the portal at ${s.x} ${s.y} ${s.z + 2}`;
      log(this.state.message);
      await this.goto(new goals.GoalBlock(s.x, s.y, s.z), 60_000);
      for (const [p, kind] of parts) {
        this.check();
        const match = kind === "obsidian" ? (i) => i.name === "obsidian" : (i) => BUILD_BLOCKS.includes(i.name);
        if (!(await this.placeAt(p, match))) throw new Error(`couldn't place the ${kind} at ${p.x} ${p.y} ${p.z}`);
      }
      // Fire needs air: grass or flowers inside would stop the portal lighting.
      for (const p of inside) if (bot.blockAt(p)?.name !== "air") await bot.dig(bot.blockAt(p)).catch(() => {});
      const bottom = bot.blockAt(parts[2][0]);
      for (let i = 0; i < 3 && bot.blockAt(inside[0])?.name !== "nether_portal"; i++) {
        await bot.equip(bot.inventory.items().find((it) => it.name === "flint_and_steel"), "hand");
        await bot.activateBlock(bottom, new Vec3(0, 1, 0)).catch(() => {});
        await bot.waitForTicks(10);
      }
      if (bot.blockAt(inside[0])?.name !== "nether_portal") throw new Error("built the frame, but it won't light");
      const { x, y, z } = inside[0];
      return `lit a Nether portal at ${x} ${y} ${z}`;
    });
  }

  /**
   * Make obsidian the way players do: pour water over still lava. Only lava on
   * solid ground (mined obsidian can't drop into more lava), away from home, and
   * with dry ground right beside it to pour from. The water stays: scooped up, it
   * leaves a pit beside the lava that the pathfinder steps into as lava flows in.
   * Returns false with no such lava in sight.
   */
  async castObsidian() {
    const bot = this.bot;
    const home = this.home && new Vec3(this.home.x, this.home.y, this.home.z);
    const lava = bot.findBlock({
      matching: bot.registry.blocksByName.lava.id, maxDistance: SEARCH_RANGE, useExtraInfo: (b) =>
        Number(b.getProperties().level) === 0 && bot.blockAt(b.position.offset(0, -1, 0))?.boundingBox === "block" &&
        bot.blockAt(b.position.offset(0, 1, 0))?.name === "air" && this.bank(b.position) &&
        !(home && b.position.distanceTo(home) <= HOME_RANGE),
    });
    if (!lava) return false;
    if (!this.have("water_bucket")) await this.fillBucket();
    log(`Pouring water on lava at ${lava.position} to make obsidian`);
    this.state.message = "Making obsidian from lava";
    await this.standOnBank(lava.position);
    await bot.equip(bot.inventory.items().find((i) => i.name === "water_bucket"), "hand");
    // A full bucket aims through the lava at the ground under it.
    await bot.lookAt(lava.position.offset(0.5, 0.05, 0.5), true);
    await bot.waitForTicks(2); // the server aims the bucket with the last look it was sent
    bot.activateItem();
    await bot.waitForTicks(30); // let the water turn the lava around it to obsidian
    return true;
  }

  /**
   * Dry ground right beside liquid at `p`, to use a bucket from, or null. From
   * any further back the bot's line of sight clips the bank's top edge, and the
   * server takes the click as aimed at the bank: a full bucket then pours onto
   * the bank (its current pushes the bot into lava) and an empty one does nothing.
   */
  bank(p) {
    for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const q = p.offset(dx, 0, dz);
      if (this.bot.blockAt(q)?.boundingBox === "block" && this.bot.blockAt(q.offset(0, 1, 0))?.name === "air" &&
        this.bot.blockAt(q.offset(0, 2, 0))?.name === "air") return q;
    }
    return null;
  }

  async standOnBank(p) {
    const q = this.bank(p);
    await this.goto(new goals.GoalBlock(q.x, q.y + 1, q.z), 60_000);
    await this.bot.waitForTicks(4); // stop drifting off the block's middle
  }

  /** Whether lava touches block position `p` (lava flows into a hole left there). */
  nextToLava(p) {
    return [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]]
      .some(([x, y, z]) => this.bot.blockAt(p.offset(x, y, z))?.name === "lava");
  }

  /** Fill an empty bucket at the nearest still water that no lava touches. */
  async fillBucket() {
    const bot = this.bot;
    if (!this.have("bucket")) await this.obtain("bucket", 1);
    const water = bot.findBlock({ matching: bot.registry.blocksByName.water.id, maxDistance: SEARCH_RANGE,
      useExtraInfo: (b) => Number(b.getProperties().level) === 0 && !this.nextToLava(b.position) && this.bank(b.position) });
    if (!water) throw new Error("found no water to fill a bucket");
    this.state.message = "Filling a bucket with water";
    await this.standOnBank(water.position);
    await bot.equip(bot.inventory.items().find((i) => i.name === "bucket"), "hand");
    await bot.lookAt(water.position.offset(0.5, 0.85, 0.5), true); // its surface
    await bot.waitForTicks(2);
    bot.activateItem();
    await bot.waitForTicks(5);
    if (!this.have("water_bucket")) throw new Error("the bucket didn't fill");
  }

  launch(bot, label, body) {
    if (!bot?.entity) throw new Error("bot is not in a world");
    if (this.running) this.stop("replaced by a new mission");
    this.bot = bot;
    this.state = { label, status: "running", message: "Starting", plan: [] };
    log(`Mission started: ${label}`);
    this.current = this.run(body, this.state, this.current);
  }

  stop(reason) {
    if (!this.running) return;
    this.cancelled = true;
    this.finish("stopped", `Mission stopped: ${reason}`);
    this.bot.pathfinder?.stop();
    this.bot.stopDigging?.();
  }

  finish(status, message) {
    Object.assign(this.state, { status, message });
    log(message);
    this.state.notify?.(message); // missions started from chat report back there
  }

  async run(body, state, previous) {
    // A replaced mission runs on until its next check(): never let two run at once.
    await previous;
    if (this.state !== state) return; // replaced again while waiting
    const bot = this.bot;
    this.cancelled = false;
    this.placed = [];         // stations this mission put down from the inventory
    this.chestsChecked = false;
    this.surface = null;      // where it was before digging down for ore
    this.lostIngredients = 0;
    bot.harvyMission = true;
    releaseAllControls(bot);
    try {
      bot.pathfinder.setMovements(missionMovements(bot));
      const result = await body();
      if (!this.cancelled) this.finish("done", `Mission done: ${result}`);
    } catch (err) {
      if (!this.cancelled) this.finish("failed", `Mission failed: ${err.message}`);
    } finally {
      bot.harvyMission = false;
      bot.pathfinder.stop();
      bot.pathfinder.setGoal(null);
      releaseAllControls(bot);
    }
  }

  async obtain(item, count) {
    for (let i = 0; i < MAX_STEPS; i++) {
      this.check();
      const steps = plan(this.bot.registry, inventoryCounts(this.bot), item, count, this.stations());
      this.state.plan = steps.map(describe);
      if (!steps.length) return `holding ${count}× ${pretty(item)}`;
      // Like a player: look in nearby chests before going out to gather.
      if (!this.chestsChecked && steps.some((s) => s.kind !== "craft")) {
        this.chestsChecked = true;
        if (await this.fromChests(steps)) continue;
      }
      this.state.message = this.state.plan[0];
      log(`Mission step: ${this.state.plan[0]}`);
      await this[steps[0].kind](steps[0]);
    }
    throw new Error("it took too many steps");
  }

  check() {
    if (this.cancelled) throw new Error("stopped");
    if (this.bot.health < LOW_HEALTH) throw new Error("health is low, stopping to stay alive");
  }

  stations() {
    const near = (name) => Boolean(this.bot.findBlock({ matching: this.bot.registry.blocksByName[name].id, maxDistance: STATION_RANGE }));
    return { crafting_table: near("crafting_table"), furnace: near("furnace") };
  }

  have(name) {
    const inv = inventoryCounts(this.bot);
    return name === "log" ? Object.keys(inv).filter(isLog).reduce((s, k) => s + inv[k], 0) : inv[name] || 0;
  }

  async mine(step) {
    const bot = this.bot;
    const ids = step.blocks.map((n) => bot.registry.blocksByName[n].id);
    const unreachable = new Set();
    const home = this.home && new Vec3(this.home.x, this.home.y, this.home.z);
    const usable = (block) => {
      if (unreachable.has(block.position.toString())) return false;
      // Never quarry the home (its walls, floor and anything built around it).
      if (home && !CROPS.has(block.name) && block.position.distanceTo(home) <= HOME_RANGE) return false;
      if (block.harvestTools && !bot.inventory.items().some((i) => block.harvestTools[i.type])) return false;
      // Its hole would fill with lava, with the drop (and the bot picking it up) in it.
      if (block.name === "obsidian" && this.nextToLava(block.position)) return false;
      // Only fully grown crops drop their harvest.
      return !CROPS.has(block.name) ||
        // Block properties come back as strings ("7"), so compare as numbers.
        Number(block.getProperties().age) === bot.registry.blocks[block.type].states.find((s) => s.name === "age").num_values - 1;
    };
    const target = this.have(step.item) + step.count;
    let unreachableInARow = 0;
    for (let tries = 0, explores = 0; this.have(step.item) < target; tries++) {
      this.check();
      // A drop by chance (flint from gravel, 10%) needs many more blocks than the block itself.
      const perItem = step.blocks.includes(step.item) || step.item === "log" ? 4 : 30;
      if (tries > step.count * perItem + 10) throw new Error(`could not collect ${pretty(step.item)}`);
      const block = bot.findBlock({ matching: ids, maxDistance: SEARCH_RANGE, useExtraInfo: usable });
      if (!block) {
        if (step.item === "obsidian" && (await this.castObsidian())) continue;
        const depth = ORE_DEPTH[step.item];
        if (depth !== undefined && !this.surface && bot.entity.position.y > depth + 10) {
          await this.digDown(depth, step.item);
          continue;
        }
        if (++explores > MAX_EXPLORES) throw new Error(`found no ${pretty(step.blocks[0])} nearby`);
        await this.explore(step.blocks);
        continue;
      }
      const tool = bot.inventory.items().filter((i) => block.harvestTools?.[i.type]).sort((a, b) => tier(b.name) - tier(a.name))[0];
      if (tool) await bot.equip(tool, "hand");
      try {
        // GoalLookAtBlock ray-casts to a solid face, which crops and grass do not have.
        const reach = block.boundingBox === "block"
          ? new goals.GoalLookAtBlock(block.position, bot.world)
          : new goals.GoalNear(block.position.x, block.position.y, block.position.z, 2);
        await this.goto(reach, 30_000);
        // bot.dig never settles if the server silently rejects the dig.
        await this.within(bot.dig(block), 20_000, () => bot.stopDigging(), "digging took too long");
        unreachableInARow = 0;
      } catch (err) {
        this.check();
        // A buried or walled-off block: try the next nearest instead of failing.
        log(`Skipping ${pretty(block.name)} at ${block.position}: ${err.message}`);
        unreachable.add(block.position.toString());
        // Last resort when even climbing out did not help (or the blocks are walled off).
        if (++unreachableInARow >= 3) throw new Error(`stuck: can't reach any ${pretty(step.item)} from here`);
        continue;
      }
      await this.pickUp(block.position);
      if (CROPS.has(block.name)) await this.replant(block.position, SEEDS[block.name]);
    }
  }

  async replant(position, seedName) {
    const bot = this.bot;
    const seed = bot.inventory.items().find((i) => i.name === seedName);
    const soil = bot.blockAt(position.offset(0, -1, 0));
    if (!seed || soil?.name !== "farmland" || bot.blockAt(position)?.name !== "air") return;
    await bot.equip(seed, "hand");
    await bot.placeBlock(soil, new Vec3(0, 1, 0)).catch(() => {});
  }

  async craft(step) {
    const bot = this.bot;
    const table = step.table ? await this.station("crafting_table") : null;
    const id = bot.registry.itemsByName[step.item].id;
    const full = bot.recipesFor(id, null, step.count, table)[0];
    const recipe = full || bot.recipesFor(id, null, 1, table)[0];
    if (!recipe) {
      // Something went (eaten, dropped, placed): plan again from what is held now.
      if ((this.lostIngredients = (this.lostIngredients || 0) + 1) <= 3) {
        log(`Missing an ingredient for ${pretty(step.item)}; planning again`);
        return;
      }
      const inv = inventoryCounts(bot);
      const have = Object.keys(inv).map((k) => `${pretty(k)} ${inv[k]}`).join(", ");
      throw new Error(`missing ingredients for ${pretty(step.item)} (holding: ${have})`);
    }
    await bot.craft(recipe, full ? step.crafts : 1, table);
  }

  async smelt(step) {
    const bot = this.bot;
    const furnace = await bot.openFurnace(await this.station("furnace"));
    try {
      await furnace.putFuel(bot.registry.itemsByName[step.fuel].id, null, step.fuelCount);
      await furnace.putInput(bot.registry.itemsByName[step.input].id, null, step.count);
      const deadline = Date.now() + step.count * 12_000 + 10_000; // vanilla: 10 s per item
      for (let got = 0; got < step.count;) {
        this.check();
        if (Date.now() > deadline) throw new Error("the furnace took too long");
        await bot.waitForTicks(20);
        if (furnace.outputItem()) got += (await furnace.takeOutput()).count;
      }
    } finally {
      furnace.close();
    }
  }

  async fish(step) {
    const bot = this.bot;
    const fish = () => [...FISH].reduce((s, f) => s + this.have(f), 0);
    const target = fish() + step.count;
    const waterId = bot.registry.blocksByName.water.id;
    const water = bot.findBlock({ matching: waterId, maxDistance: SEARCH_RANGE,
      useExtraInfo: (b) => bot.blockAt(b.position.offset(0, 1, 0))?.name === "air" });
    if (!water) throw new Error("found no open water to fish in");
    await this.goto(new goals.GoalNear(water.position.x, water.position.y + 1, water.position.z, 3), 60_000);
    for (let casts = 0; fish() < target; casts++) {
      this.check();
      if (casts > step.count * 6 + 6) throw new Error("the fish are not biting");
      // Rods break after 64 uses: with none left, plan again (and make one).
      const rod = bot.inventory.items().find((i) => i.name === "fishing_rod");
      if (!rod) return log("No fishing rod left; planning again");
      if (bot.heldItem?.name !== "fishing_rod") await bot.equip(rod, "hand");
      this.state.message = `Fishing (${fish()} of ${target})`;
      await bot.lookAt(water.position.offset(0.5, 1, 0.5));
      // No bite within a minute: reel in and cast again.
      await this.within(bot.fish(), 60_000, () => bot.activateItem(), "no bite").catch(() => {});
      await bot.waitForTicks(10);
    }
  }

  async hunt(step) {
    const bot = this.bot;
    const target = this.have(step.item) + step.count;
    for (let kills = 0, explores = 0; this.have(step.item) < target;) {
      this.check();
      if (kills > step.count * 4 + 4) throw new Error(`hunted ${kills} but got no ${pretty(step.item)}`);
      const mob = bot.nearestEntity((e) => step.mobs.includes(e.name) && e.position.distanceTo(bot.entity.position) < SEARCH_RANGE);
      if (!mob) {
        if (++explores > MAX_EXPLORES) throw new Error(`found no ${step.mobs.join(" / ")} nearby`);
        await this.explore(step.mobs);
        continue;
      }
      const weapon = bestWeapon(bot);
      if (weapon) await bot.equip(weapon, "hand");
      bot.pathfinder.setGoal(new goals.GoalFollow(mob, 1.5), true);
      const deadline = Date.now() + 30_000;
      while (mob.isValid && Date.now() < deadline) {
        this.check();
        if (bot.entity.position.distanceTo(mob.position) < 3.5) await fightTick(bot, mob);
        else await bot.waitForTicks(4);
      }
      bot.pathfinder.setGoal(null);
      kills++;
      await this.pickUp(mob.position);
    }
  }

  /** Take anything the plan needs out of chests within reach. Returns whether it took something. */
  async fromChests(steps) {
    const bot = this.bot;
    const want = {};
    for (const s of steps) {
      for (const [name, n] of [[s.item, s.count], [s.input, s.count], [s.fuel, s.fuelCount]]) {
        if (name) want[name] = (want[name] || 0) + n;
      }
    }
    const ids = CHESTS.map((n) => bot.registry.blocksByName[n]?.id).filter((id) => id != null);
    let took = 0;
    for (const position of bot.findBlocks({ matching: ids, maxDistance: STATION_RANGE, count: 4 })) {
      this.check();
      const block = bot.blockAt(position);
      try {
        await this.goto(new goals.GoalLookAtBlock(position, bot.world), 30_000);
      } catch {
        continue;
      }
      const chest = await bot.openContainer(block);
      try {
        for (const item of chest.containerItems()) {
          const key = isLog(item.name) && want.log ? "log" : item.name;
          if (!(want[key] > 0)) continue;
          const n = Math.min(want[key], item.count);
          await chest.withdraw(item.type, null, n).then(() => {
            want[key] -= n;
            took += n;
            log(`Took ${n}× ${pretty(item.name)} from a chest`);
          }).catch(() => {});
        }
      } finally {
        chest.close();
      }
    }
    return took > 0;
  }

  /** Pick up the crafting tables and furnaces this mission placed, unless they are at home. */
  async packUp(home) {
    const bot = this.bot;
    for (const { position, name } of this.placed.splice(0)) {
      if (this.cancelled || bot.health < LOW_HEALTH) return;
      if (home && position.distanceTo(new Vec3(home.x, home.y, home.z)) <= HOME_RANGE) continue;
      const block = bot.blockAt(position);
      if (block?.name !== name) continue;
      const tool = bot.pathfinder.bestHarvestTool(block);
      if (!block.canHarvest(tool?.type ?? null)) continue; // a furnace needs a pickaxe or it drops nothing
      try {
        await this.goto(new goals.GoalLookAtBlock(position, bot.world), 20_000);
        if (tool) await bot.equip(tool, "hand");
        await this.within(bot.dig(block), 20_000, () => bot.stopDigging(), "digging took too long");
        await this.pickUp(position);
        log(`Picked the ${pretty(name)} back up`);
      } catch {
        // Left where it is; the next mission nearby still uses it.
      }
    }
  }

  // Find a placed station nearby, or place one from the inventory, and walk to it.
  async station(name) {
    const bot = this.bot;
    const id = bot.registry.blocksByName[name].id;
    let block = bot.findBlock({ matching: id, maxDistance: STATION_RANGE });
    if (!block) {
      const item = bot.inventory.items().find((i) => i.name === name);
      if (!item) throw new Error(`no ${pretty(name)} to place`);
      const feet = bot.entity.position.floored();
      // Two blocks out first (room to stand), then right beside it (inside a small hut).
      const spots = [[2, 0], [-2, 0], [0, 2], [0, -2], [2, 2], [-2, -2], [2, -2], [-2, 2], [1, 0], [-1, 0], [0, 1], [0, -1]]
        .flatMap(([dx, dz]) => [0, -1, 1].map((dy) => feet.offset(dx, dy, dz)));
      for (const spot of spots) {
        const here = bot.blockAt(spot);
        const below = bot.blockAt(spot.offset(0, -1, 0));
        if (here?.boundingBox !== "empty" || /water|lava/.test(here.name) || below?.boundingBox !== "block") continue;
        // Grass and flowers are not solid but still block placement: clear them first.
        if (!here.name.endsWith("air")) await bot.dig(here).catch(() => {});
        await bot.equip(item, "hand");
        // placeBlock can time out waiting for the server echo even when it worked,
        // so check the world; a bed also needs room for its head, so keep trying.
        await bot.placeBlock(below, new Vec3(0, 1, 0)).catch(() => {});
        await bot.waitForTicks(2);
        if (bot.blockAt(spot)?.type === id) break;
      }
      block = bot.findBlock({ matching: id, maxDistance: STATION_RANGE });
      if (!block) throw new Error(`found no spot to place the ${pretty(name)}`);
      log(`Placed a ${pretty(name)}`);
      if (name === "crafting_table" || name === "furnace") this.placed.push({ position: block.position, name });
    }
    await this.goto(new goals.GoalNear(block.position.x, block.position.y, block.position.z, 2));
    return block;
  }

  /**
   * Dig a staircase down to `depth` where `item` is common, the way a player
   * does: one block down and one forward per step. A step next to lava or water
   * turns the staircase instead. (One pathfinder route 100 blocks down never
   * gets computed in time, and short ones stall in deepslate caves.)
   */
  async digDown(depth, item) {
    const bot = this.bot;
    this.surface = bot.entity.position.clone();
    this.stairs = [];
    log(`Digging a staircase down to y=${depth} to look for ${pretty(item)}`);
    const DIRS = [[1, 0], [0, 1], [-1, 0], [0, -1]];
    let dir = 0;
    const wet = (p) => [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
      .some(([x, y, z]) => /lava|water/.test(bot.blockAt(p.offset(x, y, z))?.name || ""));
    while (bot.entity.position.y > depth + 0.5) {
      this.check();
      const feet = bot.entity.position.floored();
      this.state.message = `Digging down (y=${feet.y}, heading for y=${depth})`;
      let next = null;
      for (let turn = 0; turn < 4 && !next; turn++) {
        const [dx, dz] = DIRS[(dir + turn) % 4];
        const step = feet.offset(dx, -1, dz);
        const clear = [step.offset(0, 2, 0), step.offset(0, 1, 0), step];
        const floor = bot.blockAt(step.offset(0, -1, 0));
        if (clear.some(wet) || !floor || floor.boundingBox !== "block" || wet(floor.position)) continue;
        dir = (dir + turn) % 4;
        next = { step, clear };
      }
      if (!next) throw new Error(`lava or water all around at y=${feet.y}, stopped digging down`);
      for (const p of next.clear) await this.clearBlock(p);
      await this.stepTo(next.step);
      this.stairs.push(next.step);
      if (this.stairs.length % 16 === 0) log(`Staircase at y=${next.step.y}`);
    }
  }

  /** Walk into the neighbouring block `target` (one step down or up), like a player on stairs. */
  async stepTo(target) {
    const bot = this.bot;
    const middle = target.offset(0.5, 0, 0.5);
    const up = target.y > Math.floor(bot.entity.position.y);
    for (let t = 0; t < 40; t++) {
      const p = bot.entity.position;
      if (p.floored().equals(target) && Math.hypot(middle.x - p.x, middle.z - p.z) < 0.3) break;
      await bot.lookAt(middle.offset(0, bot.entity.height, 0), true);
      bot.setControlState("forward", true);
      bot.setControlState("jump", up && !p.floored().equals(target));
      await bot.waitForTicks(1);
    }
    releaseAllControls(bot);
    await bot.waitForTicks(2);
    if (!bot.entity.position.floored().equals(target)) {
      throw new Error(`couldn't step to ${target.x} ${target.y} ${target.z}`);
    }
  }

  /** Dig a block out, again if sand or gravel falls into its place. */
  async clearBlock(position) {
    const bot = this.bot;
    for (let i = 0; i < 8; i++) {
      const block = bot.blockAt(position);
      if (!block || block.boundingBox === "empty") return;
      // The cheapest tool that still harvests it: stone pickaxes wear out on
      // staircases so the iron one is left for the ore.
      const best = bot.pathfinder.bestHarvestTool(block);
      const kind = best?.name.slice(best.name.lastIndexOf("_"));
      const cheapest = kind && bot.inventory.items()
        .filter((i) => i.name.endsWith(kind) && block.canHarvest(i.type))
        .sort((a, b) => tier(a.name) - tier(b.name))[0];
      const tool = cheapest || best;
      if (tool) await bot.equip(tool, "hand");
      // A dig the server dropped (say, a reflex swapped the held item) is just tried again.
      await this.within(bot.dig(block), 20_000, () => bot.stopDigging(), "digging took too long").catch(() => {});
      await bot.waitForTicks(4); // let falling blocks land
    }
  }

  /** After digging down for ore, walk back up its own staircase to where it started. */
  async climbBack() {
    const bot = this.bot;
    if (!this.surface || this.cancelled) return;
    const s = this.surface;
    const stairs = this.stairs || [];
    this.surface = null;
    log("Heading back up the staircase");
    this.state.message = "Heading back up";
    try {
      // Back to the bottom step (mining may have led away from it), then walk up step by step.
      const bottom = stairs[stairs.length - 1];
      if (bottom && !bot.entity.position.floored().equals(bottom)) {
        await this.goto(new goals.GoalBlock(bottom.x, bottom.y, bottom.z), 60_000);
      }
      for (const step of [...stairs.slice(0, -1).reverse(), s.floored()]) {
        this.check();
        await this.stepTo(step);
      }
    } catch (err) {
      log(`Couldn't get all the way back up (at y=${Math.floor(bot.entity.position.y)}): ${err.message}`);
    }
  }

  /** Go where it remembers seeing one of `names`, or else walk somewhere random. */
  async explore(names) {
    names = [].concat(names);
    const p = this.bot.entity.position;
    const memory = this.places?.nearest(names, p);
    if (memory) {
      const [x, y, z] = memory.spot;
      log(`Going back to where I saw ${pretty(memory.name)} (${x} ${y} ${z})`);
      // Forget it now; the next look around remembers it again if it is still there.
      this.places.forget(memory.name, memory.spot);
      await this.goto(new goals.GoalNear(x, y, z, 3), 90_000).catch(() => {});
      return;
    }
    log(`Exploring to find ${pretty(names[0])}`);
    const angle = Math.random() * 2 * Math.PI;
    await this.goto(new goals.GoalXZ(p.x + Math.cos(angle) * 40, p.z + Math.sin(angle) * 40), 45_000).catch(() => {});
  }

  async pickUp(position) {
    await this.goto(new goals.GoalNear(position.x, position.y, position.z, 1), 5_000).catch(() => {});
    await this.bot.waitForTicks(10);
  }

  async goto(goal, ms = 60_000) {
    const attempt = () => this.within(this.bot.pathfinder.goto(goal), ms, () => this.bot.pathfinder.stop(), "couldn't find a path in time");
    try {
      return await attempt();
    } catch (err) {
      // The pathfinder can trap itself in a 1x1 shaft it dug: pillar out, then retry once.
      if (this.cancelled || !this.enclosed()) throw err;
      await this.climbOut();
      return attempt();
    }
  }

  enclosed() {
    const feet = this.bot.entity.position.floored();
    const solid = (dx, dy, dz) => this.bot.blockAt(feet.offset(dx, dy, dz))?.boundingBox === "block";
    return [[1, 0], [-1, 0], [0, 1], [0, -1]].every(([dx, dz]) => solid(dx, 0, dz) && solid(dx, 1, dz));
  }

  async climbOut() {
    const bot = this.bot;
    log("Stuck in a hole: climbing out");
    bot.pathfinder.stop();
    for (let i = 0; i < 32 && this.enclosed(); i++) {
      this.check();
      const block = bot.inventory.items().find((it) => SCAFFOLD.has(it.name));
      if (!block) throw new Error("trapped in a hole with no blocks to climb with");
      const feet = bot.entity.position.floored();
      const head = bot.blockAt(feet.offset(0, 2, 0));
      if (head?.boundingBox === "block") await this.within(bot.dig(head), 10_000, () => bot.stopDigging(), "couldn't dig upward");
      await bot.equip(block, "hand");
      await bot.look(bot.entity.yaw, -Math.PI / 2, true);
      bot.setControlState("jump", true);
      for (let t = 0; t < 20 && bot.entity.position.y < feet.y + 1; t++) await bot.waitForTicks(1);
      // Place into the block we just jumped out of, on top of the floor below it.
      await this.within(bot.placeBlock(bot.blockAt(feet.offset(0, -1, 0)), new Vec3(0, 1, 0)), 3_000, () => {}, "place timed out").catch(() => {});
      bot.setControlState("jump", false);
      await bot.waitForTicks(4);
    }
    if (this.enclosed()) throw new Error("couldn't climb out of the hole");
  }

  within(promise, ms, onTimeout, message) {
    let timer;
    const timeout = new Promise((_, reject) => {
      timer = setTimeout(() => {
        onTimeout();
        reject(new Error(message));
      }, ms);
    });
    return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
  }
}

module.exports = { plan, describe, homeObstacle, portalFrame, portalProblem, Mission };
