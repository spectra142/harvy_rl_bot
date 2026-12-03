"use strict";

/**
 * Fighting like a player: jump attacks for critical hits, a shield raised
 * between swings, a bow at range, and backing off from creepers.
 */

const TOOL_TIERS = ["wooden", "golden", "stone", "iron", "diamond", "netherite"];
const MELEE_REACH = 3.2;
const BOW_MIN = 6;          // closer than this, melee is better
const BOW_MAX = 24;
const FULL_DRAW_TICKS = 20;
const ARROW_DROP = 0.0028;  // blocks of drop per block of distance squared at full draw
const NEVER_SHOOT = new Set(["enderman", "zombified_piglin", "piglin"]); // shooting makes them angry

const tierOf = (name) => TOOL_TIERS.findIndex((t) => name.startsWith(t + "_"));

function bestWeapon(bot) {
  const score = (i) => (i.name.endsWith("_sword") ? 10 : i.name.endsWith("_axe") ? 5 : -1) + tierOf(i.name);
  return bot.inventory.items().filter((i) => score(i) >= 0).sort((a, b) => score(b) - score(a))[0] || null;
}

function hasBow(bot) {
  const items = bot.inventory.items();
  return items.some((i) => i.name === "bow") && items.some((i) => i.name === "arrow");
}

/** Nothing solid between the bot's eyes and the target. */
function canSee(bot, target) {
  const eye = bot.entity.position.offset(0, bot.entity.height, 0);
  const aim = target.position.offset(0, target.height * 0.6, 0);
  const range = eye.distanceTo(aim);
  const hit = bot.world.raycast(eye, aim.minus(eye).normalize(), range);
  return !hit || hit.position.distanceTo(eye) >= range - 0.5;
}

/** Bow target: a hostile in sight between BOW_MIN and BOW_MAX blocks. */
function bowTarget(bot, hostiles) {
  if (!hasBow(bot)) return null;
  const me = bot.entity.position;
  return bot.nearestEntity((e) => {
    if (!hostiles.has(e.name) || NEVER_SHOOT.has(e.name)) return false;
    const d = e.position.distanceTo(me);
    return d >= BOW_MIN && d <= BOW_MAX && canSee(bot, e);
  });
}

async function shoot(bot, target) {
  await bot.equip(bot.inventory.items().find((i) => i.name === "bow"), "hand");
  bot.activateItem();
  for (let t = 0; t < FULL_DRAW_TICKS + 2; t++) {
    const d = bot.entity.position.distanceTo(target.position);
    await bot.lookAt(target.position.offset(0, target.height * 0.6 + ARROW_DROP * d * d, 0), true);
    await bot.waitForTicks(1);
  }
  bot.deactivateItem();
}

async function melee(bot, target) {
  const weapon = bestWeapon(bot);
  if (weapon && bot.heldItem?.name !== weapon.name) await bot.equip(weapon, "hand");
  const aim = () => bot.lookAt(target.position.offset(0, target.height * 0.8, 0), true);
  await aim();
  // A hit while falling after a jump is a critical hit (1.5x damage).
  if (bot.entity.onGround && !bot.entity.isInWater) {
    bot.setControlState("jump", true);
    await bot.waitForTicks(1);
    bot.setControlState("jump", false);
    for (let t = 0; t < 8 && bot.entity.velocity.y >= 0; t++) await bot.waitForTicks(1);
    await aim();
  }
  if (bot.entity.position.distanceTo(target.position) <= MELEE_REACH + 1) bot.attack(target);
  if (target.name === "creeper") {
    // Knock it back, then step away before it can blow up.
    bot.setControlState("back", true);
    await bot.waitForTicks(10);
    bot.setControlState("back", false);
    return;
  }
  // Swords recharge in about 12 ticks: block with a shield meanwhile.
  const shield = bot.inventory.slots[45]?.name === "shield";
  if (shield) bot.activateItem(true);
  await bot.waitForTicks(10);
  if (shield) bot.deactivateItem();
}

/** One round of fighting `target`: a bow shot from range, otherwise a melee swing. */
async function fightTick(bot, target) {
  const d = bot.entity.position.distanceTo(target.position);
  if (d >= BOW_MIN && hasBow(bot) && !NEVER_SHOOT.has(target.name) && canSee(bot, target)) return shoot(bot, target);
  return melee(bot, target);
}

/** A shield from the inventory to put in the off hand, or null. */
function shieldToEquip(bot) {
  if (bot.inventory.slots[45]) return null;
  return bot.inventory.items().find((i) => i.name === "shield") || null;
}

module.exports = { fightTick, bowTarget, bestWeapon, shieldToEquip, canSee };
