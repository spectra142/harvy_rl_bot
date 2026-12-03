"use strict";

/**
 * Low-level action execution.
 *
 * The RL agent sends discrete actions that map to control states,
 * camera deltas, hotbar selection, and single-tick interactions.
 */

const Vec3 = require("vec3");
const { HOSTILE_MOBS } = require("./constants");

const DEFAULT_ACTION = {
  forward: 0,
  back: 0,
  left: 0,
  right: 0,
  jump: 0,
  sneak: 0,
  sprint: 0,
  attack: 0,
  mine: 0,
  use: 0,
  place_block: 0,
  eat: 0,
  hotbar: null,
  yaw_delta: 0,
  pitch_delta: 0,
};

function releaseAllControls(bot) {
  if (!bot) return;
  bot.setControlState("forward", false);
  bot.setControlState("back", false);
  bot.setControlState("left", false);
  bot.setControlState("right", false);
  bot.setControlState("jump", false);
  bot.setControlState("sneak", false);
  bot.setControlState("sprint", false);
}

async function applyAction(bot, action) {
  if (!bot || !bot.entity) return;

  const a = { ...DEFAULT_ACTION, ...action };

  // Movement controls.
  bot.setControlState("forward", Boolean(a.forward));
  bot.setControlState("back", Boolean(a.back));
  bot.setControlState("left", Boolean(a.left));
  bot.setControlState("right", Boolean(a.right));
  bot.setControlState("jump", Boolean(a.jump));
  bot.setControlState("sneak", Boolean(a.sneak));
  bot.setControlState("sprint", Boolean(a.sprint));

  // Camera deltas (degrees). Use bot.look() so the server is informed.
  const yawDelta = a.yaw_delta || 0;
  const pitchDelta = a.pitch_delta || 0;
  if (yawDelta !== 0 || pitchDelta !== 0) {
    const newYaw = bot.entity.yaw + (yawDelta * Math.PI) / 180;
    const newPitch = Math.max(
      -Math.PI / 2,
      Math.min(Math.PI / 2, bot.entity.pitch + (pitchDelta * Math.PI) / 180)
    );
    bot.look(newYaw, newPitch, true).catch(() => {});
  }

  // Hotbar selection.
  if (a.hotbar !== null && a.hotbar >= 0 && a.hotbar <= 8) {
    bot.setQuickBarSlot(a.hotbar);
  }

  if (a.center) {
    await centerOnBlock(bot);
    return;
  }

  if (a.targetPos) {
    const position = new Vec3(...a.targetPos);
    const block = bot.blockAt(position);
    if (!block || bot.entity.position.distanceTo(position) > 5) return;
    if (a.mine && bot.canDigBlock(block)) {
      startDig(bot, block);
    } else if (a.place_block && block.boundingBox === "empty") {
      const item = bot.inventory.items().find(item => item.name === a.material);
      if (!item) return;
      try {
        await bot.equip(item, "hand");
      } catch {
        return;
      }
      for (const face of [new Vec3(0,1,0), new Vec3(1,0,0), new Vec3(-1,0,0),
                          new Vec3(0,0,1), new Vec3(0,0,-1), new Vec3(0,-1,0)]) {
        const ref = bot.blockAt(position.minus(face));
        if (ref?.boundingBox === "block") {
          await bot.placeBlock(ref, face).catch(() => {});
          break;
        }
      }
    }
    return;
  }

  // Single-tick interactions.
  if (a.attack) {
    const target = a.targetId == null ? nearestAttackableEntity(bot, 4.5) : bot.entities[a.targetId];
    if (target && bot.entity.position.distanceTo(target.position) <= 4.5) bot.attack(target);
  }

  if (a.mine) {
    const block = bot.blockAtCursor(4);
    if (block && bot.canDigBlock(block)) startDig(bot, block);
  }

  if (a.place_block) {
    placeHeldBlock(bot);
  } else if (a.eat) {
    eatHeldFood(bot);
  } else if (a.use) {
    const block = bot.blockAtCursor(4);
    if (block) {
      bot.activateBlock(block).catch(() => {});
    } else {
      bot.activateItem();
    }
  }
}

// Sneak to the middle of the current block so digging below drops the bot
// straight down (a 0.6-wide player off-centre still stands on the neighbour).
async function centerOnBlock(bot) {
  const middle = bot.entity.position.floored().offset(0.5, 0, 0.5);
  for (let i = 0; i < 30; i++) {
    const offset = middle.minus(bot.entity.position);
    if (Math.hypot(offset.x, offset.z) < 0.15) break;
    await bot.lookAt(middle.offset(0, bot.entity.height, 0), true);
    bot.setControlState("sneak", true);
    bot.setControlState("forward", true);
    await bot.waitForTicks(1);
  }
  releaseAllControls(bot);
}

// Digs run in the background so a slow block never stalls the trainer's tick.
// Mineflayer cancels the current dig when dig() is called again, so a dig in
// progress is left alone; one the server never confirms is dropped after
// DIG_LIMIT_MS (longer than any hand dig of stone or ore) or mining stays blocked.
const DIG_LIMIT_MS = 20000;
function startDig(bot, block) {
  if (bot.targetDigBlock) {
    if (Date.now() - (bot.harvyDigAt || 0) < DIG_LIMIT_MS) return;
    bot.stopDigging();
  }
  bot.harvyDigAt = Date.now();
  bot.dig(block).catch(() => {});
}

function nearestAttackableEntity(bot, maxDistance) {
  if (!bot || !bot.entities) return null;
  let nearest = null;
  let nearestDist = Infinity;
  for (const entity of Object.values(bot.entities)) {
    if (entity === bot.entity) continue;
    if (!entity.position || !HOSTILE_MOBS.has(entity.name)) continue;
    const dist = bot.entity.position.distanceTo(entity.position);
    if (dist < nearestDist && dist <= maxDistance) {
      nearest = entity;
      nearestDist = dist;
    }
  }
  return nearest;
}

function placeHeldBlock(bot) {
  const held = bot.heldItem;
  if (!held) return;
  // Heuristic: items that are not placeable blocks will fail bot.placeBlock
  // quickly, which is fine. We don't maintain a full block list here.
  const ref = bot.blockAtCursor(4);
  if (!ref) return;

  const faces = [
    new Vec3(0, 1, 0),
    new Vec3(0, -1, 0),
    new Vec3(1, 0, 0),
    new Vec3(-1, 0, 0),
    new Vec3(0, 0, 1),
    new Vec3(0, 0, -1),
  ];

  for (const face of faces) {
    const targetPos = ref.position.plus(face);
    const targetBlock = bot.blockAt(targetPos);
    if (targetBlock && targetBlock.name === "air") {
      bot.placeBlock(ref, face).catch(() => {});
      return;
    }
  }
}

function eatHeldFood(bot) {
  const held = bot.heldItem;
  if (!held || !bot.registry.foodsByName[held.name]) return;
  if (bot.harvyConsuming) return;
  bot.harvyConsuming = true;
  bot.consume().then(() => bot.emit("harvyFoodConsumed")).catch(() => {}).finally(() => {
    bot.harvyConsuming = false;
  });
}

module.exports = { applyAction, releaseAllControls, startDig, DEFAULT_ACTION };
