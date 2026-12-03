"use strict";
const test = require("node:test");
const assert = require("node:assert");
const { startDig } = require("../src/actions");

function fakeBot() {
  const bot = { targetDigBlock: null, digs: 0, stops: 0 };
  bot.dig = (block) => { bot.digs++; bot.targetDigBlock = block; return new Promise(() => {}); };
  bot.stopDigging = () => { bot.stops++; bot.targetDigBlock = null; };
  return bot;
}

test("a dig in progress is not restarted, and returns without waiting", () => {
  const bot = fakeBot();
  startDig(bot, "stone");
  startDig(bot, "stone");
  assert.strictEqual(bot.digs, 1);
  assert.strictEqual(bot.stops, 0);
});

test("a dig the server never finished is dropped after the limit", () => {
  const bot = fakeBot();
  startDig(bot, "stone");
  bot.harvyDigAt -= 21000;
  startDig(bot, "dirt");
  assert.strictEqual(bot.stops, 1);
  assert.strictEqual(bot.digs, 2);
  assert.strictEqual(bot.targetDigBlock, "dirt");
});
