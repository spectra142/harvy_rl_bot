"use strict";

/**
 * Bot lifecycle: create, spawn, death, reconnect, shutdown.
 */

const mineflayer = require("mineflayer");
const pathfinder = require("mineflayer-pathfinder");

let bot = null;
let reconnectTimer = null;
let isShuttingDown = false;

function createBot(config, onSpawn) {
  if (bot) {
    try {
      bot.removeAllListeners();
      bot.quit();
    } catch (e) {
      // ignore
    }
    bot = null;
  }

  bot = mineflayer.createBot({
    host: config.mc_host,
    port: config.mc_port,
    username: config.mc_username,
    version: config.mc_version,
    auth: "offline",
    checkTimeoutInterval: 30000,
  });

  bot.loadPlugin(pathfinder.pathfinder);
  // The server sends a hash of the world seed; it tells two worlds on one address apart.
  bot._client.once("login", (packet) => {
    bot.harvyWorldSeed = String(packet.worldState?.hashedSeed ?? packet.hashedSeed ?? "unknown");
  });

  bot.once("login", () => {
    console.log(`[bot] logged in as ${bot.username} on ${bot.version}`);
    // minecraft-data 3.119 files ores, metal blocks and obsidian under a tag with no
    // pickaxe speeds, so mineflayer digs them at hand speed (75 s for obsidian with a
    // diamond pickaxe) and missions time out. They are all pickaxe blocks.
    for (const block of bot.registry.blocksArray) {
      if (block.material === "incorrect_for_wooden_tool") block.material = "mineable/pickaxe";
    }
  });

  bot.once("spawn", () => {
    console.log("[bot] spawned");
    bot.harvyReady = true;
    if (onSpawn) onSpawn(bot);
  });

  bot.on("death", () => console.log("[bot] died"));

  bot.on("kicked", (reason) => {
    console.log("[bot] kicked:", reason);
    scheduleReconnect(config, onSpawn);
  });

  bot.on("end", () => {
    bot.harvyReady = false;
    console.log("[bot] disconnected");
    if (!isShuttingDown) {
      scheduleReconnect(config, onSpawn);
    }
  });

  bot.on("error", (err) => {
    console.error("[bot] error:", err.message);
  });

  return bot;
}

function getBot() {
  return bot;
}

function scheduleReconnect(config, onSpawn) {
  if (isShuttingDown || reconnectTimer) return;
  console.log("[bot] reconnecting in 5s...");
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    if (!isShuttingDown) {
      createBot(config, onSpawn);
    }
  }, 5000);
}

function shutdown() {
  isShuttingDown = true;
  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
  if (bot) {
    try {
      bot.quit();
    } catch (e) {
      // ignore
    }
    bot = null;
  }
}

module.exports = { createBot, getBot, shutdown };
