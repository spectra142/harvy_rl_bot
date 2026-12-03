"use strict";

/**
 * Entry point for the Harvy v2 Mineflayer bot.
 *
 * Configuration is loaded from configs/default.yaml by default.
 * You can override any value with environment variables:
 *   MC_HOST, MC_PORT, MC_USERNAME, MC_VERSION, TCP_PORT, HARVY_CONFIG,
 *   DASHBOARD_HOST, DASHBOARD_PORT, VIEWER_PORT (set a port to 0 to disable it),
 *   HARVY_OWNER (the Minecraft name whose "harvy ..." chat commands are obeyed)
 */

const fs = require("fs");
const http = require("http");
const Module = require("module");
const path = require("path");
const yaml = require("js-yaml");

const { createBot, getBot, shutdown } = require("./src/bot");
const { buildObservation } = require("./src/observations");
const { BotConnection } = require("./src/connection");
const { applyAction, releaseAllControls } = require("./src/actions");
const { HOSTILE_MOBS } = require("./src/constants");
const { Control, keysToAction } = require("./src/control");
const { startDashboard } = require("./src/dashboard");
const { Mission } = require("./src/mission");
const { startReflexes } = require("./src/reflexes");
const { parseCommand, runCommand } = require("./src/chat");
const { getHome, setHome, loadHome } = require("./src/home");
const { log } = require("./src/activity");
const { Places } = require("./src/places");
const { RunJournal } = require("./src/run");

function loadConfig() {
  const configPath =
    process.env.HARVY_CONFIG ||
    path.join(__dirname, "..", "configs", "default.yaml");

  let fileConfig = {};
  if (fs.existsSync(configPath)) {
    try {
      fileConfig = yaml.load(fs.readFileSync(configPath, "utf8")) || {};
    } catch (err) {
      console.warn(`[config] failed to load ${configPath}: ${err.message}`);
    }
  } else {
    console.warn(`[config] file not found: ${configPath}`);
  }

  // The config ships YOUR_..._HERE placeholders; treat them as unset.
  const env = Object.fromEntries(Object.entries(fileConfig.environment || {}).filter(([, v]) => !/^YOUR_/.test(String(v))));
  const dash = fileConfig.dashboard || {};

  return {
    mc_host: process.env.MC_HOST || env.mc_host || "localhost",
    mc_port: parseInt(process.env.MC_PORT || env.mc_port || "25565", 10),
    mc_username: process.env.MC_USERNAME || env.mc_username || "harvy",
    mc_version: process.env.MC_VERSION || env.mc_version || "1.21.1",
    tcp_port: parseInt(process.env.TCP_PORT || env.port || "9876", 10),
    dashboard_host: process.env.DASHBOARD_HOST || dash.host || "127.0.0.1",
    dashboard_port: parseInt(process.env.DASHBOARD_PORT ?? dash.port ?? "8080", 10),
    takeover_seconds: Number(dash.takeover_seconds ?? 5),
    viewer_port: parseInt(process.env.VIEWER_PORT ?? dash.viewer_port ?? "3007", 10),
    // The config ships a placeholder; treat it as "no owner yet".
    // Play on its own when idle; HARVY_AUTOPLAY=0 turns it off.
    autoplay: process.env.HARVY_AUTOPLAY ? process.env.HARVY_AUTOPLAY !== "0" : fileConfig.autoplay !== false,
    owner: process.env.HARVY_OWNER || (/YOUR_/.test(fileConfig.owner?.name || "") ? "" : fileConfig.owner?.name || ""),
  };
}

const CONFIG = loadConfig();
const POLICY_MISSION_MS = 120_000;
const control = new Control(CONFIG.takeover_seconds);
const places = new Places();
const run = new RunJournal();
const mission = new Mission(places);

let connection = null;

// Reward signal state per tick.
const rewardState = {
  lastHealth: 20,
  lastFood: 20,
  cumulativeDamage: 0,
  itemsMined: 0,
  stoneMined: 0,
  foodEaten: 0,
  hostilesKilled: 0,
  died: false,
};

function resetRewardState(bot) {
  rewardState.lastHealth = bot.health || 20;
  rewardState.lastFood = bot.food || 20;
  rewardState.cumulativeDamage = 0;
  rewardState.itemsMined = 0;
  rewardState.stoneMined = 0;
  rewardState.foodEaten = 0;
  rewardState.hostilesKilled = 0;
  rewardState.died = false;
}

function buildRewardSignal(bot) {
  const death = rewardState.died ? 1 : 0;
  const signal = {
    alive_tick: 1,
    damage_taken: round2(rewardState.cumulativeDamage),
    item_mined: rewardState.itemsMined,
    stone_mined: rewardState.stoneMined,
    food_eaten: rewardState.foodEaten,
    hostiles_killed: rewardState.hostilesKilled,
    death: death,
  };

  // Reset per-tick accumulators.
  rewardState.cumulativeDamage = 0;
  rewardState.itemsMined = 0;
  rewardState.stoneMined = 0;
  rewardState.foodEaten = 0;
  rewardState.hostilesKilled = 0;
  if (rewardState.died) rewardState.died = false;

  return signal;
}

function buildExtras() {
  return { control: controlState() };
}

// While a mission runs, Python sees "mission" and pauses the policy like a takeover.
function controlState() {
  const state = control.observe();
  if (mission.running && state.mode === "bot") state.mode = "mission";
  return state;
}

// prismarine-viewer always listens on every interface and has no host option,
// so pin its server to the dashboard host while it starts.
function startViewer(bot) {
  const listen = http.Server.prototype.listen;
  http.Server.prototype.listen = function (port, cb) {
    this.on("error", (err) => console.warn("[viewer]", err.message));
    return listen.call(this, port, CONFIG.dashboard_host, cb);
  };
  // Its "canvas" import is never used server-side; a stub avoids a native build.
  const resolve = Module._resolveFilename;
  Module._resolveFilename = function (request, ...rest) {
    return request === "canvas" ? require.resolve("./src/no-canvas") : resolve.call(this, request, ...rest);
  };
  try {
    require("prismarine-viewer").mineflayer(bot, { port: CONFIG.viewer_port, firstPerson: true });
    bot.once("end", () => bot.viewer?.close());
  } catch (err) {
    console.warn("[viewer] failed to start:", err.message);
  } finally {
    http.Server.prototype.listen = listen;
    Module._resolveFilename = resolve;
  }
}

/** Each server world gets its own memory folder, so a new world starts the run from zero. */
function worldDir(host, port, seed) {
  return path.join(__dirname, "..", "memory", "worlds", `${host}_${port}_${seed}`.replace(/[^\w.-]+/g, "_"));
}

function onSpawn(bot) {
  const dir = worldDir(CONFIG.mc_host, CONFIG.mc_port, bot.harvyWorldSeed);
  places.load(path.join(dir, "places.json"));
  run.load(path.join(dir, "run.json"));
  loadHome(path.join(dir, "home.json"));
  console.log(`[main] memory for this world: ${path.relative(path.join(__dirname, ".."), dir)}`);
  if (/overworld/.test(bot.game?.dimension || "")) run.record("overworld_spawn_received", bot.entity?.position);
  resetRewardState(bot);
  releaseAllControls(bot);
  if (CONFIG.viewer_port) startViewer(bot);

  const totals = new Map();
  let initialized = false;
  bot.harvyHostileTotal = 0;
  bot._client.on("statistics", packet => {
    for (const stat of packet.entries) {
      const entity = bot.registry.entities[stat.statisticId];
      if (stat.categoryId === 6 && HOSTILE_MOBS.has(entity?.name)) {
        totals.set(stat.statisticId, stat.value);
      }
    }
    const count = [...totals.values()].reduce((sum, n) => sum + n, 0);
    if (initialized) rewardState.hostilesKilled += Math.max(0, count - bot.harvyHostileTotal);
    bot.harvyHostileTotal = count;
    initialized = true;
  });
  const requestStats = () => bot._client.write("client_command", {actionId: "request_stats"});
  requestStats();
  bot.on("entityDead", entity => {
    if (HOSTILE_MOBS.has(entity.name)) requestStats();
  });

  bot.on("health", () => {
    if (bot.health < rewardState.lastHealth) {
      rewardState.cumulativeDamage += rewardState.lastHealth - bot.health;
    }
    rewardState.lastHealth = bot.health;
  });

  bot.on("diggingCompleted", block => {
    if (block?.name === "stone") rewardState.stoneMined++;
    rewardState.itemsMined += 1;
  });

  bot.on("harvyFoodConsumed", () => {
    rewardState.foodEaten += 1;
  });

  bot.on("death", () => {
    log("Harvy died");
    mission.stop("Harvy died");
    // Reflexes walk back for the dropped items after respawning.
    if (bot.entity) bot.harvyLastDeath = { position: bot.entity.position.clone(), time: Date.now() };
    rewardState.died = true;
  });

  bot.on("chat", (username, message) => {
    if (CONFIG.owner && username === CONFIG.owner) {
      const command = parseCommand(message);
      if (command) {
        let reply;
        try {
          reply = runCommand(command, { bot, username, mission, getHome, setHome });
          if (mission.running) mission.state.notify = (text) => bot.chat(text);
        } catch (err) {
          reply = `Can't: ${err.message}`;
        }
        bot.chat(reply);
      }
    }
  });

  // Observations are sent only in response to Python actions.
  // Reward events are accumulated here and flushed when the connection
  // builds the next observation.
}

function round2(v) {
  return Math.round(v * 100) / 100;
}

function main() {
  console.log("============================================");
  console.log("  Harvy RL Bot v2");
  console.log(`  MC: ${CONFIG.mc_host}:${CONFIG.mc_port}`);
  console.log(`  TCP: ${CONFIG.tcp_port}`);
  console.log(`  Dashboard: ${CONFIG.dashboard_port ? `http://${CONFIG.dashboard_host}:${CONFIG.dashboard_port}` : "off"}`);
  console.log("============================================");

  connection = new BotConnection(
    CONFIG.tcp_port,
    (overridden) => {
      const bot = getBot();
      if (!bot) return null;
      return buildObservation(
        bot,
        buildRewardSignal(bot),
        overridden,
        buildExtras()
      );
    },
    getBot
  );
  // A mission the policy picks pauses training until it ends, so it gets a time
  // budget; the skill then sees it fail and can learn which jobs pay off in time.
  connection.onMission = (bot, item, more) => {
    if (item === "sleep") mission.rest(bot, getHome());
    else mission.start(bot, item, 1, more, getHome());
    const started = mission.state;
    setTimeout(() => {
      if (mission.state === started && mission.running) mission.stop("the policy's mission ran out of time");
    }, POLICY_MISSION_MS);
  };
  connection.onReset = () => mission.stop("the trainer started a new episode");
  connection.start();
  // Fight, flee and eat on its own unless you or the policy are driving.
  // Remember ores, trees, chests and animals seen nearby (this world's places.json).
  setInterval(() => {
    const bot = getBot();
    if (bot?.harvyReady && bot.entity) places.scan(bot);
  }, 5_000);
  setInterval(() => places.save(), 30_000);
  startReflexes({
    getBot, mission, getHome, autoplay: CONFIG.autoplay, run,
    someoneDriving: () => control.mode() !== "bot" || (connection.connected() && !mission.running),
  });
  // The trainer applies dashboard keys when it runs; without it, nothing else would.
  let humanWasDriving = false;
  setInterval(() => {
    const bot = getBot();
    if (!bot?.harvyReady || !bot.entity || connection.connected()) return;
    const driving = control.mode() !== "bot";
    if (driving) {
      const action = keysToAction(control.heldKeys());
      const look = control.takeLook();
      action.yaw_delta += look.yaw;
      action.pitch_delta += look.pitch;
      applyAction(bot, action).catch(() => {});
    }
    else if (humanWasDriving) releaseAllControls(bot);
    humanWasDriving = driving;
  }, 50);
  const dashboard = CONFIG.dashboard_port
    ? startDashboard({
      host: CONFIG.dashboard_host, port: CONFIG.dashboard_port, viewerPort: CONFIG.viewer_port,
      control, connection, mission, getBot, getHome, setHome, run,
    })
    : null;

  createBot(CONFIG, onSpawn);

  process.on("SIGINT", () => {
    console.log("\n[main] shutting down");
    places.save();
    dashboard?.close();
    connection.close();
    shutdown();
    process.exit(0);
  });

  process.on("SIGTERM", () => {
    dashboard?.close();
    connection.close();
    shutdown();
    process.exit(0);
  });
}

main();
