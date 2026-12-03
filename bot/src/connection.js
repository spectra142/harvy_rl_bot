"use strict";

/**
 * TCP server that talks to the Python RL agent.
 *
 * Protocol: line-delimited JSON.
 * Python -> JS: { seq: int, action: {...} }
 * JS -> Python: { seq: int, obs: {...}, reward_signal: {...}, terminated: bool, overridden: bool }
 */

const net = require("net");
const { applyAction, releaseAllControls } = require("./actions");
const { checkSurvival } = require("./survival");
const { log } = require("./activity");

class BotConnection {
  constructor(port, getObservation, getBot) {
    this.port = port;
    this.getObservation = getObservation;
    this.getBot = getBot;
    this.server = null;
    this.socket = null;
    this.lastSeq = -1;
    this.trainerStatus = null;
    this.onMission = null; // set by index.js; the policy's mission skills start missions
    this.onReset = null;   // set by index.js; a new episode ends any running mission
  }

  connected() {
    return Boolean(this.socket && !this.socket.destroyed);
  }

  start() {
    if (this.server) return;

    this.server = net.createServer((socket) => {
      if (this.socket && !this.socket.destroyed) {
        socket.destroy();
        return;
      }
      console.log(`[conn] python connected from ${socket.remoteAddress}`);
      log("Trainer connected");
      this.socket = socket;
      socket.setEncoding("utf8");
      let buffer = "";
      let pending = Promise.resolve();

      socket.on("data", (data) => {
        buffer += data;
        const lines = buffer.split("\n");
        buffer = lines.pop();
        for (const line of lines) {
          const trimmed = line.trim();
          if (trimmed) {
            pending = pending.then(() => {
              if (!socket.destroyed && this.socket === socket) return this.handleMessage(trimmed, socket);
            }).catch(() => socket.destroy());
          }
        }
      });

      socket.on("close", () => {
        if (this.socket !== socket) return;
        this.socket = null;
        this.trainerStatus = null;
        log("Trainer disconnected");
        const bot = this.getBot();
        if (bot) { releaseAllControls(bot); bot.pathfinder?.setGoal(null); }
      });
      socket.on("error", () => socket.destroy());
    });

    this.server.listen(this.port, process.env.TCP_HOST || "127.0.0.1", () => {
      console.log(`[conn] tcp server listening on port ${this.port}`);
    });

    this.server.on("error", (err) => {
      console.error("[conn] server error:", err.message);
    });
  }

  async hostileKills(bot) {
    return new Promise((resolve, reject) => {
      const client = bot._client;
      function receive(packet) {
        clearTimeout(timer);
        resolve(bot.harvyHostileTotal);
      }
      const timer = setTimeout(() => {
        client.removeListener("statistics", receive);
        reject(new Error("Minecraft statistics request timed out"));
      }, 10000);
      client.once("statistics", receive);
      client.write("client_command", {actionId: "request_stats"});
    });
  }

  async handleMessage(line, socket) {
    let msg;
    try {
      msg = JSON.parse(line);
    } catch (err) {
      console.warn("[conn] invalid json:", line);
      return;
    }

    // What the trainer is doing, shown on the dashboard.
    if (msg.status && typeof msg.status === "object") {
      logStatusChange(this.trainerStatus, msg.status);
      this.trainerStatus = msg.status;
    }

    const bot = this.getBot();
    if (!bot?.harvyReady || !bot.entity) {
      this.send({ error: "bot_not_ready" });
      return;
    }

    if (msg.query === "hostile_kills") {
      const kills = await this.hostileKills(bot);
      if (this.socket === socket) this.send({kills});
      return;
    }
    // Reset command.
    if (msg.reset) {
      this.onReset?.();
      releaseAllControls(bot);
      bot.pathfinder?.setGoal(null);
      this.lastSeq = -1;
      this.sendObservation(msg.seq || 0, false);
      return;
    }

    const seq = msg.seq ?? this.lastSeq + 1;
    this.lastSeq = seq;

    // Apply survival layer first.
    const survival = checkSurvival(bot);
    if (msg.action?.mission && this.onMission) {
      try {
        this.onMission(bot, msg.action.mission, msg.action.more);
      } catch (err) {
        console.warn("[conn] mission failed to start:", err.message);
      }
    }

    // During a mission the mission drives; the paused policy only sends noops.
    if (!survival.active && msg.action && !bot.harvyMission) {
      // One failed action must not drop the trainer's connection mid-episode.
      try {
        await applyAction(bot, msg.action);
      } catch (err) {
        console.warn("[conn] action failed:", err.message);
      }
    }
    await bot.waitForTicks(1);
    if (this.socket === socket && !socket.destroyed && this.getBot() === bot) {
      this.sendObservation(seq, survival.active);
    } else {
      socket.destroy();
    }
  }

  sendObservation(seq, overridden) {
    const payload = this.getObservation(overridden);
    payload.seq = seq;
    this.send(payload);
  }

  send(payload) {
    if (!this.socket || this.socket.destroyed) return;
    try {
      this.socket.write(JSON.stringify(payload) + "\n");
    } catch (err) {
      console.error("[conn] send failed:", err.message);
    }
  }

  close() {
    if (this.socket) {
      this.socket.destroy();
      this.socket = null;
    }
    if (this.server) {
      this.server.close();
      this.server = null;
    }
  }
}

// Skill starts/ends and lessons go to the activity feed; per-tick actions
// are too frequent and only show live on the dashboard.
function logStatusChange(prev, next) {
  const pretty = (s) => String(s).replace(/_/g, " ");
  if (prev?.skill && next.skill !== prev.skill) {
    // skill_action now belongs to whatever ran this tick, so it is only the
    // finishing reason when no new skill took over.
    log(next.skill ? `${prev.skill} skill interrupted`
      : `${prev.skill} skill ended${next.skill_action ? ` (${pretty(next.skill_action)})` : ""}`);
  }
  if (next.skill && next.skill !== prev?.skill) log(`Policy chose the ${next.skill} skill`);
  if (next.coach && next.coach !== prev?.coach) log(next.coach);
  const lesson = next.learning;
  if (lesson && lesson.demos !== prev?.learning?.demos) {
    log(`Practised ${lesson.session} demonstrated action${lesson.session === 1 ? "" : "s"} (imitation loss ${lesson.loss})`);
  }
}

module.exports = { BotConnection };
