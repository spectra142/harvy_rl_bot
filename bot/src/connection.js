"use strict";

/**
 * TCP server that talks to the Python RL agent.
 *
 * Protocol: line-delimited JSON.
 * Python -> JS: { seq: int, action: {...} }
 * JS -> Python: { seq: int, obs: {...}, reward_signal: {...}, terminated: bool, overridden: bool }
 */

const { cameraTerrain } = require("./camera");
const net = require("net");
const { applyAction, releaseAllControls } = require("./actions");
const { checkSurvival } = require("./survival");

class BotConnection {
  constructor(port, getObservation, getBot) {
    this.port = port;
    this.getObservation = getObservation;
    this.getBot = getBot;
    this.server = null;
    this.socket = null;
    this.lastSeq = -1;
  }

  start() {
    if (this.server) return;

    this.server = net.createServer((socket) => {
      if (this.socket && !this.socket.destroyed) {
        socket.destroy();
        return;
      }
      console.log(`[conn] python connected from ${socket.remoteAddress}`);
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
    if (!survival.active && msg.action) await applyAction(bot, msg.action);
    if (msg.chat && !/^[\s/]/.test(msg.chat)) bot.chat(msg.chat);
    await bot.waitForTicks(1);
    if (this.socket === socket && !socket.destroyed && this.getBot() === bot) {
      this.sendObservation(seq, survival.active, msg.view === true);
    } else {
      socket.destroy();
    }
  }

  sendObservation(seq, overridden, view = false) {
    const payload = this.getObservation(overridden);
    if (view) payload.terrain = cameraTerrain(this.getBot());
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

module.exports = { BotConnection };
