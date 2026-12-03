"use strict";

/**
 * Local web dashboard: live bot state plus human takeover.
 *
 *   GET  /           the page (bot/dashboard.html)
 *   GET  /events     server-sent events, one state snapshot every 200 ms
 *   POST /input      {"keys": [...]}   currently held control keys
 *   POST /look       {"yaw", "pitch"}  mouse look in degrees (left / up positive)
 *   POST /autopilot  {"on": bool}      the autopilot switch
 *   POST /mission    {"item", "count"} | {"goto": [x, y, z]} | {"follow": name} | {"stop": true}
 *                    | {"guard": name} | {"build": true}
 *                    | {"home": true} | {"sethome": true} | {"sleep": true} | {"store": true}
 *
 * Built on Node's http module only. Anyone who can reach this port can drive
 * the bot, so it binds to 127.0.0.1 by default and rejects cross-site and
 * DNS-rebinding requests.
 */

const fs = require("fs");
const http = require("http");
const path = require("path");

const { buildSelfObservation, buildNearbyEntities } = require("./observations");
const { recent } = require("./activity");

const PAGE = path.join(__dirname, "..", "dashboard.html");
const PUSH_INTERVAL_MS = 200;
const MAX_BODY_BYTES = 4096;
const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1"]);

function startDashboard({ host, port, viewerPort, control, connection, mission, getBot, getHome, setHome, run }) {
  const clients = new Set();
  const loopback = LOOPBACK_HOSTS.has(host);
  const loopbackHostHeaders = new Set([`127.0.0.1:${port}`, `localhost:${port}`, `[::1]:${port}`]);

  function allowed(req) {
    const hostHeader = req.headers.host || "";
    // DNS rebinding: a hostile site's domain resolving to 127.0.0.1 still sends its own Host.
    if (loopback && !loopbackHostHeaders.has(hostHeader)) return false;
    if (req.method !== "POST") return true;
    // A JSON content type forces a CORS preflight, which this server never approves.
    const origin = req.headers.origin;
    return req.headers["content-type"] === "application/json" &&
      (!origin || origin === `http://${hostHeader}`);
  }

  const server = http.createServer((req, res) => {
    if (!allowed(req)) {
      res.writeHead(403).end();
      return;
    }
    if (req.method === "GET" && req.url === "/") {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store" });
      fs.createReadStream(PAGE).pipe(res);
    } else if (req.method === "GET" && req.url === "/events") {
      res.writeHead(200, {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-store",
        Connection: "keep-alive",
      });
      clients.add(res);
      req.on("close", () => clients.delete(res));
    } else if (req.method === "POST" && req.url === "/input") {
      readJson(req, res, (body) => {
        control.setKeys(body.keys);
        if (control.mode() !== "bot") mission.stop("you took over");
      });
    } else if (req.method === "POST" && req.url === "/look") {
      readJson(req, res, (body) => {
        control.addLook(body.yaw, body.pitch);
        mission.stop("you took over");
      });
    } else if (req.method === "POST" && req.url === "/autopilot") {
      readJson(req, res, (body) => {
        control.setAutopilot(body.on);
        if (!body.on) mission.stop("autopilot switched off");
      });
    } else if (req.method === "POST" && req.url === "/mission") {
      readJson(req, res, (body) => {
        const home = getHome();
        if (body.stop) mission.stop("stopped from the dashboard");
        else if (body.sethome) setHome(getBot().entity.position);
        else if (body.home && !home) throw new Error("no home set yet");
        else if (body.home) mission.goTo(getBot(), home.x, home.y, home.z);
        else if (body.sleep) mission.sleep(getBot());
        else if (body.store) mission.store(getBot(), home);
        else if (body.build && !home) throw new Error("set a home first");
        else if (body.build) mission.buildHome(getBot(), home);
        else if (body.guard) mission.guard(getBot(), body.guard);
        else if (body.goto) mission.goTo(getBot(), ...[].concat(body.goto));
        else if (body.follow) mission.follow(getBot(), body.follow);
        else mission.start(getBot(), body.item, body.count, 0, home);
      });
    } else {
      res.writeHead(404).end();
    }
  });

  const timer = setInterval(() => {
    if (!clients.size) return;
    const data = `data: ${JSON.stringify({ ...snapshot(getBot(), control, connection, mission, viewerPort), home: getHome(), run: run?.snapshot() })}\n\n`;
    for (const client of clients) client.write(data);
  }, PUSH_INTERVAL_MS);

  server.on("error", (err) => console.error("[dashboard] server error:", err.message));
  server.on("close", () => clearInterval(timer));
  server.listen(port, host, () => {
    console.log(`[dashboard] http://${host.includes(":") ? `[${host}]` : host}:${port}`);
  });
  return server;
}

function readJson(req, res, handle) {
  let body = "";
  req.setEncoding("utf8");
  req.on("data", (chunk) => {
    body += chunk;
    if (body.length > MAX_BODY_BYTES) req.destroy();
  });
  req.on("end", () => {
    try {
      handle(JSON.parse(body) || {});
      res.writeHead(204).end();
    } catch (err) {
      res.writeHead(400, { "Content-Type": "text/plain; charset=utf-8" }).end(err.message);
    }
  });
}

function snapshot(bot, control, connection, mission, viewerPort) {
  const state = {
    control: control.snapshot(),
    trainer: connection.connected() ? connection.trainerStatus || {} : null,
    mission: mission.snapshot(),
    activity: recent(),
    viewer_port: viewerPort || null,
    bot: null,
  };
  if (bot?.harvyReady && bot.entity) {
    const pos = bot.entity.position;
    const self = buildSelfObservation(bot, pos, (bot.entity.yaw * 180) / Math.PI, (bot.entity.pitch * 180) / Math.PI);
    state.bot = {
      ...self,
      username: bot.username,
      selected_slot: bot.quickBarSlot,
      entities: buildNearbyEntities(bot, pos).slice(0, 12),
    };
  }
  return state;
}

module.exports = { startDashboard, snapshot };
