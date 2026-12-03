"use strict";

/**
 * Harvy's memory of places: where it saw ores, trees, chests, stations, beds and
 * animals, kept in the current world's places.json so it survives restarts.
 * Missions walk to the nearest remembered spot before exploring at random.
 *
 * shortcut: one file per world, not per dimension; split it when Harvy plays in
 * the Nether, or Nether spots will mix with Overworld ones.
 */

const fs = require("fs");
const path = require("path");

const PER_NAME = 20;    // spots kept per block or animal name
const SAME_SPOT = 8;    // blocks; sightings closer than this are one place
const SCAN_RANGE = 32;
const ANIMALS = new Set(["cow", "pig", "sheep", "chicken", "rabbit", "mooshroom"]);
const STATIONS = new Set(["chest", "barrel", "crafting_table", "furnace"]);
const isLog = (name) => name.endsWith("_log") && !name.startsWith("stripped_");
const rare = (name) => name.endsWith("_ore") || name === "ancient_debris" || STATIONS.has(name) || name.endsWith("_bed");
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

class Places {
  constructor(file = null) {
    this.file = null;
    this.spots = {};
    this.dirty = false;
    this.ids = null;
    if (file) this.load(file);
  }

  /** Switch to another world's memory, saving the current one first. */
  load(file) {
    this.save();
    this.file = file;
    this.spots = {};
    try {
      this.spots = JSON.parse(fs.readFileSync(file, "utf8")) || {};
    } catch {
      // No memory yet.
    }
  }

  remember(name, position) {
    const list = (this.spots[name] ||= []);
    const spot = [Math.floor(position.x), Math.floor(position.y), Math.floor(position.z)];
    const same = list.findIndex((s) => dist(s, spot) < SAME_SPOT);
    if (same >= 0) list.splice(same, 1);
    list.unshift(spot);
    list.length = Math.min(list.length, PER_NAME);
    this.dirty = true;
  }

  forget(name, spot) {
    const list = this.spots[name];
    if (!list) return;
    this.spots[name] = list.filter((s) => dist(s, spot) >= SAME_SPOT);
    this.dirty = true;
  }

  /** The closest remembered spot for any of `names`, as {name, spot}, or null. */
  nearest(names, from) {
    const here = [from.x, from.y, from.z];
    let best = null;
    for (const name of names) {
      for (const spot of this.spots[name] || []) {
        const d = dist(spot, here);
        if (d > 4 && (!best || d < best.d)) best = { name, spot, d };
      }
    }
    return best && { name: best.name, spot: best.spot };
  }

  /** Note what is around the bot right now. */
  scan(bot) {
    if (!this.ids) {
      this.ids = {
        rare: bot.registry.blocksArray.filter((b) => rare(b.name)).map((b) => b.id),
        logs: bot.registry.blocksArray.filter((b) => isLog(b.name)).map((b) => b.id),
      };
    }
    const me = bot.entity.position;
    // Logs come in forests: few results keep them from crowding out ores.
    for (const [ids, count] of [[this.ids.rare, 64], [this.ids.logs, 8]]) {
      for (const position of bot.findBlocks({ matching: ids, maxDistance: SCAN_RANGE, count })) {
        this.remember(bot.blockAt(position).name, position);
      }
    }
    for (const entity of Object.values(bot.entities)) {
      if (ANIMALS.has(entity.name) && entity.position.distanceTo(me) < SCAN_RANGE) this.remember(entity.name, entity.position);
    }
  }

  save() {
    if (!this.dirty || !this.file) return;
    this.dirty = false;
    fs.mkdirSync(path.dirname(this.file), { recursive: true });
    fs.writeFileSync(this.file, JSON.stringify(this.spots));
  }
}

module.exports = { Places };
