"use strict";

/**
 * The run's journal: milestones of the dragon run (README: "The dragon run"), each
 * recorded once with time and position in the current world's run.json, so a
 * restart or a death never forgets how far the run got on that world.
 */

const fs = require("fs");
const path = require("path");
const { log } = require("./activity");

class RunJournal {
  constructor(file = null) {
    this.file = null;
    this.milestones = {};
    this.next = null; // what the run does next, shown on the dashboard
    if (file) this.load(file);
  }

  /** Switch to another world's run. */
  load(file) {
    this.file = file;
    this.milestones = {};
    this.next = null;
    try {
      this.milestones = JSON.parse(fs.readFileSync(file, "utf8")).milestones || {};
    } catch {
      // A fresh run.
    }
  }

  /** Record a milestone the first time it is reached. Returns whether it is new. */
  record(name, position = null) {
    if (this.milestones[name]) return false;
    const where = position && [Math.floor(position.x), Math.floor(position.y), Math.floor(position.z)];
    this.milestones[name] = { time: new Date().toISOString(), position: where };
    if (this.file) {
      fs.mkdirSync(path.dirname(this.file), { recursive: true });
      fs.writeFileSync(this.file, JSON.stringify({ milestones: this.milestones }, null, 1));
    }
    log(`Run milestone: ${name.replace(/_/g, " ")}`);
    return true;
  }

  snapshot() {
    return { milestones: Object.keys(this.milestones), next: this.next };
  }
}

module.exports = { RunJournal };
