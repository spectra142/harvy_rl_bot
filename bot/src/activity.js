"use strict";

/** Short human-readable feed of what Harvy is doing, shown on the dashboard. */

const MAX_ENTRIES = 100;
const entries = [];

function log(text) {
  entries.push({ t: Date.now(), text });
  if (entries.length > MAX_ENTRIES) entries.shift();
  console.log(`[activity] ${text}`);
}

function recent(n = 40) {
  return entries.slice(-n).reverse();
}

module.exports = { log, recent };
