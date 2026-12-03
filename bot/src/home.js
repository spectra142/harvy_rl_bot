"use strict";

/** Harvy's home point, kept in the current world's home.json so it survives restarts. */

const fs = require("fs");
const path = require("path");

let file = null;
let home = null;

/** Switch to another world's home. */
function loadHome(newFile) {
  file = newFile;
  home = null;
  try {
    home = JSON.parse(fs.readFileSync(file, "utf8"));
  } catch {
    // No home yet.
  }
}

function getHome() {
  return home;
}

function setHome(position) {
  home = { x: Math.floor(position.x), y: Math.floor(position.y), z: Math.floor(position.z) };
  if (file) {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, JSON.stringify(home));
  }
  return home;
}

module.exports = { getHome, setHome, loadHome };
