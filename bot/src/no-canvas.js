"use strict";

// prismarine-viewer requires the native "canvas" package when it loads, but only
// draws with it in the browser bundle. This stands in for it on the server.
module.exports = {
  createCanvas() {
    throw new Error("canvas is not available on the server");
  },
};
