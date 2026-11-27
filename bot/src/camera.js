"use strict";

// Capture only on dashboard requests. Reading loaded chunk sections leaves the
// PPO observation shape and the training/evaluation connections unchanged.
const Vec3 = require("vec3");
function cameraTerrain(bot) {
  const width = 33, height = 21;
  const origin = bot.entity.position.floored().offset(-(width >> 1), -(height >> 1), -(width >> 1));
  const grid = Buffer.alloc(width * width * height * 2);
  const point = new Vec3(0, 0, 0), names = {};
  let offset = 0;
  for (let x = 0; x < width; x++) {
    point.x = origin.x + x;
    for (let z = 0; z < width; z++) {
      point.z = origin.z + z;
      for (let y = 0; y < height; y++) {
        point.y = origin.y + y;
        const id = bot.world.getBlockStateId(point) ?? 0;
        grid.writeUInt16LE(id, offset);
        offset += 2;
        if (!(id in names)) names[id] = bot.registry.blocksByStateId[id]?.name || "air";
      }
    }
  }
  return { width, height, names, voxels: grid.toString("base64") };
}
module.exports = { cameraTerrain };
