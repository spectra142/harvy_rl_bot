"use strict";

/** "harvy <command>" chat commands, obeyed only from the configured owner. */

const HELP = "harvy get <item> [n] | follow [me|name] | guard [me|name] | come | goto x y z | home | sethome | build | portal | sleep | store | stop | status";
const SIMPLE = new Set(["come", "home", "sethome", "build", "portal", "sleep", "store", "stop", "status", "help"]);

function parseCommand(message) {
  const parts = String(message).trim().split(/\s+/);
  if (parts.length < 2 || parts[0].toLowerCase() !== "harvy") return null;
  const cmd = parts[1].toLowerCase();
  const args = parts.slice(2);
  if (cmd === "get" && args[0]) return { cmd, item: args[0], count: parseInt(args[1], 10) || 1 };
  if (cmd === "follow" || cmd === "guard") return { cmd, player: args[0] && args[0].toLowerCase() !== "me" ? args[0] : null };
  if (cmd === "goto" && args.length === 3 && args.every((a) => Number.isFinite(Number(a)))) return { cmd, target: args.map(Number) };
  return { cmd: SIMPLE.has(cmd) ? cmd : "help" };
}

/** Run a parsed command; returns the chat reply. */
function runCommand(command, { bot, username, mission, getHome, setHome }) {
  const p = bot.entity.position;
  switch (command.cmd) {
    case "get":
      mission.start(bot, command.item, command.count, 0, getHome());
      return `On it: getting ${command.count} ${command.item}`;
    case "follow":
      mission.follow(bot, command.player || username);
      return `Following ${command.player || username}`;
    case "come": {
      const you = bot.players[username]?.entity?.position;
      if (!you) return "I can't see you from here";
      mission.goTo(bot, you.x, you.y, you.z);
      return "Coming";
    }
    case "goto":
      mission.goTo(bot, ...command.target);
      return `Going to ${command.target.join(" ")}`;
    case "home": {
      const home = getHome();
      if (!home) return "No home yet. Say 'harvy sethome' where you want it";
      mission.goTo(bot, home.x, home.y, home.z);
      return "Going home";
    }
    case "sethome": {
      const home = setHome(p);
      return `Home set at ${home.x} ${home.y} ${home.z}`;
    }
    case "sleep":
      mission.sleep(bot);
      return "Going to bed";
    case "store":
      mission.store(bot);
      return "Storing items in a chest";
    case "guard":
      mission.guard(bot, command.player || username);
      return `Guarding ${command.player || username}`;
    case "build": {
      const home = getHome();
      if (!home) return "No home yet. Say 'harvy sethome' where you want it";
      mission.buildHome(bot, home);
      return "Building a home";
    }
    case "portal":
      mission.buildPortal(bot, getHome());
      return "Building a Nether portal";
    case "stop":
      mission.stop("stopped from chat");
      return "Stopped";
    case "status": {
      const doing = mission.running ? `doing: ${mission.state.label}` : "idle";
      return `Health ${Math.round(bot.health)}/20, food ${bot.food}/20, at ${Math.floor(p.x)} ${Math.floor(p.y)} ${Math.floor(p.z)}, ${doing}`;
    }
    default:
      return HELP;
  }
}

module.exports = { parseCommand, runCommand, HELP };
