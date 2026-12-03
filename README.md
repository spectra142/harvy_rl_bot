# Harvy RL Bot v2

Harvy is a Minecraft Java bot that plays survival on its own. Its first goal is the whole game: start with nothing, beat the Ender Dragon and bring home the dragon egg. You can watch, take the controls, give it chat commands, or train its AI.

## What Harvy can do

- **Play on its own.** It works through the dragon run step by step: wood and stone tools, food, a bed, iron gear, diamonds, then obsidian and a lit Nether portal. Later phases are listed in [The dragon run](#the-dragon-run).
- **Get anything you ask for.** `harvy get iron_pickaxe` works out the whole recipe tree, then gathers, mines, smelts and crafts it.
- **Stay alive.** It eats, fights or runs from mobs, avoids lava, sleeps at night and goes home.
- **Remember.** It remembers where it saw ores, trees, chests and beds, plus its home and how far the run got. Each server world has its own memory, so a new server starts a new run.
- **Let you drive.** A web dashboard shows a live 3D view, health, inventory and an activity feed. Press a key to take over.
- **Learn.** An optional Python trainer (PPO) learns which skill to use when, from its own play and from your driving. An optional AI coach (Ollama, with Claude as a backup) helps when it gets stuck.

## How it works

```
Minecraft server  <──>  bot/ (Node.js, Mineflayer)  <──TCP 9876──>  src/ (Python, optional)
                         missions, autoplay, reflexes,              PPO trainer, AI coach
                         memory, dashboard :8080
```

- **`bot/` is Harvy's body and brain for playing.** It joins the server as a player through [Mineflayer](https://github.com/PrismarineJS/mineflayer), finds paths, mines, crafts and fights, and runs the dragon run when idle. This is all you need for Harvy to play.
- **`src/` is the learning side.** `src/train.py` connects to the bot over TCP, picks skills with a PPO policy and learns from the rewards. You only need it to train Harvy or to use the AI coach.
- **`memory/`** holds what Harvy learned about each world (see [The dragon run](#the-dragon-run)). It is never committed.

## Setup

You need:

- **A Minecraft Java server you own or may use, on your PC or LAN.** Harvy joins without a Mojang account, so set `online-mode=false` in the server's `server.properties`. Only do this on a private server. The default version is 1.21.1; others work if you set `mc_version`. Running your own 1.21 server needs Java 21.
- **Node.js 22 or newer** and **Git**.
- **Python 3.10 or newer**, only for training and the AI coach. PyTorch is a large download, about 1 to 3 GB.

### Windows

In PowerShell:

```powershell
winget install OpenJS.NodeJS.LTS
winget install Git.Git
winget install Python.Python.3.12
# Close and reopen PowerShell so the new commands are found.
git clone https://github.com/spectra142/harvy_rl_bot.git
cd harvy_rl_bot
npm ci --prefix bot

# Optional, for training and the coach:
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If `Activate.ps1` is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### macOS

With [Homebrew](https://brew.sh):

```bash
brew install node git python
git clone https://github.com/spectra142/harvy_rl_bot.git
cd harvy_rl_bot
npm ci --prefix bot

# Optional, for training and the coach:
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Linux

Install Git and Python with your package manager, for example `sudo apt install git python3 python3-venv` (Debian, Ubuntu) or `sudo pacman -S git python nodejs npm` (Arch). The Node.js in Debian and Ubuntu is often older than 22, so there get it from <https://nodejs.org> or with [nvm](https://github.com/nvm-sh/nvm) (`nvm install 22`). Then:

```bash
git clone https://github.com/spectra142/harvy_rl_bot.git
cd harvy_rl_bot
npm ci --prefix bot

# Optional, for training and the coach:
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Configure

Edit `configs/default.yaml`, or set the same values as environment variables when you start the bot:

| Setting | Variable | Default | What it is |
|---|---|---|---|
| `environment.mc_host` | `MC_HOST` | `localhost` | server address |
| `environment.mc_port` | `MC_PORT` | `25565` | server port |
| `environment.mc_username` | `MC_USERNAME` | `harvy` | Harvy's player name, at most 16 letters, digits or `_` |
| `environment.mc_version` | `MC_VERSION` | `1.21.1` | must match the server |
| `owner.name` | `HARVY_OWNER` | none | your Minecraft name; only you can give chat commands |

Values still set to `YOUR_..._HERE` count as not set, so the defaults apply. Keep the server, the bot and the dashboard on your own PC or LAN.

## Run Harvy

Start the bot. Harvy joins the server and starts playing:

```bash
# macOS / Linux
cd bot
MC_HOST=127.0.0.1 MC_PORT=25565 HARVY_OWNER=YourName node index.js
```

```powershell
# Windows PowerShell
cd bot
$env:MC_HOST="127.0.0.1"; $env:MC_PORT="25565"; $env:HARVY_OWNER="YourName"
node index.js
```

Open the dashboard at <http://127.0.0.1:8080>. In Minecraft chat, type `harvy help` for the commands. Press Ctrl+C to stop: Harvy saves his memory first. `HARVY_AUTOPLAY=0` keeps him idle until you give him something to do.

To train Harvy's AI as well, start the trainer in a second terminal from the repository root, with the virtual environment active (`source .venv/bin/activate`, or `.venv\Scripts\Activate.ps1` on Windows):

```bash
python src/train.py --config configs/default.yaml --output_dir ./checkpoints
```

## Dashboard: take over and teach

The dashboard shows a live first-person 3D view (at `dashboard.viewer_port`, default 3007), Harvy's health, food, hotbar, inventory, a radar of nearby mobs and players, what the policy is doing right now (for example `combat skill · approach`), and the current episode's reward. An **Activity** feed lists what happened: which skill the policy chose and why it ended, takeovers, lessons learned from you, deaths, and mission steps.

- **Quick takeover.** With autopilot on, press any control key (or hold an on-screen button). You drive until you stop pressing keys for `dashboard.takeover_seconds` (default 5), then Harvy carries on.
- **Autopilot switch.** Turn autopilot off to keep control for as long as you like. Turn it back on and Harvy takes over immediately.

| Keys | Action | Keys | Action |
|---|---|---|---|
| W A S D | move | F | attack |
| Space / Shift | jump / sprint | R | mine (hold) |
| ← → | turn | E / Q | use / place block |
| ↑ ↓ | look up / down | C | eat |
| 1–9 | hotbar slot | | |
| Mouse | click the live view, then move to look around; left click mines or attacks, right click places; Esc lets go | | |

**How Harvy learns from you.** While you drive, the policy is paused and earns no reward, and each tick your keys are turned into one of Harvy's own actions. If you hold several keys, they take turns tick by tick, the same way the bot has to. Every non-idle tick is saved as a demonstration. When you hand control back, the trainer runs a short behaviour-cloning update on that session plus a sample of older demonstrations, so the policy leans toward what you did in similar situations. PPO then keeps refining from there. The dashboard shows how many of your actions were recorded and the last lesson's imitation loss. Tune `demo_epochs` and `demo_learning_rate` in `configs/default.yaml` for stronger or gentler imitation.

## The dragon run

Harvy's first mission is to beat Minecraft the way a player does: start with an empty inventory, enter the Nether, collect blaze rods and ender pearls, find the stronghold, kill the Ender Dragon, pick up the dragon egg and leave the End through the exit portal while carrying it. Any mission you start comes first; the run carries on when Harvy is idle again.

It works through one goal at a time, skipping what it already has (counting worn armor, the shield in its off hand and better tiers: an iron pickaxe covers the stone one). A goal that ends, done or not, waits 10 minutes before it is tried again, so Harvy moves on instead of repeating it. Each goal and milestone shows in the Activity feed, and the dashboard shows the milestone count and what comes next. Milestones are kept in `run.json` in the world's memory folder, so a restart or a death never forgets how far the run got.

**A new server is a new run.** Harvy keeps a separate memory folder for each world, `memory/worlds/<host>_<port>_<world seed>/`, holding `run.json`, `places.json` and `home.json`. The seed comes from the server, so two worlds on the same address (say, a fresh world on `localhost:25565`) are told apart. On a world he hasn't seen, Harvy starts from empty: no milestones, no home, no remembered places. He still knows how to play, since every skill and the whole dragon-run plan are in the code. His inventory always comes from the server, so he never thinks he has items he doesn't. `memory/` is never committed, so a fresh clone starts with no memory at all.

| Phase | Status |
|---|---|
| First day: wooden and stone tools, furnace, 8 cooked food, a bed, 32 torches | built |
| Iron kit: shield, iron pickaxe, bucket, iron sword, flint and steel, iron armor, bow and 32 arrows | built |
| Diamond pickaxe (digs down to diamond level), 128 cobblestone, 24 cooked food | built |
| Build and light a Nether portal: obsidian made from lava with a water bucket, a frame on flat open ground near home, lit with flint and steel | built |
| Nether: find a fortress, farm blaze rods | not built yet |
| Ender pearls from Endermen, craft Eyes of Ender | not built yet |
| Find the stronghold by throwing Eyes, fill the End portal | not built yet |
| The End: destroy the crystals, kill the dragon | not built yet |
| Collect the dragon egg, leave through the exit portal, handle the credits | not built yet |

Milestones recorded so far: `overworld_spawn_received`, `wood_collected`, `basic_kit_ready`, `iron_kit_ready`, `diamond_pickaxe_ready`, `overworld_preparation_done`, `nether_portal_lit` (with the portal's position; a lit portal anyone built nearby counts).

**The portal.** Like a player, Harvy pours water over still lava (only lava on solid ground, more than 16 blocks from home) and mines the obsidian that forms, until it has 10. It pours standing right beside the lava, leaves the water in place, and never mines obsidian that touches lava, so it never leaves a pit for lava to flow into. It refills the bucket at water that no lava touches. Then it builds the frame (10 obsidian, 4 cobblestone corners) 5 to 12 blocks from home, only on flat, open, dry ground, so nothing gets dug up, and lights it. Each pour uses up one lava block, so a pool gives about half its size in obsidian. Harvy does not go through yet. `harvy portal` starts it by hand. When the built part is done, the Activity feed says the next step is not built yet instead of pretending. The 3D live view works only up to Minecraft 1.21.4, though Mineflayer itself supports up to 1.21.11 and beyond.

## AI coach: help when Harvy is stuck

While `src/train.py` runs and nobody is driving, an AI model watches for trouble: Harvy has not moved for `coach.stuck_seconds` (default 10), or he lost 6 or more health in that time. It reads his situation in plain words (health, food, time, inventory, nearby mobs and blocks, the skill he is running) and picks the skill he should run next. Every `coach.check_minutes` (default 5) it also checks in when he is not stuck, and switches skill if what he is doing makes no sense. Each pick shows in the Activity feed, for example `Ollama coached flee (stuck: lost 8 health in the last 10 seconds): hostiles too close`.

A pick is a choice the policy could have made itself, so it is saved as a demonstration and learned the same way as your driving. Over time Harvy needs the coach less.

- **Ollama** answers every call. It runs on your PC and is free. Install it from https://ollama.com and pull the model named in `coach.ollama_model` (default `qwen3.5:4b`). Answers take about 5 to 20 seconds, and Harvy keeps playing while the coach thinks.
- **Claude** steps in only when Harvy is stuck again soon after an Ollama rescue, meaning Ollama's pick did not work. It needs `ANTHROPIC_API_KEY` set (or `ant auth login`) and costs about a cent per call. Without credentials, Ollama handles those calls too. Requests use server-side refusal fallbacks (`fallbacks: "default"`), so a declined request is retried on another Claude model.

The coach picks skills, not keys. A model is far too slow for close combat or precise building, so it can't teach PvP moves. Turn it off with `coach.enabled: false`. If Ollama isn't running, the coach logs one warning and sits out.

## Skills and abilities

**AI skills** are what the policy chooses between and learns when to use: `combat`, `build`, `gather`, `flee`, plus:

- `craft`: runs a mission for the next pickaxe it lacks (wooden, then stone, then iron). The policy pauses while the mission runs and gets +1 reward if the tool arrives, so it can learn when upgrading pays off.
- `eat`: switches to food in the hotbar and eats.
- `explore`: runs in a random direction for a few seconds, jumping over obstacles.
- `shelter`: centres on its block, digs three down and seals the hole above its head.
- `hunt`: when hunger is 16 or below, runs a "food" mission: cooks raw meat it already carries, or kills the nearest cow, pig, chicken or sheep and cooks the meat.
- `mine_iron`: runs a mission for 3 more iron ingots (finds and mines iron ore, then smelts it).
- `farm`: runs a mission for one more bread: harvests ripe wheat, replants it and bakes.
- `sleep`: at night, walks home and sleeps in a bed (placing one it carries).
- `mine_diamonds`: with an iron pickaxe or better, digs down to diamond level, mines one and climbs back up.
- `fish`: with water in view, catches 3 fish with a rod (making one from sticks and string if needed).

`craft`, `hunt`, `fish`, `mine_iron`, `mine_diamonds`, `farm` and `sleep` hand the job to a mission (below). The policy pauses while it runs and gets +1 reward if it worked. A mission the policy starts is stopped after 2 minutes, since training waits for it; an untrained policy picks these often, so early training is slow until it learns which jobs pay off.

Adding or removing an AI skill changes the policy's action count, and changing how the network reads observations changes its shape, so checkpoints from before either change cannot be loaded; `train.py` says so and asks for `--resume none` or a new `--output_dir`.

The network scales everything it reads to small numbers: health and food out of 20, inventory counts on a log scale, facing direction and time of day as points on a circle, and height but not world X/Z (a cave means the same thing anywhere). Nearby blocks are treated as labels, each with its own learned vector, not as numbers. The skills still read the raw values.

**Built-in abilities** need no training and run on their own:

- **The dragon run (first mission):** with nothing else to do (no trainer, no mission, nobody driving), it works on the run described below. Housekeeping comes first: with 3 or fewer empty slots it takes its things home to store them, and a pickaxe, axe, sword or shovel under 15% durability with no spare gets a replacement made before it breaks. Once it has a bed and a home is set, it builds a house there (never over anything already built). Turn it off with `autoplay: false` in `configs/default.yaml` or `HARVY_AUTOPLAY=0`.
- **Remembers places:** every 5 seconds it notes the ores, trees, chests, crafting tables, furnaces, beds and farm animals around it, saved in the world's `places.json`. When a mission can't see what it needs, it goes back to the nearest remembered spot before wandering at random.

- **Self-defence:** when the policy is not driving (no trainer, or during a mission), Harvy fights hostile mobs within 4 blocks, and runs away instead below 3 hearts. It fights like a player: best sword or axe, jump attacks for critical hits, a shield raised between swings (any shield it carries goes in the off hand), and against creepers one hit followed by a step back. With a bow and arrows it shoots hostiles 6 to 24 blocks away that it can see, aiming above them for arrow drop. It never shoots endermen or piglins.
- **Eating:** at the same times, it eats its most filling safe food when hunger drops to 14 or below. Raw meat is saved for cooking and only eaten when hunger is 6 or below. When hurt (under 7 hearts) it also eats to keep hunger at 18 or more, the level where health regenerates.
- **Climbing out:** if a mission's path fails while Harvy is boxed into a 1×1 shaft, it pillars up with dirt or stone it carries, then tries again.

More automatic behaviour:

- **Armor:** always wears the best armor it carries.
- **Torches:** places a torch where it is dark enough for monsters to spawn, at most one every 7 blocks.
- **Getting items back:** after dying while idle, it walks back to where it died and picks its items up (before they vanish after 5 minutes). If the items are out of reach, the mission says so.
- **Night routine:** at night while idle, it goes home if a home is set and it is more than 16 blocks away, then sleeps in a nearby bed or places one it carries.
- **Replanting:** after harvesting wheat, carrots, potatoes or beetroots, it plants the seed back.

## Chat commands

Set `owner.name` in `configs/default.yaml` (or `HARVY_OWNER=YourName` when starting the bot), then type in Minecraft chat:

`harvy get <item> [n]` · `harvy follow` (you) or `harvy follow <name>` · `harvy guard` (you) or `harvy guard <name>` · `harvy build` (a home at the home point) · `harvy portal` (a Nether portal near home) · `harvy come` · `harvy goto x y z` · `harvy sethome` (at Harvy's position) · `harvy home` · `harvy sleep` · `harvy store` · `harvy stop` · `harvy status` · `harvy help`

A mission started from chat reports back in chat when it finishes. On an offline-mode server anyone can join under any name, so anyone could pretend to be the owner: use these commands only on servers you trust.

## Missions: get an item, go somewhere, follow someone

Type an item into **Mission** (for example `iron_pickaxe`, `torch`, `bread`, or `food` for cooked meat) and press **Get it**. Harvy checks its inventory and works out the whole chain from the server's own recipes, block drops and mob loot. It mines with the right tool, crafts (placing a crafting table if needed), smelts in a furnace, and hunts animals and monsters for drops. The plan shows as a checklist. Before each step it plans again from its real inventory, so a lucky drop or a different kind of wood just changes the next step.

It works with what it already has, like a player:

- **Inventory first:** anything it carries counts, including a crafting table or furnace, which it places instead of crafting a new one.
- **Chests next:** before gathering, it looks in chests and barrels within 32 blocks (the one it stores things in, for example) and takes only what the plan needs.
- **Stations nearby:** a crafting table or furnace already placed within 32 blocks is used where it stands.
- **Packs up:** a table or furnace it placed away from home (more than 16 blocks out) is picked back up afterwards, so it is carried to the next job. A furnace needs a pickaxe for that, otherwise it stays.
- **Digs down for ore:** with no diamonds, iron, gold, redstone or lapis in sight, it digs a staircase down to where that ore is most common (y=-58 for diamonds), one step down and one forward at a time, turning away from any step next to lava or water. It searches there, then walks back up its own staircase to where it started. Staircases are dug with its cheapest pickaxe that works, so carry a few stone pickaxes and the iron one is still there for the diamonds.
- **Leaves builds alone:** missions never mine within 16 blocks of home (crops excepted), and cobblestone comes from stone, never from cobblestone blocks, which are nearly always someone's walls. Logs are still taken from any log block, so keep log cabins away from where Harvy gathers.
- **Builds with dirt:** when it has to pillar up or bridge, it only uses dirt (or netherrack), so walking never spends cobblestone a recipe needs. If an ingredient still goes missing, it plans again instead of failing.
- **Fishing:** cod and salmon come from fishing, which needs a rod. "food" picks the meat of an animal in sight, then of one it remembers, and fishes when there are no animals but there is open water. A broken rod just means planning again.
- **Animals first:** things farm animals drop (wool, leather, feathers, meat) come from the animals, so a bed means sheep, not spider string.
- **Store keeps them:** "store items" keeps its crafting table, furnace and chest in the inventory along with tools, armor, food and torches.

The quick buttons set a home where Harvy stands (saved in the world's `home.json`), send it home, make it sleep, store items, or build a home:

- **Store items:** walks home (when one is set) and puts everything except tools, armor, food, torches and its stations in a chest there, keeping 32 dirt and 32 cobblestone to build and craft with. If there is no chest, it places one it carries or crafts one.
- **Build home:** builds a 5×5 hut at the home point from the building blocks it carries (cobblestone first; it mines more if short): a stone floor, 3-high walls, a roof and an oak door, with its bed, chest, furnace and crafting table placed inside if it has them. It works from just inside the doorway, so every block is in reach.

The **Go there** row walks to coordinates you type. **Follow** follows a player by name until you stop it, or until that player has been out of sight for 10 seconds. **Guard** does the same, and also fights any hostile mob that comes within 10 blocks of that player.

While a mission runs, the policy is paused, just as during a takeover. Pressing a control key, turning autopilot off, low health (under 3 hearts), dying, or **Stop** ends the mission.

Limits: missions don't travel to the Nether or the End, so items found only there (blaze rods, quartz, netherite) are refused with a reason. Furnace recipes cover common smelts only (`SMELTS` in `bot/src/mission.js`). Pets, villagers and golems are never hunted. If nothing is found nearby after a few random walks, the mission stops rather than wandering forever. If Harvy still cannot reach anything after climbing out (three unreachable blocks in a row), the mission stops with "stuck" instead of retrying for minutes.

The 3D view supports Minecraft up to 1.21.4 (prismarine-viewer's limit); the rest of Harvy works on newer versions without it.

Controls work with or without `src/train.py`. Without it, the bot applies your keys directly (all held keys at once) and Harvy learns nothing from them. With it, your driving becomes demonstrations as described above. Either way his automatic reflexes (eating, fighting, going home at night) pause while you drive. Demonstrations live in memory for the current run; what Harvy learned from them is saved in every checkpoint.

The dashboard and the 3D view bind to `127.0.0.1`, because anyone who can open the dashboard can drive the bot. Set `DASHBOARD_PORT=0` or `VIEWER_PORT=0` to turn them off.

To evaluate a saved model using the built-in benchmark script, run `src/eval.py` with `--model` pointing to a checkpoint. Full training automatically resumes the latest checkpoint unless `--resume none` is supplied.

## Reproducible baseline

The baseline runner records initial and post-training behavior, PPO reward/loss traces, survival, log collection and stone mining, reward signals, action overrides, and checkpoint hashes/reload checks. Training and evaluation use separate private TCP bridge ports. Run two Mineflayer processes with distinct usernames; keep the evaluation bridge on a resettable private test world for repeatable comparisons.

```bash
source .venv/bin/activate
python scripts/baseline_runner.py \
  --repo "$PWD" \
  --train-host 127.0.0.1 --train-port 9876 \
  --eval-host 127.0.0.1 --eval-port 9877 \
  --timesteps 4096 --episodes 3 --seeds 17,29,41 \
  --out ~/harvy-baselines/run-01
```

Start the evaluation bridge in another terminal. If both Minecraft worlds are hosted locally, use the training and evaluation servers' respective Minecraft ports:

```bash
cd bot
MC_HOST=127.0.0.1 MC_PORT=25566 MC_USERNAME=HarvyEval TCP_PORT=9877 node index.js
```

Use `--episodes 1 --seeds 17` for a shorter run. `--tasks` accepts any comma-separated subset of `survive_5min,gather_8_logs,break_16_stone,kill_1_hostile,survive_combat_1min`. The runner rejects public bridge addresses and writes all checkpoints and reports outside the checkout.

## Layout

- `bot/`: Mineflayer client, TCP bridge, and dashboard (`bot/dashboard.html`, `bot/src/dashboard.js`, `bot/src/control.js`, `bot/src/activity.js`); missions in `bot/src/mission.js`; automatic behaviour in `bot/src/reflexes.js`; chat commands in `bot/src/chat.js`; home in `bot/src/home.js`.
- `configs/`: server and training settings.
- `src/agent/`: PPO policy and feature extractor.
- `src/env/`: Gymnasium environment, observations, rewards, and action space.
- `src/skills/`: combat, build, gather, flee, craft, eat, explore, and shelter skills.
- `scripts/baseline_runner.py`: isolated baseline and report generator.
- `tests/`: unit and mocked-environment tests; `bot/test/`: Node tests.

## Verify

### Release checks

From the repository root, after installing the Python dependencies:

```bash
bash test.sh
.venv/bin/python scripts/train_smoke_test.py
```

On Windows, run `bash test.sh` from Git Bash, or run the parts directly: `node --test bot/test/` and `python -m pytest tests -q`.

The smoke test uses a **simulated loopback bridge**, not Minecraft. It runs a
64-step CPU PPO rollout, reloads the checkpoint, and checks that another
64 steps update the policy and preserve optimizer state. The test suite also
checks that corrupt checkpoint archives fall back to eligible intact backups
and that a failed training run leaves the existing final checkpoint untouched.
This does not test world state, game mechanics, or live learning transfer.

For a live collection probe, start a separate Mineflayer bridge on your own
private evaluation world (for example on port 9877). Supply a checkpoint you
created or trust. Run this from the repository root, replacing the model path
if your output directory is different:

```bash
.venv/bin/python scripts/skill_live_test.py \
  --model checkpoints/checkpoints/final_model.zip --eval-port 9877 \
  --max-steps 128 --output ./collection-probe.json
```

Use a new report path each run. The probe records the policy action, inventory,
reward signals and bridge overrides at each step. It is a diagnostic, not
training, and finding fewer than eight net new logs is a reported result, not
a command failure. For paired transfer tests, restore the Minecraft world and
the bot player's state server-side before every trial. A Python seed resets
neither. Test the old checkpoint against the untrained one on the same
held-out world *before* any training there.

This is experimental software. Use it only on private servers where you have permission to run bots.
