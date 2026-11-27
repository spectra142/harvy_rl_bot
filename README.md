# Harvy RL Bot v2

Harvy is a work-in-progress Minecraft Java bot. The Python side trains a PPO policy through Gymnasium; the Node.js Mineflayer client connects to the Minecraft server. This branch includes an optional local training dashboard.

## Requirements

- Python 3.10+
- Node.js 22+
- Minecraft Java Edition server on a private network that you own or are allowed to use
- Git
- MIT License: [LICENSE](LICENSE)

## Install

```bash
git clone https://github.com/spectra142/harvy_rl_bot.git
cd harvy_rl_bot
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm ci --prefix bot
```

Edit `configs/default.yaml`. Set `environment.mc_host`, `mc_port`, `mc_username`, and `mc_version`, and set `owner.name`. Keep the Minecraft server and bot on your private server or LAN.

## Run Harvy

Start the Mineflayer bridge:

```bash
cd bot
MC_HOST=127.0.0.1 MC_PORT=25565 MC_USERNAME=HarvyBot TCP_PORT=9876 node index.js
```

In a second terminal, from the repository root:

```bash
source .venv/bin/activate
python src/train.py --config configs/default.yaml --output_dir ./checkpoints
```

To evaluate a saved model using the built-in benchmark script, run `src/eval.py` with `--model` pointing to a checkpoint. Full training automatically resumes the latest checkpoint unless `--resume none` is supplied.

## Training dashboard

On Arch Linux, use Python 3.10+ and Node 22+. Complete the Install section above and set the private server address, username and actual Minecraft version in `configs/default.yaml`. From the project root, start each process in a separate terminal:

```bash
# 1. Training bridge (uses your configured private Minecraft server)
TCP_PORT=9876 node bot/index.js
```

```bash
# 2. Evaluation bridge (example: a second, resettable private world on this machine)
MC_HOST=127.0.0.1 MC_PORT=25566 MC_USERNAME=HarvyEval TCP_PORT=9877 node bot/index.js
```

```bash
# 3. Local dashboard and trainer supervisor
.venv/bin/python dashboard/server.py
```

Open **http://127.0.0.1:8765** and click **Start training** once the training bot has spawned. The dashboard owns its trainer. The separate evaluation bridge is needed only for benchmarks. To start a new dashboard run with an existing trusted Harvy model, add `--resume-from /path/to/final_model.zip` on the first launch. Both bridge clients should use compatible Minecraft versions and distinct usernames.

- **Training** shows the latest step, the mean reward and median elapsed survival across the last 20 completed episodes, and the return curve. Squares identify saved checkpoints. The first-person terrain preview reconstructs a 33 × 33 × 21 volume from loaded blocks around the bot about once per second. Colors approximate block materials. Health, food and held item come from the bot.
- **Pause training** stops after a bridge step and saves the policy. Wait for **Paused** before shutting down the bridge. **Resume training** loads the saved parameters, optimizer and step counter. PPO starts a fresh rollout after a restart. Closing the browser tab leaves training running.
- **Benchmarks** compares the starting policy and a snapshot of the selected checkpoint on the evaluation bridge. Each row shows successful episodes / attempts. Reset your evaluation world as needed for comparable starting conditions. The comparison identifies the checkpoint and evaluation world it measured.
- **Checkpoints** lists saved policies, sizes and save times. Download a ZIP or evaluate that specific save. Results and checkpoint downloads remain available after restarting the dashboard.
- **Settings** saves local bridge ports, display names and evaluation episode counts. It applies while jobs are idle. Minecraft server addresses still belong to the bridge configuration.

The dashboard listens only on loopback. Its default data directory is `~/.local/share/harvy/dashboard`; use `--data /path/to/run` to keep another experiment separate. Use the training or evaluation log link to diagnose a stopped job.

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

- `bot/`: Mineflayer client and TCP bridge.
- `configs/`: server and training settings.
- `src/agent/`: PPO policy and feature extractor.
- `src/env/`: Gymnasium environment, observations, rewards, and action space.
- `src/skills/`: combat, build, gather, and flee skills.
- `src/memory/`: persistent knowledge and experience storage.
- `scripts/baseline_runner.py`: isolated baseline and report generator.
- `tests/`: unit and mocked-environment tests.

## Verify

```bash
source .venv/bin/activate
python -m pytest tests/ -q
```

This is experimental software. Use it only on private servers where you have permission to run bots.
