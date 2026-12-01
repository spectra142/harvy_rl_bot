# Harvy RL Bot v2

Harvy is a work-in-progress Minecraft Java bot. The Python side trains a PPO policy through Gymnasium; the Node.js Mineflayer client connects to the Minecraft server. This version ships without the web control panel or dashboard.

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

### Release checks

From the repository root, after installing the Python dependencies:

```bash
bash test.sh
.venv/bin/python scripts/train_smoke_test.py
```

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
