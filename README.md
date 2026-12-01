# Harvy RL Bot · Training dashboard

Harvy is an experimental reinforcement-learning bot for **Minecraft Java Edition**. Give it a private world and it can practice moving, gathering, building, fighting and fleeing. A local dashboard lets you watch training, save the policy and measure whether a later checkpoint performs better than the starting policy.

**First run:** Pick your platform in section 2, install Harvy, configure a private training server, then start the bridge and dashboard. One world is enough to train. Add a second world when you want to measure progress.

## 1. How Harvy works

- **Minecraft server** runs the world. You can host it on the training machine or another machine on your private network.
- **Node.js bridge** joins as a Mineflayer player. It reads the bot’s position, health, inventory, nearby entities and blocks. It sends observations to Python and executes the next action in Minecraft.
- **Python trainer** uses Proximal Policy Optimization (PPO) to update a policy from observations, actions and rewards. The bot has hand-coded skills for combat, building, gathering and fleeing. The policy learns which actions or skills to choose.
- **Dashboard** starts the trainer, shows its measurements and saves checkpoints. Its terrain view reconstructs nearby blocks from the bot’s observations. The browser can be closed while training continues.
- **Private evaluation** runs the starting policy and a saved policy through the same benchmark tasks using a separate bot connection. This lets you check whether higher training rewards translate into better gameplay.

## 2. Choose your system

The instructions use **Python 3.12**, **Node.js 22 or newer with npm**, Git and a desktop browser. CPU training works. The default device selection uses CUDA when PyTorch detects it and otherwise uses CPU. The Minecraft graphical client is optional. Java is needed on the machine hosting the Minecraft server.

| Training machine | Installation route | Verification |
| --- | --- | --- |
| Arch Linux | Native Linux, option A | Linux CPU workflow tested with simulated bridges |
| Ubuntu, Debian or Fedora | Native Linux, option B | Same Linux workflow. Distribution-specific installs have not been individually tested |
| macOS on Apple Silicon | Native macOS, option C | Expected to run on CPU. No macOS end-to-end test |
| Windows 11 or WSL-capable Windows 10 | Ubuntu under WSL 2, option D | Documented Linux route. No Windows end-to-end test |
| Native Windows Python | Use WSL 2 for this dashboard | The supervisor imports Unix-only `fcntl` |
| Intel Mac, ARM Linux, Android/Termux | No verified installation for this release | Python package and PyTorch wheel availability varies by architecture |

**A. Arch Linux** — install the tools in a terminal:

```bash
sudo pacman -Syu --needed git nodejs npm uv
```

**B. Ubuntu, Debian or Fedora** — install Git and curl with your distribution’s package manager:

```bash
# Ubuntu or Debian
sudo apt update && sudo apt install -y git curl ca-certificates
```

```bash
# Fedora
sudo dnf install git curl ca-certificates
```

Then install uv (for Python 3.12) and Node 22 in your user account. If you already have uv, npm and a compatible Node version, skip this block.

```bash
curl -fsSL https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.41.0/install.sh | bash
export NVM_DIR="$HOME/.nvm"
. "$NVM_DIR/nvm.sh"
nvm install 22
nvm alias default 22
```

**C. macOS** — with [Homebrew](https://brew.sh/) installed, open Terminal:

```bash
brew install git node uv
```

**D. Windows** — open **PowerShell as Administrator**:

```powershell
wsl --install -d Ubuntu
```

Restart if prompted. Open **Ubuntu**, create your Linux user, then follow option B’s Ubuntu commands. Run all remaining shell commands in Ubuntu, keeping the checkout under your Linux home directory. Open the dashboard URL in your Windows browser. If the Minecraft server runs on Windows or another PC, use the private address reachable **from Ubuntu** for `mc_host`. Under WSL’s default NAT networking, the Windows host address can usually be found with `ip route show default` (the address after `via`).

Platform references: [WSL installation](https://learn.microsoft.com/en-us/windows/wsl/install) · [WSL networking](https://learn.microsoft.com/en-us/windows/wsl/networking) · [uv](https://docs.astral.sh/uv/getting-started/installation/) · [Node version manager](https://github.com/nvm-sh/nvm) · [Python fcntl](https://docs.python.org/3/library/fcntl.html).

## 3. Install and verify the dashboard branch

For a fresh checkout:

```bash
git clone --branch training-dashboard https://github.com/spectra142/harvy_rl_bot.git
cd harvy_rl_bot
```

Already cloned Harvy? From your existing checkout, run `git fetch origin` and `git switch training-dashboard`. The dashboard lives on this branch.

```bash
node --version
npm --version
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
npm ci --prefix bot
.venv/bin/python -m pytest tests/ -q
```

Check that Node reports **v22 or higher** and the tests pass. The test suite runs without a Minecraft server. Run the rest of the commands from the repository root; each new terminal needs its own `cd` into the checkout.

## 4. Prepare your private Minecraft world

You need a running **Java Edition** server that accepts Harvy’s **offline-auth** Mineflayer client. This release has no Microsoft account login. Use an isolated private test server you control for offline identities. Keep account verification on for any public-facing server. If you need to provision a server, start with the [official Java server download and instructions](https://www.minecraft.net/en-us/download/server), use the Java runtime required by that server version, and review its EULA.

Edit these existing keys in [configs/default.yaml](configs/default.yaml). Keep the remaining YAML settings.

| Key | Example | What it controls |
| --- | --- | --- |
| `environment.mc_host` | `"127.0.0.1"` | Private Minecraft server address reachable from the Node bridge |
| `environment.mc_port` | `25565` | Minecraft server’s listening port |
| `environment.mc_version` | `"1.21.1"` | Exact Java Edition version served by that world |
| `environment.mc_username` | `"HarvyTrain"` | In-game training bot name |
| `environment.port` | `9876` | Local TCP bridge port used by the trainer |
| `owner.name` | `"YourPlayerName"` | Your in-game name for owner commands |

For a small first run, set `training.n_steps: 64`, `training.batch_size: 64` and `training.total_timesteps: 64`. This exercises a full PPO rollout and save. Meaningful skill comparisons take more training. Restore your preferred settings before the longer run; a resumed SB3 model retains saved training hyperparameters. Use a fresh dashboard data directory for a fresh experiment.

<a id="training-dashboard"></a>

## 5. Start training

**Terminal 1 — start the training bridge.**

```bash
node bot/index.js
```

Wait for **`[bot] spawned`**. If it never appears, check the Minecraft server, address, version and login mode before starting the trainer.

**Terminal 2 — launch the dashboard.**

```bash
.venv/bin/python dashboard/server.py
```

Open **http://127.0.0.1:8765** and choose **Start training**. The step counter should advance. Mean return and median survival appear after the first completed episode. A short smoke run may finish before an episode ends. Check **Checkpoints** for its saved model. Keep both terminals open.

| Dashboard page | What you can do |
| --- | --- |
| Training | Watch live step count, return and survival over the last 20 completed episodes, checkpoint markers, terrain, health, food and held item |
| Benchmarks | Compare successful attempts per task between the starting policy and an evaluated checkpoint |
| Checkpoints | See step counts, sizes and save times; download or evaluate a specific policy |
| Settings | While jobs are idle, change local bridge ports, world labels and evaluation episode count. Server addresses are configured on the bridges |

## 6. Save, resume or move to another server

1. Click **Pause training**. Wait for **Paused** or **Completed** and check the saved step count.
2. You can now stop the dashboard and bridge with `Ctrl+C`. To resume later, start both again using the same dashboard data directory and click **Resume training**.
3. To transfer the policy, point the bridge at another compatible private world. Reuse the same run to continue training, or download the checkpoint and start a separate experiment:

```bash
.venv/bin/python dashboard/server.py \
  --data "$HOME/harvy-runs/second-world" \
  --resume-from "/path/to/your/final_model.zip"
```

Use `--resume-from` only on the first launch of an empty run, with a trusted checkpoint. Later launches only need the same `--data`. The saved policy, optimizer and training step count travel with the checkpoint. A restarted trainer begins a fresh rollout. Inventory, terrain and buildings stay with the Minecraft world.

Default dashboard storage is **`~/.local/share/harvy/dashboard/`**. Models are in `run/checkpoints/`. To back up the complete experiment, pause the trainer, let evaluation finish, stop the dashboard and copy the entire data directory, including its SQLite files, reports and settings.

## 7. Measure progress on a separate world

Start a **second private Minecraft server** with a separate world save. For example, the training server can use Minecraft port `25565` and the evaluation server `25566`. Start its bridge in a third terminal:

```bash
MC_HOST=127.0.0.1 MC_PORT=25566 MC_USERNAME=HarvyEval TCP_PORT=9877 node bot/index.js
```

Use your evaluation server’s actual address and version. Wait for its bot to spawn. In **Settings**, confirm training bridge `9876` and evaluation bridge `9877`. Select a saved model under **Checkpoints → Evaluate**. Results appear under **Benchmarks** after both policies finish. The tasks cover five-minute survival, gathering eight logs, mining sixteen stone, killing a hostile and surviving a minute in combat conditions.

The bridge ports isolate the connections. **Separate world saves isolate gameplay.** Harvy resets bot controls between episodes; it does not restore Minecraft terrain or inventory. For controlled comparisons, prepare comparable starting conditions and manage world snapshots on the server.

## 8. Run without the dashboard

With the training bridge running, use the headless trainer in its own terminal:

```bash
.venv/bin/python src/train.py --config configs/default.yaml --output_dir ./checkpoints
```

For a reproducible before-and-after report, start both private bridges and stop any other trainers or evaluators using them. The baseline runner creates and trains its own policy:

```bash
.venv/bin/python scripts/baseline_runner.py \
  --repo "$PWD" --train-host 127.0.0.1 --train-port 9876 \
  --eval-host 127.0.0.1 --eval-port 9877 \
  --timesteps 4096 --episodes 3 --seeds 17,29,41 \
  --out "$HOME/harvy-baselines/run-01"
```

Choose a **new output directory outside the checkout** for each run. Open `baseline_report.md` for the summary or `baseline_report.json` for the PPO/reward traces, resource and survival measures, action overrides, and checkpoint integrity checks.

## 9. Troubleshooting

| Symptom | First check |
| --- | --- |
| Dashboard script missing | Run `git branch --show-current`. The dashboard branch is `training-dashboard`. |
| Import error mentioning `fcntl` | On Windows, run the dashboard inside Ubuntu under WSL 2. |
| No matching Torch wheel | Check `.venv/bin/python --version` and machine architecture. Use the Python 3.12 environment above. For CUDA builds, use the [PyTorch installer selector](https://pytorch.org/get-started/locally/). |
| Bot is kicked or never spawns | Read Terminal 1. Verify the private server address, exact Minecraft version, unique username and offline-client compatibility. |
| Training fails immediately | Open **Training log**. Confirm the bot spawned, the bridge and dashboard agree on the training port, and no other trainer owns that connection. |
| Training works but benchmarks fail | Open **Evaluation log**. Confirm the second bot spawned and its bridge port matches Settings. |
| Port 8765 is occupied | Launch with `--port 8766` and open the printed URL. Only one dashboard may own a given data directory. |
| No metrics or checkpoint from an earlier run | Confirm the same `--data` directory is in use. Episode-based metrics need completed episodes; a downloaded ZIP contains the policy rather than the dashboard’s full run history. |

## Project files and license

[Bridge](bot/) · [Trainer and evaluator](src/) · [Policy network](src/agent/) · [Skills](src/skills/) · [Persistent memory](src/memory/) · [Dashboard](dashboard/) · [Baseline runner](scripts/baseline_runner.py) · [Tests](tests/) · [MIT license](LICENSE)

The dashboard release passed 46 repository tests. Its Linux browser integration exercised training, pause/resume, checkpoint download and all five benchmarks against simulated private bridges. Terrain capture was checked against a local Prismarine world. Live-server behavior and platform-specific installation paths still need independent verification.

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
  --model /path/to/your/final_model.zip --eval-port 9877 \
  --max-steps 128 --output ./collection-probe.json
```

Use a new report path each run. The probe records the policy action, inventory,
reward signals and bridge overrides at each step. It is a diagnostic, not
training, and finding fewer than eight net new logs is a reported result, not
a command failure. For paired transfer tests, restore the Minecraft world and
the bot player's state server-side before every trial. A Python seed resets
neither. Test the old checkpoint against the untrained one on the same
held-out world *before* any training there.
