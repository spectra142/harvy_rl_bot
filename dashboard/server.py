#!/usr/bin/env python3
"""Local dashboard and process supervisor for a single Harvy training bridge."""
import argparse
import contextlib
import fcntl
import json
import os
import shutil
import signal
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

import yaml

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from common.dashboard_state import write_json


def read(path, default):
    return json.loads(path.read_text()) if path.is_file() else default


class Console:
    def __init__(self, data, config):
        self.data = data.resolve()
        self.data.mkdir(parents=True, exist_ok=True)
        self.lockfile = (self.data / "dashboard.lock").open("a")
        fcntl.flock(self.lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.config = yaml.safe_load(config.read_text())
        port = int(self.config["environment"].get("port", 9876))
        self.settings = read(self.data / "settings.json", dict(trainPort=port, evalPort=port+1,
            trainingWorld="Training world", evaluationWorld="Evaluation world", episodes=5))
        self.lock = threading.RLock()
        self.trainer = self.evaluator = None
        self.closing = False
        self.phase = "Ready"
        self.evaluation = "Ready"
        self.results = read(self.data / "evaluation.json", {})
        self.ckpts = self.data / "run" / "checkpoints"
        self.ckpts.mkdir(parents=True, exist_ok=True)
        self.run_id = read(self.data / "run.json", uuid.uuid4().hex[:6])
        write_json(self.data / "run.json", self.run_id)

    def save_settings(self, cfg):
        if self.trainer or self.evaluator:
            raise ValueError("Stop active jobs before changing settings.")
        for k in ("trainPort", "evalPort", "episodes"):
            maximum = 100 if k == "episodes" else 65535
            if type(cfg.get(k)) is not int or not 1 <= cfg[k] <= maximum:
                raise ValueError(f"Invalid {k}.")
        if cfg["trainPort"] == cfg["evalPort"]:
            raise ValueError("Training and evaluation need different bridge ports.")
        for k in ("trainingWorld", "evaluationWorld"):
            if not isinstance(cfg.get(k), str) or not 1 <= len(cfg[k].strip()) <= 64:
                raise ValueError("Enter a world label of 1–64 characters.")
        self.settings = {k: cfg[k] for k in self.settings}
        write_json(self.data / "settings.json", self.settings)

    def checkpoints(self):
        numbered = [p for p in self.ckpts.glob("harvy_*_steps.zip")
                    if p.name.removeprefix("harvy_").removesuffix("_steps.zip").isdecimal()]
        saved = []
        for path in [*numbered, self.ckpts / "final_model.zip"]:
            try:
                if zipfile.is_zipfile(path):
                    saved.append((path.stat().st_mtime_ns, path))
            except OSError:
                continue
        return [path for _, path in sorted(saved, reverse=True)]

    def launch(self, script, args, logfile):
        cfg = dict(self.config)
        cfg["environment"] = dict(cfg["environment"], host="127.0.0.1", port=self.settings["trainPort"])
        path = self.data / "active-config.json"
        write_json(path, cfg)
        with (self.data / logfile).open("ab") as log:
            return subprocess.Popen([sys.executable, "-u", str(ROOT / "src" / script),
                "--config", str(path), *map(str, args)], cwd=ROOT, stdout=log, stderr=log, start_new_session=True)

    def train(self):
        if self.trainer:
            raise ValueError("Training is already active.")
        (self.data / "pause").unlink(missing_ok=True)
        self.trainer = self.launch("train.py", ["--dashboard-dir", self.data, "--output_dir",
            self.data / "run", "--memory_dir", self.data / "memory"], "training.log")
        self.phase = "Training"
        threading.Thread(target=self.watch_training, args=(self.trainer,), daemon=True).start()

    def watch_training(self, proc):
        code = proc.wait()
        with self.lock:
            paused = (self.data / "pause").exists()
            self.phase = ("Paused" if paused else "Completed") if code == 0 else "Training failed"
            self.trainer = None

    def pause(self):
        if not self.trainer:
            raise ValueError("Training is idle.")
        (self.data / "pause").touch()
        self.phase = "Saving"

    def evaluate(self, name):
        if self.evaluator:
            raise ValueError("Evaluation is already active.")
        chosen = next((p for p in self.checkpoints() if p.name == name), None)
        initial = self.data / "initial_policy.zip"
        if not chosen or not initial.is_file():
            raise ValueError("A saved dashboard checkpoint and initial policy are required.")
        snapshot = self.data / "evaluation-policy.zip"
        snapshot.unlink(missing_ok=True)
        os.link(chosen, snapshot)  # Trainer replaces files atomically.
        self.evaluation = "Evaluating initial policy"
        self.results_pending = {"name": chosen.name, "saved": snapshot.stat().st_mtime,
                                "world": self.settings["evaluationWorld"], "port": self.settings["evalPort"]}
        self.evaluator = self.eval_process(initial)
        threading.Thread(target=self.watch_eval, daemon=True).start()

    def eval_process(self, path):
        return self.launch("eval.py", ["--model", path, "--eval-port", self.settings["evalPort"],
            "--n_episodes", self.settings["episodes"], "--output", self.data / "eval-part.json"], "evaluation.log")

    def watch_eval(self):
        try:
            for key in ("initial", "latest"):
                if self.evaluator.wait() != 0:
                    raise ValueError("Evaluation failed")
                with self.lock:
                    self.results_pending[key] = read(self.data / "eval-part.json", {})
                    if key == "initial":
                        if self.closing:
                            raise ValueError("Evaluation stopped")
                        self.evaluation = "Evaluating checkpoint"
                        self.evaluator = self.eval_process(self.data / "evaluation-policy.zip")
            with self.lock:
                write_json(self.data / "evaluation.json", self.results_pending)
                self.results = self.results_pending
                self.evaluation = "Completed"
        except (OSError, ValueError) as exc:
            with self.lock:
                self.evaluation = str(exc)
        finally:
            with self.lock:
                self.evaluator = None

    def state(self):
        live = read(self.data / "live.json", {})
        rows = []
        db = self.data / "episodes.sqlite"
        if db.exists():
            with contextlib.closing(sqlite3.connect(db)) as conn:
                if conn.execute("SELECT 1 FROM sqlite_master WHERE name='episodes'").fetchone():
                    rows = conn.execute("SELECT step,reward,seconds FROM episodes ORDER BY rowid DESC LIMIT 1020").fetchall()[::-1]
        trend = [[r[0], round(statistics.mean(x[1] for x in rows[max(0,i-19):i+1]), 3)] for i,r in enumerate(rows)]
        files = []
        for p in self.checkpoints():
            try:
                stat = p.stat()
                if p.name.startswith("harvy_"):
                    step = int(p.name.removeprefix("harvy_").removesuffix("_steps.zip"))
                else:
                    with zipfile.ZipFile(p) as archive:
                        step = int(json.loads(archive.read("data"))["num_timesteps"])
            except (OSError, zipfile.BadZipFile, ValueError, KeyError, TypeError):
                continue
            files.append(dict(name=p.name, step=step, size=stat.st_size, saved=stat.st_mtime))
        return dict(run=self.run_id, phase=self.phase, training=bool(self.trainer), evaluating=bool(self.evaluator),
            evaluation=self.evaluation, settings=self.settings, results=self.results, checkpoints=files,
            terrain=read(self.data / "terrain.json", None), live=live, trend=trend[-1000:], mean=trend[-1][1] if trend else None,
            survival=statistics.median(x[2] for x in rows[-20:]) if rows else None)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_bytes(self, data, mime, code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; object-src 'none'")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def local_request(self, write=False):
        hosts = {f"{host}:{self.server.server_port}" for host in ("localhost", "127.0.0.1")}
        host = self.headers.get("Host")
        return host in hosts and (not write or self.headers.get("Origin") == f"http://{host}")

    def do_GET(self):
        if not self.local_request():
            return self.send_error(403)
        url = urlsplit(self.path)
        app = self.server.console
        if url.path == "/api/state":
            with app.lock:
                data = app.state()
            return self.send_bytes(json.dumps(data).encode(), "application/json")
        if url.path == "/download":
            name = parse_qs(url.query).get("name", [""])[0]
            path = next((p for p in app.checkpoints() if p.name == name), None)
            if not path:
                return self.send_error(404)
            with path.open("rb") as file:
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
                self.send_header("Content-Length", str(os.fstat(file.fileno()).st_size))
                self.end_headers()
                shutil.copyfileobj(file, self.wfile)
            return
        if url.path in ("/training.log", "/evaluation.log"):
            path = app.data / url.path[1:]
            content = b"No activity yet."
            if path.exists():
                with path.open("rb") as f:
                    f.seek(max(0, path.stat().st_size-64000))
                    content = f.read()
            return self.send_bytes(content, "text/plain; charset=utf-8")
        assets = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
                  "/app.js": ("app.js", "text/javascript"), "/world.js": ("world.js", "text/javascript")}
        if url.path not in assets:
            return self.send_error(404)
        name, mime = assets[url.path]
        self.send_bytes((WEB / name).read_bytes(), mime + "; charset=utf-8")

    def do_POST(self):
        if not self.local_request(True) or self.headers.get_content_type() != "application/json":
            return self.send_error(403)
        app = self.server.console
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size < 4096:
                raise ValueError("Invalid request length.")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("Expected an object.")
            with app.lock:
                if app.closing:
                    raise ValueError("Dashboard is shutting down.")
                if self.path == "/api/train":
                    app.train()
                elif self.path == "/api/pause":
                    app.pause()
                elif self.path == "/api/evaluate":
                    app.evaluate(body.get("name"))
                elif self.path == "/api/settings":
                    app.save_settings(body)
                else:
                    return self.send_error(404)
            self.send_bytes(b"{}", "application/json")
        except (ValueError, OSError) as exc:
            self.send_bytes(json.dumps({"error":str(exc)}).encode(), "application/json", 400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/default.yaml")
    parser.add_argument("--data", type=Path, default=Path.home()/".local/share/harvy/dashboard")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--resume-from", type=Path, help="Bootstrap an empty dashboard run from your own PPO checkpoint")
    args = parser.parse_args()
    app = Console(args.data, args.config)
    if args.resume_from:
        if app.checkpoints() or (app.data / "initial_policy.zip").exists():
            parser.error("--resume-from needs an empty dashboard run. Choose a new --data directory.")
        if not zipfile.is_zipfile(args.resume_from):
            parser.error("Choose a valid Harvy PPO ZIP checkpoint.")
        dest = app.ckpts / "final_model.zip"
        temp = dest.with_suffix(".tmp")
        shutil.copyfile(args.resume_from, temp)
        os.replace(temp, dest)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.console = app
        print(f"Harvy dashboard: http://127.0.0.1:{server.server_port}", flush=True)
        def stop(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            with app.lock:
                app.closing = True
                proc = app.trainer
                if proc:
                    app.pause()
                if app.evaluator:
                    app.evaluator.terminate()
            if proc:
                proc.wait()


if __name__ == "__main__":
    main()
