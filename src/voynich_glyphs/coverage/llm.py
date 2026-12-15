"""Vision-model calls with a disk cache and a spending cap.

Every call is cached under paths.cache as JSON, keyed by the SHA-256 of the request (model, prompt, image
hash, schema, repeat index and parameters). A rebuild with the same inputs reads the cache and makes no call,
so L9 is reproducible from the cache. Spending is estimated from the token counts the API reports and the
prices in the coverage config; a call that could take the total over budget.max_usd is refused.

Backends (model.backend): ``api`` calls the OpenAI Responses API. ``codex_exec`` runs the Codex CLI
non-interactively (``codex exec``, signed in with a ChatGPT plan) with the same model, prompt, image and output
schema, a short judge instruction in place of Codex's own, and its tools, plugins and MCP servers switched off
(model.codex). Codex calls are billed to the plan, not to the API budget (cost 0 here). Their cache keys add
the backend and the Codex settings; with model.codex.reuse_api_cache an answer already cached from the API for
the same request is used first; with model.reuse_codex_cache the API backend likewise uses an answer already
cached from codex_exec (keyed with the current model.codex settings) before calling the API.
"""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


class BudgetExceeded(RuntimeError):
    pass


class PlanLimitReached(RuntimeError):
    """The Codex CLI reports that the ChatGPT plan's usage limit is reached."""


def _record_answer(path: Path) -> None:
    """Execution aid, not a pipeline parameter: with VOYNICH_ANSWER_LOG set, append the path of every cached
    answer read, so the answers a build depends on can be bundled (scripts/answers_bundle.py)."""
    log_path = os.environ.get("VOYNICH_ANSWER_LOG")
    if log_path:
        with open(log_path, "a", encoding="utf-8") as fh:  # one short O_APPEND write per line
            fh.write(f"{path.resolve()}\n")


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class Judge:
    def __init__(self, cc: dict, root: Path, dry_run: bool = False, model: str | None = None,
                 shared: "Judge | None" = None):
        """model: the model this judge calls (default model.name). shared: another judge whose budget
        counters this one uses, so several models draw on one cap."""
        self.m = dict(cc["model"], name=model or cc["model"]["name"])
        self.b = cc["budget"]
        self.cache = root / cc["paths"]["cache"]
        read_cache = cc["paths"].get("read_cache")
        self.read_cache = root / read_cache if read_cache else None
        self.cache.mkdir(parents=True, exist_ok=True)
        self.dry_run = dry_run
        self.acct = shared.acct if shared is not None else self
        if shared is None:
            self.lock = threading.Lock()
            self.spent_before = 0.0
            for p in self.cache.glob("*/*.json"):
                d = json.loads(p.read_text())
                self.spent_before += self._cost(d["usage"], d.get("model"))
            self._spent = 0.0      # this run, all models sharing this account
            self.reserved = 0.0
        self.client = None
        self.backend = self.m.get("backend", "api")
        self.codex = self.m.get("codex") or {}
        if self.backend == "codex_exec":
            self.codex_bin = shutil.which(self.codex["binary"]) if not dry_run else None
            if not dry_run and not self.codex_bin:
                raise RuntimeError(f"codex binary {self.codex['binary']!r} not found")
            return
        if self.backend != "api":
            raise ValueError(f"coverage config: unknown model.backend {self.backend!r}")
        if not dry_run:
            if not self.m["name"]:
                raise ValueError("coverage config: model.name is not set")
            if self.m["name"] not in self.b["prices"]:
                raise ValueError(f"coverage config: no price for {self.m['name']} (budget.prices)")
            if not os.environ.get("OPENAI_API_KEY"):
                raise RuntimeError("OPENAI_API_KEY is not set in the environment")
            from openai import OpenAI

            self.client = OpenAI(max_retries=self.m["max_retries"], timeout=self.m["timeout_s"])

    @property
    def label(self) -> str:
        return self.m["name"] if self.backend == "api" else f'{self.backend}:{self.m["name"]}'

    def _cost(self, usage: dict | None, model: str | None = None) -> float:
        if model is not None and ":" in model:  # a plan-billed backend (codex_exec:<model>)
            return 0.0
        price = self.b["prices"].get(model or self.m["name"])
        if not usage or price is None:
            return 0.0
        return (usage.get("input_tokens", 0) * price[0] + usage.get("output_tokens", 0) * price[1]) / 1e6

    def est_usd(self, est_input_tokens: int) -> float:
        if self.backend != "api":
            return 0.0
        p = self.b["prices"].get(self.m["name"], [0.0, 0.0])
        return (est_input_tokens * p[0] + self.m["max_output_tokens"] * p[1]) / 1e6

    @property
    def spent(self) -> float:
        return self.acct.spent_before + self.acct._spent

    @property
    def spent_run(self) -> float:
        return self.acct._spent

    def key(self, prompt: str, image: bytes, schema: dict, repeat: int, backend: str | None = None) -> str:
        req = {"model": self.m["name"], "prompt": prompt, "image_sha256": hashlib.sha256(image).hexdigest(),
               "schema": schema, "repeat": repeat, "detail": self.m["detail"],
               "max_output_tokens": self.m["max_output_tokens"], "reasoning_effort": self.m["reasoning_effort"]}
        backend = backend or self.backend
        if backend != "api":  # API keys are unchanged from before backends existed
            req["backend"] = backend
            req["codex"] = {k: v for k, v in self.codex.items() if k in ("instructions", "disable", "config")}
        return hashlib.sha256(_canon(req).encode()).hexdigest()

    def _codex_call(self, prompt: str, image: bytes, schema: dict) -> tuple[dict, dict, str]:
        """(parsed, usage, thread id) from one ``codex exec`` run in an empty temporary folder."""
        cx = self.codex
        with tempfile.TemporaryDirectory(prefix="l9codex_") as d:
            dp = Path(d)
            (dp / "image.jpg").write_bytes(image)
            (dp / "schema.json").write_text(json.dumps(schema))
            (dp / "instructions.md").write_text(cx["instructions"])
            cmd = [self.codex_bin, "exec", "-m", self.m["name"], "-s", "read-only", "--skip-git-repo-check",
                   "--ephemeral", "--json", "--output-schema", str(dp / "schema.json"), "-o", str(dp / "out.json"),
                   "-i", str(dp / "image.jpg"),
                   "-c", f'model_instructions_file="{dp / "instructions.md"}"']
            if self.m["reasoning_effort"]:
                cmd += ["-c", f'model_reasoning_effort="{self.m["reasoning_effort"]}"']
            for kv in cx["config"]:
                cmd += ["-c", kv]
            for f in cx["disable"]:
                cmd += ["--disable", f]
            cmd.append("-")
            proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=d,
                                  timeout=self.m["timeout_s"])
            usage, thread, err = {}, "", ""
            for line in proc.stdout.splitlines():
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if ev.get("type") == "thread.started":
                    thread = ev.get("thread_id", "")
                elif ev.get("type") == "turn.completed":
                    u = ev.get("usage") or {}
                    usage = {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0)}
                elif ev.get("type") in ("error", "turn.failed"):
                    err = json.dumps(ev)[:500]
            out = dp / "out.json"
            if proc.returncode != 0 or not out.exists() or not out.read_text().strip():
                msg = err or proc.stderr.strip()[-500:]
                if any(t in msg.lower() for t in cx["limit_markers"]):
                    raise PlanLimitReached(msg)
                raise RuntimeError(f"codex exec exit {proc.returncode}: {msg}")
            return json.loads(out.read_text()), usage, thread

    def _cached(self, path: Path) -> dict | None:
        try:
            data = json.loads(path.read_text())
        except FileNotFoundError:
            return None
        return {"key": path.stem, "parsed": data["parsed"], "usage": data["usage"], "cached": True,
                "error": None, "answered_by": data.get("model", self.m["name"])}

    def _lookup(self, key: str) -> dict | None:
        filename = Path(key[:2]) / f"{key}.json"
        path = self.cache / filename
        hit = self._cached(path)
        if hit is None and self.read_cache is not None:
            path = self.read_cache / filename
            hit = self._cached(path)
        if hit is not None:
            _record_answer(path)
        return hit

    def _ask_codex(self, path: Path, prompt: str, image: bytes, schema: dict) -> dict:
        path.parent.mkdir(parents=True, exist_ok=True)
        # A persistent sidecar keeps all waiters on the same inode when the JSON is atomically published.
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (hit := self._cached(path)) is not None:
                return hit
            try:
                parsed, usage, thread = self._codex_call(prompt, image, schema)
            except PlanLimitReached:
                raise
            except Exception as exc:  # recorded per call; the run goes on
                log.warning("codex call failed: %s", exc)
                return {"key": path.stem, "parsed": None, "usage": None, "cached": False,
                        "error": f"{type(exc).__name__}: {exc}"[:500], "answered_by": self.label}
            tmp = path.with_suffix(".codex.tmp")
            tmp.write_text(_canon({"model": self.label, "response_id": thread, "parsed": parsed, "usage": usage,
                                   "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}))
            tmp.replace(path)
            return {"key": path.stem, "parsed": parsed, "usage": usage, "cached": False, "error": None,
                    "answered_by": self.label}

    def ask(self, prompt: str, image: bytes, schema: dict, repeat: int, est_usd: float) -> dict:
        """{"key", "parsed", "usage", "cached", "error"}. est_usd: reserve held against the budget while the
        call runs (released and replaced by the real cost when it returns)."""
        k = self.key(prompt, image, schema, repeat)
        path = self.cache / k[:2] / f"{k}.json"
        if (hit := self._lookup(k)) is not None:
            return hit
        other = None
        if self.backend != "api" and self.codex.get("reuse_api_cache"):
            other = "api"
        elif self.backend == "api" and self.m.get("reuse_codex_cache"):
            other = "codex_exec"
        if other is not None:
            ko = self.key(prompt, image, schema, repeat, backend=other)
            if (hit := self._lookup(ko)) is not None:
                return hit
        if self.dry_run:
            return {"key": k, "parsed": None, "usage": None, "cached": False, "error": "dry_run"}
        if self.backend == "codex_exec":
            return self._ask_codex(path, prompt, image, schema)
        a = self.acct
        with a.lock:
            if self.spent + a.reserved + est_usd > self.b["max_usd"]:
                raise BudgetExceeded(f"spent {self.spent:.2f} USD; cap {self.b['max_usd']}")
            a.reserved += est_usd
        try:
            params: dict[str, Any] = {
                "model": self.m["name"],
                "input": [{"role": "user", "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "detail": self.m["detail"],
                     "image_url": "data:image/jpeg;base64," + base64.b64encode(image).decode()}]}],
                "text": {"format": {"type": "json_schema", "name": "verdict", "schema": schema, "strict": True}},
                "max_output_tokens": self.m["max_output_tokens"],
            }
            if self.m["reasoning_effort"]:
                params["reasoning"] = {"effort": self.m["reasoning_effort"]}
            resp = self.client.responses.create(**params)
            u = resp.usage
            usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens}
            parsed = json.loads(resp.output_text)
        except BudgetExceeded:
            raise
        except Exception as exc:  # recorded per call; the run goes on
            with a.lock:
                a.reserved -= est_usd
            log.warning("model call failed: %s", exc)
            return {"key": k, "parsed": None, "usage": None, "cached": False, "error": f"{type(exc).__name__}: {exc}"}
        with a.lock:
            a.reserved -= est_usd
            a._spent += self._cost(usage)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(_canon({"model": self.m["name"], "response_id": resp.id, "parsed": parsed, "usage": usage,
                               "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}))
        tmp.replace(path)
        return {"key": k, "parsed": parsed, "usage": usage, "cached": False, "error": None, "answered_by": self.label}
