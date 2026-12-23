"""Per-run logs and the OpenAI-compatible model transport."""

import json
import os
import re
import sys
import time
import traceback
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from functools import wraps
from pathlib import Path
from uuid import uuid4

import httpx

ROOT = Path(__file__).resolve().parent
_active = ContextVar("active_run", default=None)


def settings():
    path = ROOT / "config.local.json"
    config = json.loads((ROOT / "config.example.json").read_bytes())
    if path.exists():
        for group, values in json.loads(path.read_bytes()).items():
            config[group].update(values)
    for group, env, key in (
        ("chat", "MAINTENANCE_API_KEY", "api_key"),
        ("chat", "MAINTENANCE_BASE_URL", "base_url"),
        ("chat", "MAINTENANCE_MODEL", "model"),
        ("embedding", "MAINTENANCE_EMBEDDING_API_KEY", "api_key"),
        ("embedding", "MAINTENANCE_EMBEDDING_BASE_URL", "base_url"),
        ("embedding", "MAINTENANCE_EMBEDDING_MODEL", "model"),
        ("neo4j", "NEO4J_URI", "uri"),
        ("neo4j", "NEO4J_USERNAME", "username"),
        ("neo4j", "NEO4J_PASSWORD", "password"),
        ("neo4j", "NEO4J_DATABASE", "database"),
    ):
        if os.environ.get(env):
            config[group][key] = os.environ[env]
    return config


def event(action, **details):
    active = _active.get()
    if active is not None:
        active(action, details)


@contextmanager
def log_run(agent, config, directory=ROOT / "logs"):
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:12]
    folder = directory / agent / run_id
    folder.mkdir(parents=True)
    secrets = {value for section in config.values() for key, value in section.items()
               if key in ("api_key", "password") and value}

    def redact(text):
        for secret in secrets:
            text = text.replace(json.dumps(secret, ensure_ascii=False)[1:-1], "[REDACTED]")
        text = re.sub(r"\bsk-[A-Za-z0-9_-]{16,}", "[REDACTED]", text)
        return re.sub(r"(?i)Bearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [REDACTED]", text)

    with (folder / "workflow.log").open("w", encoding="utf-8") as log, \
            (folder / "events.jsonl").open("w", encoding="utf-8") as audit:
        def write(action, details):
            now = datetime.now().astimezone().isoformat(timespec="milliseconds")
            row = {"time": now, "agent": agent, "run_id": run_id, "event": action, **details}
            print(redact(json.dumps(row, ensure_ascii=False, default=str)), file=audit, flush=True)
            stage = details.get("stage", "")
            elapsed = f" {details['seconds']:.3f}s" if "seconds" in details else ""
            line = redact(f"{now} | {run_id} | {action} {stage}{elapsed} {details.get('error', '')}".rstrip())
            print(line, file=log, flush=True)
            print(line, file=sys.stderr, flush=True)

        token = _active.set(write)
        start = time.monotonic()
        try:
            yield folder
        except BaseException as exc:
            event("run_error", error=str(exc), traceback=traceback.format_exc(), seconds=time.monotonic() - start)
            raise
        finally:
            _active.reset(token)


def traced(name):
    def decorate(fn):
        @wraps(fn)
        def run(state):
            start = time.monotonic()
            event("node_start", stage=name, input=state)
            try:
                result = fn(state)
            except BaseException as exc:
                event("node_error", stage=name, error=str(exc), seconds=time.monotonic() - start)
                raise
            event("node_end", stage=name, output=result, seconds=time.monotonic() - start)
            return result
        return run
    return decorate


class Model:
    def __init__(self, config):
        self.config = config

    def _post(self, group, role, path, body):
        cfg = self.config[group]
        if not cfg.get("api_key") or not cfg.get("base_url"):
            raise ValueError(f"Configure {group} in core/config.local.json")
        url = cfg["base_url"].rstrip("/") + path
        headers = {"Authorization": "Bearer " + cfg["api_key"]}
        call_id = uuid4().hex
        for attempt in range(1, 4):
            meta = dict(stage=role, call_id=call_id, attempt=attempt)
            start = time.monotonic()
            event("model_request", **meta, endpoint=path, body=body, timeout=cfg.get("timeout", 180))
            try:
                response = httpx.post(url, headers=headers, json=body, timeout=cfg.get("timeout", 180),
                                      trust_env=False)
                try:
                    data = response.json()
                except ValueError:
                    data = None
                event("model_response", **meta, status=response.status_code, body=response.text,
                      usage=data.get("usage") if isinstance(data, dict) else None,
                      seconds=time.monotonic() - start)
                response.raise_for_status()
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON response from the model service")
                return data
            except (httpx.HTTPError, ValueError) as exc:
                retry = isinstance(exc, httpx.TransportError) or (
                    isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in {429, 500, 502, 503, 504})
                event("model_error", **meta, error=str(exc), retry=retry and attempt < 3,
                      seconds=time.monotonic() - start)
                if not retry or attempt == 3:
                    raise
                time.sleep(attempt * 2)

    def chat(self, role, prompt, payload):
        cfg = self.config["chat"]
        body = {"model": cfg["model"], "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ], "response_format": {"type": "json_object"}}
        if cfg.get("max_output_tokens"):
            body["max_tokens"] = cfg["max_output_tokens"]
        data = self._post("chat", role, "/chat/completions", body)
        text = data["choices"][0]["message"]["content"]
        if not isinstance(text, str):
            raise ValueError(f"Missing model output for {role}")
        return text

    def embed(self, text):
        body = {"model": self.config["embedding"]["model"], "input": [text], "encoding_format": "float"}
        data = self._post("embedding", "embedding", "/embeddings", body)["data"]
        if len(data) != 1 or data[0]["index"] != 0:
            raise ValueError("Invalid embedding response")
        return data[0]["embedding"]
