"""PhononBench v1 Daytona v2 session-environment generator.

Spins up ONE lightweight Daytona v2 sandbox, builds every scenario workspace inside it
with real git/python/node/rustc commands (real `git status`/`git diff`, real failing
pytest and rustc errors, rendered chat exports and mbox email threads), reads the
artifacts back, and extracts structured `SessionTemplate`s. The sandbox is always
deleted in `finally`, then `d.v2.list()` is polled until none of ours remain.

All content is clean-room synthetic (fictional people, *.example.test addresses).
CPU only: run with CUDA_VISIBLE_DEVICES="".

Usage (on tetra):
  . ~/.env_vars; CUDA_VISIBLE_DEVICES="" uv run --with daytona python daytona_sessions.py \
      --out /data/phonon/phonon_bench_v1/daytona_envs.json
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graft_sessions import COMMON_WORDS, INJECT_MARKER  # noqa: E402

LABELS = {"project": "phonon_bench_v1", "role": "session-gen"}
WORK = "/work"
GIT_ENV = {
    "GIT_AUTHOR_NAME": "Sandbox Dev", "GIT_AUTHOR_EMAIL": "dev@sandbox.example.test",
    "GIT_COMMITTER_NAME": "Sandbox Dev", "GIT_COMMITTER_EMAIL": "dev@sandbox.example.test",
    "GIT_AUTHOR_DATE": "2026-11-18T10:00:00-07:00", "GIT_COMMITTER_DATE": "2026-11-18T10:00:00-07:00",
    "GIT_CONFIG_GLOBAL": "/work/_tools/gitconfig", "PYTHONDONTWRITEBYTECODE": "1",
    "NO_COLOR": "1", "TERM": "dumb",
}
MAX_BLOCK_LINES = 40
MAX_SCREEN_LINES = 90


@dataclass
class SessionTemplate:
    env_id: str
    domain: str
    app_category: str
    app_name: str
    window_title: str
    on_screen_template: str
    repo_files: list[str]
    variable_names: list[str]
    distractor_pool: list[str]
    before_cursor_variants: list[dict[str, str]]
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class Scenario:
    env_id: str
    domain: str
    app_category: str
    app_name: str
    window_title: str
    files: dict[str, str]
    setup: list[str]
    capture: list[str]
    prose: list[str]
    extra_terms: list[str]
    terminal: bool = True


# ------------------------------------------------------------------ sandbox tools
GITCONFIG = """[init]
\tdefaultBranch = main
[user]
\tname = Sandbox Dev
\temail = dev@sandbox.example.test
[advice]
\tdetachedHead = false
[color]
\tui = never
"""

RENDER_PY = r'''
import json, mailbox, sys
from email.message import EmailMessage

mode, path = sys.argv[1], sys.argv[2]
if mode == "chat":
    d = json.load(open(path))
    print(f"# {d['channel']}  |  {d.get('topic', '')}")
    print()
    for m in d["messages"]:
        print(f"[{m['ts']}] {m['user']}: {m['text']}")
        for r in m.get("replies", []):
            print(f"    -> [{r['ts']}] {r['user']}: {r['text']}")
        if m.get("reactions"):
            print("    " + "  ".join(f":{k}: {v}" for k, v in m["reactions"].items()))
elif mode == "chat-prose":
    d = json.load(open(path))
    for m in d["messages"]:
        print(m["text"])
        for r in m.get("replies", []):
            print(r["text"])
elif mode == "mbox-build":
    t = json.load(open(path))
    box = mailbox.mbox(sys.argv[3])
    prev = None
    for i, m in enumerate(t["messages"]):
        msg = EmailMessage()
        msg["From"], msg["To"], msg["Date"] = m["from"], m["to"], m["date"]
        msg["Subject"] = ("Re: " if i else "") + t["subject"]
        msg["Message-ID"] = f"<{t['id']}.{i}@mail.example.test>"
        if prev:
            msg["In-Reply-To"] = prev
        msg.set_content(m["body"])
        box.add(msg)
        prev = msg["Message-ID"]
    box.flush()
    print(f"wrote {len(t['messages'])} messages to {sys.argv[3]}")
elif mode == "mbox-view":
    msgs = list(mailbox.mbox(path))
    print(f"Inbox > {msgs[-1]['Subject']}   ({len(msgs)} messages in thread)")
    for msg in reversed(msgs):
        print("-" * 64)
        print(f"From: {msg['From']}")
        print(f"To:   {msg['To']}")
        print(f"Date: {msg['Date']}")
        print()
        print(msg.get_payload(decode=True).decode().rstrip())
elif mode == "mbox-prose":
    for msg in mailbox.mbox(path):
        print(msg.get_payload(decode=True).decode())
'''

IDENTS_PY = r'''
import os, re, sys, json
root = sys.argv[1]
pats = [r"\bdef\s+(\w+)", r"\bclass\s+(\w+)", r"\bfn\s+(\w+)", r"\bstruct\s+(\w+)", r"\benum\s+(\w+)",
        r"\bfunction\s+(\w+)", r"\b(?:const|let|var)\s+(?:mut\s+)?(\w+)", r"^\s*(\w+)\s*[:=](?!=)",
        r"CREATE\s+(?:TABLE|INDEX)\s+(\w+)", r'"(\w+)"\s*:', r"(#[a-z0-9][a-z0-9\-]+)", r"\b([A-Z]{2,}-\d+)\b"]
skip = {"self", "true", "false", "None", "null", "return", "import", "from", "the", "and"}
seen = []
for dp, dns, fns in os.walk(root):
    dns[:] = [d for d in dns if d not in (".git", "__pycache__", ".pytest_cache", "_tools")]
    for fn in sorted(fns):
        if fn in ("export.json", "thread.json"):  # app data exports, not code the user sees
            continue
        if not fn.endswith((".py", ".rs", ".js", ".sql", ".json", ".toml", ".yaml", ".md", ".sh", ".cfg")):
            continue
        text = open(os.path.join(dp, fn), errors="ignore").read()
        for p in pats:
            for m in re.finditer(p, text, re.M | re.I if "CREATE" in p else re.M):
                w = m.group(1)
                if len(w) >= 3 and w not in skip and not w.startswith("__") and w not in seen:
                    seen.append(w)
print(json.dumps(seen[:60]))
'''


# ------------------------------------------------------------------ scenarios
def _chat(channel: str, topic: str, msgs: list[tuple]) -> str:
    out = []
    for m in msgs:
        ts, user, text = m[0], m[1], m[2]
        rec: dict[str, Any] = {"ts": ts, "user": user, "text": text}
        if len(m) > 3 and m[3]:
            rec["replies"] = [{"ts": r[0], "user": r[1], "text": r[2]} for r in m[3]]
        if len(m) > 4 and m[4]:
            rec["reactions"] = m[4]
        out.append(rec)
    return json.dumps({"channel": channel, "topic": topic, "messages": out}, indent=2)


def _thread(tid: str, subject: str, msgs: list[tuple]) -> str:
    return json.dumps({"id": tid, "subject": subject, "messages": [
        {"from": f, "to": t, "date": d, "body": b} for f, t, d, b in msgs]}, indent=2)


def _git_init(msg: str) -> str:
    return f"git init -q && git add -A && git commit -qm {json.dumps(msg)}"


def scenarios() -> list[Scenario]:
    S: list[Scenario] = []

    # ---------------------------------------------------------------- code (6)
    S.append(Scenario(
        "code_py_ratelimiter_pytest", "code", "ide", "VS Code", "limiter.py - throttlekit - Visual Studio Code",
        files={
            "throttlekit/__init__.py": "from .limiter import TokenBucket, RateLimitExceeded\n",
            "throttlekit/limiter.py": '''"""Token-bucket rate limiter used by the ingest gateway."""
import time


class RateLimitExceeded(Exception):
    pass


class TokenBucket:
    def __init__(self, capacity: int, refill_per_sec: float, clock=time.monotonic):
        self.capacity = capacity
        self.refill_per_sec = refill_per_sec
        self._clock = clock
        self._tokens = float(capacity)
        self._last_refill = clock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = now - self._last_refill
        self._tokens = elapsed * self.refill_per_sec
        self._last_refill = now

    def acquire(self, cost: int = 1) -> None:
        self._refill()
        if self._tokens < cost:
            raise RateLimitExceeded(f"need {cost}, have {self._tokens:.2f}")
        self._tokens -= cost
''',
            "tests/test_limiter.py": '''import pytest
from throttlekit import TokenBucket, RateLimitExceeded


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_burst_up_to_capacity():
    clock = FakeClock()
    bucket = TokenBucket(capacity=5, refill_per_sec=1.0, clock=clock)
    for _ in range(5):
        bucket.acquire()
    with pytest.raises(RateLimitExceeded):
        bucket.acquire()


def test_refill_is_capped_at_capacity():
    clock = FakeClock()
    bucket = TokenBucket(capacity=3, refill_per_sec=10.0, clock=clock)
    clock.now += 60
    bucket.acquire(3)
    with pytest.raises(RateLimitExceeded):
        bucket.acquire()
''',
            "pyproject.toml": '[project]\nname = "throttlekit"\nversion = "0.4.1"\nrequires-python = ">=3.11"\n',
        },
        setup=[_git_init("Add token bucket limiter for the ingest gateway."),
               "python3 - <<'EOF'\nimport re,io\np='throttlekit/limiter.py'\ns=open(p).read()\n"
               "s=s.replace('    def acquire(self, cost: int = 1) -> None:','    def acquire(self, cost: int = 1) -> None:\\n        \"\"\"Take cost tokens or raise RateLimitExceeded.\"\"\"')\n"
               "open(p,'w').write(s)\nEOF"],
        capture=["git status", "git diff --stat", "python3 -m pytest -q -p no:cacheprovider 2>&1 | tail -n 32"],
        prose=["git log --format=%B", "grep -h '\"\"\"' -r throttlekit | tr -d '\"'"],
        extra_terms=["LeakyBucket", "SlidingWindowLog", "burst_allowance", "retry_after_ms", "redis-cell",
                     "x-ratelimit-remaining", "GCRA", "token_refill_rate", "monotonic_ns", "Backpressure"],
    ))

    S.append(Scenario(
        "code_rust_borrowck_router", "code", "terminal", "Alacritty", "shard-router: rustc src/main.rs",
        files={
            "src/main.rs": '''use std::collections::HashMap;

/// Routes tenant keys to storage shards, memoizing the placement.
#[derive(Debug)]
struct ShardRouter {
    shards: Vec<String>,
    placement_cache: HashMap<u64, usize>,
}

impl ShardRouter {
    fn route(&mut self, tenant_key: u64) -> &String {
        let n = self.shards.len() as u64;
        let idx = *self.placement_cache.entry(tenant_key).or_insert((tenant_key % n) as usize);
        &self.shards[idx]
    }
}

fn main() {
    let mut router = ShardRouter {
        shards: vec!["shard-us-east-a".into(), "shard-us-east-b".into()],
        placement_cache: HashMap::new(),
    };
    let first = router.route(42);
    let second = router.route(7);
    println!("{first} {second}");
}
''',
            "Cargo.toml": '[package]\nname = "shard-router"\nversion = "0.2.0"\nedition = "2021"\n',
            "NOTES.md": "Placement must stay stable across restarts. The cache is a stopgap until we persist placements in the control plane. Do not clone the shard names on the hot path.\n",
        },
        setup=[_git_init("Introduce ShardRouter with a memoized placement cache.")],
        capture=["rustc --edition 2021 -o /tmp/shard_router src/main.rs 2>&1 | head -n 30", "git status --short"],
        prose=["git log --format=%B", "cat NOTES.md"],
        extra_terms=["RefCell", "Arc<Mutex", "consistent_hashing", "rendezvous_hash", "jump_consistent_hash",
                     "borrow_mut", "NonLexicalLifetimes", "PhantomData", "tokio::sync", "DashMap"],
    ))

    S.append(Scenario(
        "code_node_invoice_typeerror", "code", "terminal", "iTerm2", "billing-svc — node --test",
        files={
            "src/invoice.js": ''''use strict';

function subtotalCents(invoice) {
  return invoice.lineItems.reduce((sum, li) => sum + li.unitCents * li.quantity, 0);
}

// Applies a percentage coupon to the subtotal and rounds half-up to whole cents.
function applyDiscount(invoice, coupon) {
  const subtotal = subtotalCents(invoice);
  return Math.round(subtotal * (1 - coupon.percentOff / 100));
}

function formatCurrency(cents, currency = 'USD') {
  return new Intl.NumberFormat('en-US', { style: 'currency', currency }).format(cents / 100);
}

module.exports = { subtotalCents, applyDiscount, formatCurrency };
''',
            "test/invoice.test.js": ''''use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { applyDiscount, formatCurrency } = require('../src/invoice');

const invoice = { id: 'inv_7f3a', lineItems: [{ sku: 'seat-pro', unitCents: 1200, quantity: 3 }] };

test('applies percentage coupon to subtotal', () => {
  assert.equal(applyDiscount(invoice, { percentOff: 25 }), 2700);
});

test('invoices without a coupon keep the full subtotal', () => {
  assert.equal(applyDiscount(invoice, undefined), 3600);
});

test('formats cents as currency', () => {
  assert.equal(formatCurrency(2700), '$27.00');
});
''',
            "package.json": '{\n  "name": "billing-svc",\n  "version": "1.8.0",\n  "scripts": {"test": "node --test"}\n}\n',
        },
        setup=[_git_init("Add coupon support to invoice totals.")],
        capture=["node --test 2>&1 | grep -v '^#' | head -n 34"],
        prose=["git log --format=%B", "grep -h '//' src/invoice.js | sed 's|// ||'"],
        extra_terms=["StripeCheckout", "prorationBehavior", "idempotencyKey", "taxRateId", "lineItemId",
                     "webhookSecret", "BigInt", "Intl.PluralRules", "jest.mock", "vitest"],
    ))

    S.append(Scenario(
        "code_git_merge_conflict", "code", "terminal", "Ghostty", "ingest-worker (main|MERGING)",
        files={
            "ingest/config.py": '''RETRY_POLICY = {
    "max_attempts": 4,
    "base_delay_ms": 250,
}
BATCH_SIZE = 500
''',
            "README.md": "Ingest worker that drains the events queue into the warehouse. Retries are bounded so a poison message cannot stall the partition.\n",
        },
        setup=[_git_init("Initial ingest worker config."),
               "git checkout -qb feature/retry-budget\npython3 - <<'EOF'\np = 'ingest/config.py'\n"
               "s = open(p).read().replace('\"max_attempts\": 4,', '\"max_attempts\": 6,\\n    \"retry_budget_ratio\": 0.1,')\n"
               "open(p, 'w').write(s)\nEOF\n"
               "git commit -qam 'Add a retry budget so retries cannot exceed ten percent of traffic.'",
               "git checkout -q main\npython3 - <<'EOF'\np = 'ingest/config.py'\n"
               "s = open(p).read().replace('\"max_attempts\": 4,', '\"max_attempts\": 3,\\n    \"jitter\": \"full\",')\n"
               "open(p, 'w').write(s)\nEOF\n"
               "git commit -qam 'Use full jitter and fewer attempts after the queue backlog incident.'",
               "git merge feature/retry-budget >/tmp/merge.log 2>&1 || true"],
        capture=["cat /tmp/merge.log", "git status", "cat ingest/config.py"],
        prose=["git log --all --format=%B", "cat README.md"],
        extra_terms=["exponential_backoff", "dead_letter_queue", "circuit_breaker", "max_inflight",
                     "visibility_timeout", "git rerere", "ours/theirs", "rebase --onto", "cherry-pick", "DLQ"],
    ))

    S.append(Scenario(
        "code_pr_review_diff", "code", "browser", "GitHub", "Pull request #482: Cache feature flags per request · flagd-proxy",
        files={
            "flagd_proxy/flags.py": '''import json


def load_flags(path):
    with open(path) as f:
        return json.load(f)


def is_enabled(flags, name, tenant_id):
    flag = flags.get(name, {})
    return tenant_id in flag.get("tenants", [])
''',
            "REVIEW.md": "",
        },
        setup=[_git_init("Initial flag evaluation."),
               "git checkout -qb perf/request-scoped-flags && cat > flagd_proxy/flags.py <<'EOF'\nimport json\nfrom functools import lru_cache\n\n\n@lru_cache(maxsize=1)\ndef load_flags(path):\n    with open(path) as f:\n        return json.load(f)\n\n\ndef is_enabled(flags, name, tenant_id, default=False):\n    flag = flags.get(name)\n    if flag is None:\n        return default\n    return tenant_id in set(flag.get(\"tenants\", ()))\nEOF\ngit commit -qam 'Cache parsed flags and add a default for unknown flags.'",
               "cat > REVIEW.md <<'EOF'\nlru_cache on load_flags means a flag flip never reaches a running pod, which breaks the kill switch.\nCan we key the cache on the file mtime instead, or scope it to the request?\nBuilding a set on every call is slower than the list scan for the typical three tenants.\nThe default argument is a nice touch, but please document it in the README.\nEOF"],
        capture=["git log --oneline --all", "git diff main...perf/request-scoped-flags", "cat REVIEW.md"],
        prose=["cat REVIEW.md", "git log --all --format=%B"],
        extra_terms=["LaunchDarkly", "OpenFeature", "cachetools.TTLCache", "kill_switch", "stale_while_revalidate",
                     "inotify", "etag", "CODEOWNERS", "squash-merge", "nit:"],
    ))

    S.append(Scenario(
        "code_py_asyncio_traceback", "code", "terminal", "WezTerm", "python sync_worker.py — catalog-sync",
        files={
            "sync_worker.py": '''import asyncio


class UpstreamUnavailable(RuntimeError):
    """Raised when the catalog upstream does not answer within the deadline."""


async def fetch_page(cursor: str, latency_s: float) -> dict:
    await asyncio.sleep(latency_s)
    return {"cursor": cursor, "items": []}


async def sync_catalog(deadline_s: float = 0.05) -> None:
    try:
        await asyncio.wait_for(fetch_page("c_000193", latency_s=0.5), timeout=deadline_s)
    except TimeoutError as exc:
        raise UpstreamUnavailable("catalog upstream exceeded 50ms deadline at cursor c_000193") from exc


if __name__ == "__main__":
    asyncio.run(sync_catalog())
''',
        },
        setup=[_git_init("Add catalog sync worker with a hard upstream deadline.")],
        capture=["python3 sync_worker.py 2>&1 | tail -n 30"],
        prose=["git log --format=%B", "grep -h 'Raised' sync_worker.py | sed 's/^ *\"*//; s/\"*$//'"],
        extra_terms=["TaskGroup", "asyncio.timeout", "ExceptionGroup", "aiohttp.ClientSession", "uvloop",
                     "cancel_scope", "anyio", "backoff.on_exception", "contextvars", "run_in_executor"],
    ))

    # ---------------------------------------------------------- technical (4)
    S.append(Scenario(
        "tech_ml_training_collate", "technical", "terminal", "tmux", "train: python train.py --config configs/sft_small.json",
        files={
            "configs/sft_small.json": json.dumps({"model": "tiny-decoder-110m", "seq_len": 512, "micro_batch": 8,
                                                   "grad_accum": 4, "lr": 3e-4, "warmup_steps": 200,
                                                   "weight_decay": 0.1, "eval_every": 5}, indent=2) + "\n",
            "train.py": '''import json, math, random, sys

cfg = json.load(open(sys.argv[sys.argv.index("--config") + 1]))
rng = random.Random(7)


def lr_at(step):
    return cfg["lr"] * min(1.0, (step + 1) / cfg["warmup_steps"])


def collate(batch):
    for i, sample in enumerate(batch):
        if len(sample["input_ids"]) != cfg["seq_len"]:
            raise ValueError(
                f"collate: expected input_ids of length {cfg['seq_len']}, got {len(sample['input_ids'])} "
                f"(batch {i}, sample {sample['id']!r}); was packing disabled for this shard?")
    return batch


loss = 10.8
for step in range(1, 7):
    loss = loss * 0.93 + rng.uniform(-0.05, 0.05)
    grad_norm = 1.9 * math.exp(-step / 6) + rng.uniform(0, 0.1)
    print(f"step {step:>4} | loss {loss:.4f} | grad_norm {grad_norm:.3f} | lr {lr_at(step):.2e} | tok/s {41200 + rng.randint(-900, 900)}")
    if step % cfg["eval_every"] == 0:
        print(f"step {step:>4} | running eval on val/shard-0007 ...")
        batch = [{"id": f"shard-0007:{118 + j}", "input_ids": [0] * (384 if j == 3 else 512)} for j in range(8)]
        collate(batch)
''',
            "NOTES.md": "The packing flag was turned off for the eval shards last week. Training loss looks healthy, so the bug is only in the eval path. Next step is to re-pack shard 7 and rerun the eval.\n",
        },
        setup=[_git_init("Small SFT config with warmup and eval every five steps.")],
        capture=["cat configs/sft_small.json", "python3 train.py --config configs/sft_small.json 2>&1 | tail -n 20"],
        prose=["cat NOTES.md", "git log --format=%B"],
        extra_terms=["FSDP", "bf16", "gradient_checkpointing", "cosine_schedule", "AdamW", "torch.compile",
                     "DataCollatorWithPadding", "flash_attn", "loss_spike", "wandb.log", "ZeRO-3", "NCCL_TIMEOUT"],
    ))

    S.append(Scenario(
        "tech_sqlite_query_plan", "technical", "terminal", "Warp", "analytics-db — python explain.py",
        files={
            "explain.py": '''import sqlite3, time, random
db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, tenant_id INTEGER, created_at INTEGER, kind TEXT, payload TEXT)")
rng = random.Random(3)
db.executemany("INSERT INTO events (tenant_id, created_at, kind, payload) VALUES (?,?,?,?)",
               [(rng.randint(1, 400), 1700000000 + i * 7, rng.choice(["view", "click", "purchase"]), "{}") for i in range(60000)])
q = "SELECT kind, count(*) FROM events WHERE tenant_id = 217 AND created_at >= 1700200000 GROUP BY kind"
def show(label):
    plan = [r[3] for r in db.execute("EXPLAIN QUERY PLAN " + q)]
    t = time.perf_counter(); rows = db.execute(q).fetchall(); ms = (time.perf_counter() - t) * 1000
    print(f"-- {label}"); [print("   ", p) for p in plan]; print(f"    rows={sorted(rows)}  {ms:.2f} ms")
show("before index")
db.execute("CREATE INDEX idx_events_tenant_created ON events (tenant_id, created_at)")
show("after idx_events_tenant_created")
''',
            "MIGRATION.md": "We add a composite index on tenant and creation time. The dashboard query scans the whole events table today. After the index lands, the query should search the index instead of scanning.\n",
        },
        setup=[_git_init("Add explain script for the tenant dashboard query.")],
        capture=["python3 explain.py 2>&1", "git status --short"],
        prose=["cat MIGRATION.md", "git log --format=%B"],
        extra_terms=["covering_index", "VACUUM ANALYZE", "pg_stat_statements", "BRIN", "partial index",
                     "materialized view", "HypoPG", "seq_scan", "work_mem", "EXPLAIN ANALYZE BUFFERS"],
    ))

    S.append(Scenario(
        "tech_latency_log_triage", "technical", "terminal", "Kitty", "edge-gw: access.log triage",
        files={
            "gen_log.py": '''import random
rng = random.Random(11)
routes = ["/v1/search", "/v1/checkout", "/v1/cart", "/healthz"]
with open("access.log", "w") as f:
    for i in range(4000):
        r = rng.choice(routes)
        lat = rng.lognormvariate(3.2, 0.6) * (6 if r == "/v1/checkout" and i > 3100 else 1)
        st = 503 if (r == "/v1/checkout" and i > 3100 and rng.random() < 0.2) else 200
        f.write(f"2026-11-18T17:{i // 120:02d}:{i % 60:02d}Z {r} {st} {lat:.1f}ms upstream=pool-{rng.randint(1, 4)}\\n")
''',
            "TRIAGE.md": "Checkout latency jumped after the 17:25 deploy. Errors are concentrated on a single upstream pool, so start by draining it. Roll back if p99 stays above one second for ten minutes.\n",
        },
        setup=["python3 gen_log.py", _git_init("Add log generator and triage notes.")],
        capture=["awk '{print $2}' access.log | sort | uniq -c | sort -rn",
                 "grep -c ' 503 ' access.log",
                 "for r in /v1/checkout /v1/search; do printf '%s p99=' $r; grep \" $r \" access.log | awk '{gsub(\"ms\",\"\",$4); print $4}' | sort -n | awk '{a[NR]=$1} END {print a[int(NR*0.99)] \"ms\"}'; done",
                 "grep ' 503 ' access.log | awk '{print $5}' | sort | uniq -c"],
        prose=["cat TRIAGE.md"],
        extra_terms=["Envoy", "outlier_detection", "HPA", "p999", "SLO burn rate", "Grafana", "Loki",
                     "keepalive_timeout", "connection_draining", "canary", "PagerDuty", "upstream_rq_timeout"],
    ))

    S.append(Scenario(
        "tech_rust_ringbuffer_bench", "technical", "terminal", "Alacritty", "ringbuf-bench: ./bench",
        files={
            "bench.rs": '''use std::time::Instant;

struct RingBuffer { buf: Vec<u64>, head: usize, len: usize }

impl RingBuffer {
    fn with_capacity(cap: usize) -> Self { Self { buf: vec![0; cap.next_power_of_two()], head: 0, len: 0 } }
    #[inline] fn push(&mut self, v: u64) {
        let mask = self.buf.len() - 1;
        let idx = (self.head + self.len) & mask;
        self.buf[idx] = v;
        if self.len == self.buf.len() { self.head = (self.head + 1) & mask; } else { self.len += 1; }
    }
}

fn main() {
    for cap in [1024usize, 65536, 1 << 20] {
        let mut rb = RingBuffer::with_capacity(cap);
        let n = 50_000_000u64;
        let t = Instant::now();
        for i in 0..n { rb.push(i); }
        let s = t.elapsed().as_secs_f64();
        println!("capacity={cap:>8}  pushes={n}  {:.1} Mpush/s  checksum={}", n as f64 / s / 1e6, rb.buf[rb.head]);
    }
}
''',
            "PERF.md": "Masking with a power of two keeps the hot loop branch-light. The large capacity spills out of L2, so expect a drop there. Compare against the crossbeam queue before we switch.\n",
        },
        setup=[_git_init("Ring buffer microbenchmark."), "rustc -O -o bench bench.rs"],
        capture=["rustc --version", "./bench", "ls -la bench"],
        prose=["cat PERF.md"],
        extra_terms=["crossbeam::ArrayQueue", "criterion", "false_sharing", "CachePadded", "perf stat",
                     "LLC-load-misses", "SeqCst", "AtomicUsize", "SPSC", "hugepages", "prefetch"],
    ))

    # ----------------------------------------------------------- ai_prompt (3)
    S.append(Scenario(
        "ai_prompt_eval_harness", "ai_prompt", "ide", "Cursor", "system.md — support-summarizer — Cursor",
        files={
            "prompts/system.md": "You are a support-ticket summarizer.\nReturn exactly three bullet points: the customer's problem, what was tried, and the next action.\nNever include the customer's email address or order number.\nIf the ticket is not in English, summarize in English and note the original language.\n",
            "evals/cases.jsonl": "\n".join(json.dumps(c) for c in [
                {"id": "t01", "ticket": "Refund still not received after 9 days, order 55120.", "must_not": ["55120"]},
                {"id": "t02", "ticket": "La app se cierra al abrir el carrito.", "must": ["Spanish"]},
                {"id": "t03", "ticket": "Cannot log in, reset email never arrives (help@example.test).", "must_not": ["help@example.test"]},
                {"id": "t04", "ticket": "Dark mode toggle missing on tablet.", "must": []},
            ]) + "\n",
            "evals/run.py": '''import json
def fake_model(ticket):
    # Deterministic stand-in for the model so the harness itself is testable.
    out = ["- Problem: " + ticket, "- Tried: nothing noted", "- Next: escalate to tier 2"]
    return "\\n".join(out)
cases = [json.loads(l) for l in open("evals/cases.jsonl")]
fails = 0
for c in cases:
    out = fake_model(c["ticket"])
    bad = [s for s in c.get("must_not", []) if s in out] + [s for s in c.get("must", []) if s not in out]
    print(f"{c['id']}  {'PASS' if not bad else 'FAIL'}  {'' if not bad else 'violations=' + str(bad)}")
    fails += bool(bad)
print(f"\\n{len(cases) - fails}/{len(cases)} passed  (prompt=prompts/system.md, model=fake_model)")
''',
        },
        setup=[_git_init("Support summarizer prompt and eval cases.")],
        capture=["cat prompts/system.md", "python3 evals/run.py"],
        prose=["cat prompts/system.md"],
        extra_terms=["few-shot", "chain_of_thought", "temperature=0", "structured_output", "JSON mode",
                     "rubric_grader", "LLM-as-judge", "golden_set", "max_tokens", "stop_sequences", "PII_redaction"],
    ))

    S.append(Scenario(
        "ai_prompt_tool_schema", "ai_prompt", "ide", "Zed", "tools.json — calendar-agent",
        files={
            "tools.json": json.dumps({"tools": [
                {"name": "find_free_slots", "description": "Find open slots across attendees' calendars.",
                 "parameters": {"type": "object", "properties": {"attendees": {"type": "array"}, "window_days": {"type": "integer"}},
                                "required": ["attendees"]}},
                {"name": "create_calendar_hold", "description": "Place a tentative hold on a slot.",
                 "parameters": {"type": "object", "properties": {"slot_start": {"type": "string"}, "title": {"type": "string"}},
                                "required": ["slot_start", "duration_minutes"]}},
            ]}, indent=2) + "\n",
            "validate.py": '''import json
spec = json.load(open("tools.json"))
for tool in spec["tools"]:
    props = tool["parameters"]["properties"]
    missing = [r for r in tool["parameters"]["required"] if r not in props]
    status = "ok" if not missing else f"ERROR required but not in properties: {missing}"
    print(f"{tool['name']:<24} params={sorted(props)}  {status}")
''',
            "AGENT.md": "The agent books meetings on behalf of the team. It should always propose slots before placing a hold. Holds expire after one day unless someone confirms them.\n",
        },
        setup=[_git_init("Calendar agent tool definitions.")],
        capture=["python3 validate.py", "git status"],
        prose=["cat AGENT.md"],
        extra_terms=["tool_choice", "function_calling", "input_schema", "enum", "additionalProperties",
                     "parallel_tool_calls", "tool_use_id", "MCP server", "pydantic.BaseModel", "jsonschema.validate"],
    ))

    S.append(Scenario(
        "ai_prompt_prompt_iteration", "ai_prompt", "terminal", "Ghostty", "prompt-lab: git diff --word-diff",
        files={
            "prompts/release_notes.md": "Write release notes for the changes below.\nUse a friendly tone.\nGroup changes by feature.\n",
        },
        setup=[_git_init("Release notes prompt v1."),
               "cat > prompts/release_notes.md <<'EOF'\nWrite release notes for the merged pull requests below.\nUse a plain, direct tone and avoid marketing language.\nGroup changes under Added, Changed, and Fixed.\nSkip internal refactors unless they change behavior.\nEOF\ngit commit -qam 'Tighten the release notes prompt after reviewer feedback.'"],
        capture=["git log --oneline", "git diff --word-diff HEAD~1 HEAD"],
        prose=["cat prompts/release_notes.md", "git log --format=%B"],
        extra_terms=["system_prompt", "prompt_caching", "Keep a Changelog", "semver", "conventional commits",
                     "ablation", "prompt_version", "A/B eval", "regression suite", "instruction_hierarchy"],
    ))

    # ----------------------------------------------------------- work_chat (3)
    S.append(Scenario(
        "chat_incident_channel", "work_chat", "chat", "Slack", "#inc-2291-checkout-latency | Nimbus Retail",
        files={"export.json": _chat("#inc-2291-checkout-latency", "SEV2: checkout p99 above 4s since 17:25", [
            ("17:31", "lena.ortiz", "Declaring SEV2. Checkout p99 is above four seconds and the error rate is climbing.", [
                ("17:33", "dev.kapoor", "Errors are all from upstream pool 3, the other pools look fine."),
                ("17:35", "lena.ortiz", "Can you drain pool 3 and watch the dashboard for five minutes?")]),
            ("17:41", "dev.kapoor", "Pool 3 drained. p99 is back under one second, but we still have retries queued.", [], {"eyes": 2}),
            ("17:44", "sam.whitfield", "The 17:25 deploy bumped the connection pool size, I think that is the trigger."),
            ("17:52", "lena.ortiz", "Rolling back the deploy now. I will post a summary in the postmortem doc.", [], {"white_check_mark": 3}),
        ])},
        setup=["python3 /work/_tools/render.py chat export.json > view.txt", _git_init("incident export")],
        capture=["cat view.txt"],
        prose=["python3 /work/_tools/render.py chat-prose export.json"],
        extra_terms=["incident commander", "statuspage", "SEV1", "runbook", "postmortem", "blameless",
                     "on-call handoff", "error budget", "mitigated", "Opsgenie", "war room"],
        terminal=False,
    ))

    S.append(Scenario(
        "chat_standup_thread", "work_chat", "chat", "Slack", "#team-ingest | Nimbus Retail",
        files={"export.json": _chat("#team-ingest", "Async standup, post by 10am", [
            ("09:12", "priya.n", "Yesterday I finished the schema migration for the events table. Today I am pairing on the backfill.", [], {"tada": 2}),
            ("09:20", "marco.b", "Still blocked on the warehouse credentials, can someone with admin access rotate them?", [
                ("09:24", "lena.ortiz", "I can do it after the platform sync, should be done by noon.")]),
            ("09:31", "jun.park", "Shipping the dedupe fix today. The flaky test was a timezone bug, not a race."),
            ("09:40", "priya.n", "Reminder that the backfill will slow the replica for about an hour."),
        ])},
        setup=["python3 /work/_tools/render.py chat export.json > view.txt", _git_init("standup export")],
        capture=["cat view.txt"],
        prose=["python3 /work/_tools/render.py chat-prose export.json"],
        extra_terms=["sprint planning", "Jira", "Linear", "retro", "OKR", "blocked on", "carryover",
                     "story points", "design review", "huddle", "WIP limit"],
        terminal=False,
    ))

    S.append(Scenario(
        "chat_pr_review_thread", "work_chat", "chat", "Microsoft Teams", "Platform Eng > code-review",
        files={
            "svc/pool.py": "POOL_SIZE = 20\nCONNECT_TIMEOUT_S = 2.0\n",
            "export.json": "",
        },
        setup=[_git_init("pool defaults"),
               "python3 -c \"open('svc/pool.py','w').write('POOL_SIZE = 64\\nCONNECT_TIMEOUT_S = 0.5\\n')\"",
               "git diff > change.diff",
               "python3 - <<'EOF'\nimport json\ndiff = open('change.diff').read().strip().splitlines()\nchanged = [l for l in diff if l.startswith(('+P','-P','+C','-C'))]\nmsgs = [\n {'ts':'14:02','user':'sam.whitfield','text':'Opened the pool change for review, it is a two line diff: ' + ' | '.join(changed)},\n {'ts':'14:09','user':'lena.ortiz','text':'Sixty four connections per pod times forty pods will exceed the database connection limit.','replies':[{'ts':'14:11','user':'sam.whitfield','text':'Good catch, I will cap it at thirty two and add pgbouncer in front.'}]},\n {'ts':'14:15','user':'jun.park','text':'Half a second connect timeout is aggressive during failover, can we keep two seconds?'},\n]\njson.dump({'channel':'Platform Eng > code-review','topic':'PR: tune connection pool','messages':msgs}, open('export.json','w'), indent=2)\nEOF",
               "python3 /work/_tools/render.py chat export.json > view.txt"],
        capture=["cat change.diff", "cat view.txt"],
        prose=["python3 /work/_tools/render.py chat-prose export.json"],
        extra_terms=["pgbouncer", "max_connections", "LGTM", "request changes", "approve", "follow-up PR",
                     "connection storm", "HikariCP", "pool_pre_ping", "read replica"],
        terminal=False,
    ))

    # ---------------------------------------------------------------- email (3)
    S.append(Scenario(
        "email_reply_chain_contract", "email", "email", "Gmail", "Re: Renewal terms for the analytics contract - Mail",
        files={"thread.json": _thread("renew-0917", "Renewal terms for the analytics contract", [
            ("Avery Chen <avery@vendor.example.test>", "ops@nimbus.example.test", "Mon, 16 Nov 2026 09:14:00 -0700",
             "Hi team,\n\nAttached are the renewal terms for next year. The seat price goes up four percent, but we can hold this year's rate if you sign a two year term.\n\nBest,\nAvery"),
            ("Dana Brooks <dana@nimbus.example.test>", "avery@vendor.example.test", "Mon, 16 Nov 2026 13:40:00 -0700",
             "Thanks Avery.\n\nWe would like to keep the one year term. Could you share usage from the last quarter so we can right-size the seat count?\n\nDana"),
            ("Avery Chen <avery@vendor.example.test>", "dana@nimbus.example.test", "Tue, 17 Nov 2026 08:05:00 -0700",
             "Sure, usage report is attached. You averaged ninety active seats out of one hundred and twenty.\nLet me know if a smaller tier works for you.\n\nAvery"),
        ])},
        setup=["python3 /work/_tools/render.py mbox-build thread.json thread.mbox"],
        capture=["python3 /work/_tools/render.py mbox-view thread.mbox"],
        prose=["python3 /work/_tools/render.py mbox-prose thread.mbox"],
        extra_terms=["MSA", "order form", "auto-renewal", "net 30", "purchase order", "procurement",
                     "true-up", "DPA", "SOC 2 report", "countersigned", "redline"],
        terminal=False,
    ))

    S.append(Scenario(
        "email_vendor_quote", "email", "email", "Outlook", "Quote Q-77812: rack hardware - Outlook",
        files={
            "quote.py": '''items = [("2U compute node, 64 cores", 4, 9800), ("25GbE switch, 48 port", 2, 6400),
         ("PDU, metered, 30A", 4, 780), ("Install and cabling", 1, 2200)]
print("Line item".ljust(30), "Qty".rjust(4), "Unit".rjust(9), "Total".rjust(10))
for name, q, unit in items:
    print(name.ljust(30), str(q).rjust(4), f"${unit:,}".rjust(9), f"${q*unit:,}".rjust(10))
total = sum(q * u for _, q, u in items)
print("".ljust(30), "".rjust(4), "Subtotal".rjust(9), f"${total:,}".rjust(10))
''',
            "thread.json": _thread("quote-77812", "Quote Q-77812: rack hardware", [
                ("Rosa Lind <rosa@hardware.example.test>", "infra@nimbus.example.test", "Wed, 18 Nov 2026 10:02:00 -0700",
                 "Hello,\n\nPlease find the quote for the rack expansion below. Lead time is about six weeks from the purchase order.\nThe quote is valid until the end of the month.\n\nRegards,\nRosa"),
                ("Kai Morgan <kai@nimbus.example.test>", "rosa@hardware.example.test", "Wed, 18 Nov 2026 15:26:00 -0700",
                 "Thanks Rosa.\n\nCan you split shipping into two deliveries? We only have power for two nodes until the new circuit is installed.\n\nKai"),
            ]),
        },
        setup=["python3 /work/_tools/render.py mbox-build thread.json thread.mbox", "python3 quote.py > quote.txt"],
        capture=["python3 /work/_tools/render.py mbox-view thread.mbox", "cat quote.txt"],
        prose=["python3 /work/_tools/render.py mbox-prose thread.mbox"],
        extra_terms=["RMA", "lead time", "Incoterms", "FOB", "drop ship", "BOM", "colocation", "cross-connect",
                     "remote hands", "rack units", "C13"],
        terminal=False,
    ))

    S.append(Scenario(
        "email_launch_coordination", "email", "email", "Apple Mail", "Launch checklist for the 2.0 release",
        files={"thread.json": _thread("launch-20", "Launch checklist for the 2.0 release", [
            ("Mira Patel <mira@nimbus.example.test>", "launch@nimbus.example.test", "Thu, 19 Nov 2026 09:00:00 -0700",
             "Hi all,\n\nWe are targeting Tuesday for the 2.0 release. Docs, support macros, and the changelog need to be final by Monday at noon.\nPlease reply with your status.\n\nMira"),
            ("Theo Grant <theo@nimbus.example.test>", "launch@nimbus.example.test", "Thu, 19 Nov 2026 11:47:00 -0700",
             "Docs are done except for the migration guide, which waits on the final API names.\nSupport macros are drafted and in review.\n\nTheo"),
            ("Mira Patel <mira@nimbus.example.test>", "launch@nimbus.example.test", "Thu, 19 Nov 2026 12:30:00 -0700",
             "Thanks Theo. Engineering will freeze the API names tomorrow morning.\nIf anything slips, we move the release to Thursday.\n\nMira"),
        ])},
        setup=["python3 /work/_tools/render.py mbox-build thread.json thread.mbox"],
        capture=["python3 /work/_tools/render.py mbox-view thread.mbox"],
        prose=["python3 /work/_tools/render.py mbox-prose thread.mbox"],
        extra_terms=["go/no-go", "code freeze", "release train", "feature flag rollout", "beta cohort",
                     "press embargo", "status page", "hotfix window", "launch readiness review", "GA"],
        terminal=False,
    ))

    # ----------------------------------------------------------- docs_notes (3)
    S.append(Scenario(
        "docs_adr_event_bus", "docs_notes", "notes", "Obsidian", "ADR-014 Event bus choice - Obsidian",
        files={
            "docs/adr/ADR-014-event-bus.md": "# ADR-014: Event bus for order events\n\nStatus: Proposed\n\n## Context\nOrder events are published from three services today, each with its own retry logic. Consumers miss events during deploys because there is no durable log.\n\n## Decision\nWe will publish order events to a durable log with seven day retention. Consumers track their own offsets and can replay after an outage.\n\n## Consequences\nWe take on operating a new cluster. Schemas must be versioned, and breaking changes need a new topic.\n",
            "docs/adr/ADR-013-idempotency-keys.md": "# ADR-013: Idempotency keys\n\nStatus: Accepted\n\nEvery write endpoint accepts an idempotency key. Keys expire after twenty four hours.\n",
            "services/orders/README.md": "Orders service owns the order lifecycle.\n",
            "services/payments/README.md": "Payments service talks to the card processor.\n",
        },
        setup=[_git_init("Draft ADR-014.")],
        capture=["find docs services -type f | sort", "cat docs/adr/ADR-014-event-bus.md"],
        prose=["cat docs/adr/*.md | grep -v '^#' | grep -v '^Status'"],
        extra_terms=["Kafka", "Redpanda", "NATS JetStream", "schema registry", "Avro", "Protobuf",
                     "exactly-once", "consumer lag", "compaction", "outbox pattern", "CDC", "Debezium"],
        terminal=False,
    ))

    S.append(Scenario(
        "docs_meeting_notes_planning", "docs_notes", "notes", "Notion", "Q1 planning notes - Notion",
        files={
            "notes/q1-planning.md": "# Q1 planning, platform team\n\nAttendees: Lena, Marco, Priya, Jun\n\n## Themes\n- Reliability first, since two incidents last quarter came from config drift.\n- Cut build times in half for the main monorepo.\n\n## Decisions\n- We will move config to a single source of truth before adding new services.\n- Build cache work starts in week two.\n\n## Action items\n- TODO Marco: write the config drift proposal by Friday.\n- TODO Priya: measure current build times per target.\n- TODO Jun: draft the on-call rotation for the holidays.\n",
        },
        setup=[_git_init("Q1 planning notes.")],
        capture=["cat notes/q1-planning.md", "grep -n 'TODO' notes/q1-planning.md"],
        prose=["grep -v '^#' notes/q1-planning.md | sed 's/^- //; s/^TODO [A-Za-z]*: //'"],
        extra_terms=["roadmap", "headcount", "Bazel", "remote cache", "Turborepo", "Nx", "config drift",
                     "golden path", "platform charter", "RFC", "north star metric"],
        terminal=False,
    ))

    S.append(Scenario(
        "docs_runbook_key_rotation", "docs_notes", "editor", "Sublime Text", "rotate-keys.md — runbooks",
        files={
            "runbooks/rotate-keys.md": "# Rotate service signing keys\n\nRun this quarterly or right after a suspected leak.\n\n1. Generate the new key pair in the vault and tag it as pending.\n2. Deploy consumers that accept both the old and the new key.\n3. Switch signers to the new key and watch the verification error rate.\n4. Retire the old key after twenty four hours.\n\nIf verification errors spike, switch signers back and page the security on-call.\n",
            "scripts/rotate_keys.sh": "#!/usr/bin/env bash\nset -euo pipefail\nDRY_RUN=${1:-}\nfor svc in orders payments notifications; do\n  if [[ \"$DRY_RUN\" == \"--dry-run\" ]]; then\n    echo \"[dry-run] would rotate signing key for $svc (key_id=${svc}-2026q4)\"\n  fi\ndone\necho \"[dry-run] 3 services, 0 changes applied\"\n",
        },
        setup=["chmod +x scripts/rotate_keys.sh", _git_init("Key rotation runbook.")],
        capture=["cat runbooks/rotate-keys.md", "./scripts/rotate_keys.sh --dry-run"],
        prose=["grep -v '^#' runbooks/rotate-keys.md | sed 's/^[0-9]\\. //'"],
        extra_terms=["HashiCorp Vault", "KMS", "JWKS", "kid header", "envelope encryption", "HSM",
                     "break-glass", "key ceremony", "cosign", "SOPS", "age encryption"],
        terminal=False,
    ))

    # ------------------------------------------------------------ long_form (2)
    S.append(Scenario(
        "long_blog_draft_oncall", "long_form", "editor", "iA Writer", "what-on-call-taught-us.md",
        files={
            "drafts/what-on-call-taught-us.md": "# What a year of on-call taught us\n\nWhen we started the rotation, every page felt like an emergency. Most of them were not. Over the year we learned that a quiet pager is a product of boring systems, not heroic responders.\n\n## Alerts are a contract\n\nAn alert should mean that a human needs to act now. If the right response is to wait and see, it belongs on a dashboard. We deleted about half of our alerts and nobody noticed, which says a lot about the half we kept.\n\n## Handoffs matter more than tools\n\nThe worst incidents started during a handoff. Writing down what is in flight, even in three sentences, saved us more time than any new tool.\n",
        },
        setup=[_git_init("First draft of the on-call post.")],
        capture=["wc -w drafts/what-on-call-taught-us.md", "grep -n '^#' drafts/what-on-call-taught-us.md",
                 "sed -n '3,12p' drafts/what-on-call-taught-us.md"],
        prose=["grep -v '^#' drafts/what-on-call-taught-us.md"],
        extra_terms=["toil", "alert fatigue", "SRE book", "pager load", "follow-the-sun", "shadow shift",
                     "incident review", "MTTR", "signal-to-noise", "escalation policy"],
        terminal=False,
    ))

    S.append(Scenario(
        "long_design_essay_offline", "long_form", "editor", "Google Docs", "Designing for offline first - Google Docs",
        files={
            "essay/offline-first.md": "# Designing for offline first\n\nMost apps treat the network as a given and offline as an error. Field teams see the opposite. They spend hours in basements, warehouses, and rural sites where a signal is a luxury.\n\nAn offline first app keeps a local copy of the data the user needs and syncs changes when it can. The hard part is not storage, it is conflict resolution. Two people edit the same record, and both edits matter.\n\nWe settled on a simple rule. The last writer wins for scalar fields, and lists merge by item. It is not perfect, but users understand it, and that matters more than elegance.\n",
        },
        setup=[_git_init("Offline-first essay draft.")],
        capture=["wc -w essay/offline-first.md", "cat essay/offline-first.md"],
        prose=["grep -v '^#' essay/offline-first.md"],
        extra_terms=["CRDT", "Automerge", "Yjs", "vector clock", "operational transform", "IndexedDB",
                     "service worker", "sync engine", "tombstone", "Lamport timestamp", "local-first"],
        terminal=False,
    ))

    # --------------------------------------------------- personal_messaging (2)
    S.append(Scenario(
        "pm_group_chat_hike", "personal_messaging", "messaging", "Signal", "Saturday hike crew",
        files={"export.json": _chat("Saturday hike crew", "group chat", [
            ("19:02", "Nora", "Are we still on for the hike on Saturday? The forecast says sun until two."),
            ("19:05", "Tomas", "I am in, but I need to be back by four for a birthday dinner.", [], {"thumbsup": 2}),
            ("19:07", "Ines", "Can someone pick me up? My car is in the shop until next week."),
            ("19:09", "Nora", "I can grab you at eight, bring snacks and a rain jacket just in case.", [
                ("19:10", "Ines", "Perfect, thank you so much!")]),
            ("19:15", "Tomas", "Should we do the lake loop or the ridge trail this time?"),
        ])},
        setup=["python3 /work/_tools/render.py chat export.json > view.txt"],
        capture=["cat view.txt"],
        prose=["python3 /work/_tools/render.py chat-prose export.json"],
        extra_terms=["trailhead", "switchbacks", "AllTrails", "carpool", "potluck", "sunscreen",
                     "parking pass", "elevation gain", "picnic", "thermos"],
        terminal=False,
    ))

    S.append(Scenario(
        "pm_dm_moving_help", "personal_messaging", "messaging", "WhatsApp", "Chat with Rafa",
        files={"export.json": _chat("Rafa", "direct message", [
            ("08:41", "Rafa", "Hey, any chance you could help me move a couch on Sunday morning?"),
            ("08:55", "me", "Sure, what time works? I have a call at one."),
            ("08:57", "Rafa", "Ten would be great. I rented a van, so it should only take an hour."),
            ("09:02", "me", "Sounds good, I will bring the straps and the dolly."),
            ("09:03", "Rafa", "You are a lifesaver. Coffee and breakfast are on me."),
        ])},
        setup=["python3 /work/_tools/render.py chat export.json > view.txt"],
        capture=["cat view.txt"],
        prose=["python3 /work/_tools/render.py chat-prose export.json"],
        extra_terms=["U-Haul", "bubble wrap", "moving boxes", "storage unit", "housewarming", "furniture pads",
                     "Venmo", "landlord", "elevator booking", "deposit"],
        terminal=False,
    ))

    # --------------------------------------------------------------- medical (2)
    S.append(Scenario(
        "med_dose_unit_converter", "medical", "ide", "PyCharm", "units.py – dosecalc – PyCharm",
        files={
            "dosecalc/__init__.py": "",
            "dosecalc/units.py": '''"""Mass unit conversion for the synthetic dosing calculator (test fixture only)."""
FACTORS = {"g": 1.0, "mg": 1e-3, "mcg": 1e-5}


def convert(value: float, src: str, dst: str) -> float:
    return value * FACTORS[src] / FACTORS[dst]
''',
            "tests/test_units.py": '''import pytest
from dosecalc.units import convert


def test_mg_to_mcg():
    assert convert(0.25, "mg", "mcg") == pytest.approx(250)


def test_g_to_mg():
    assert convert(1.5, "g", "mg") == pytest.approx(1500)
''',
            "CLINICAL_SAFETY.md": "All conversions must round trip without loss. Microgram errors are the most common unit mistake, so every factor needs a test. This repository contains synthetic fixtures only and no patient data.\n",
        },
        setup=[_git_init("Unit converter for the synthetic dosing calculator.")],
        capture=["python3 -m pytest -q -p no:cacheprovider 2>&1 | tail -n 22", "git status --short"],
        prose=["cat CLINICAL_SAFETY.md", "git log --format=%B"],
        extra_terms=["micrograms", "milliequivalents", "mL/hr", "weight-based dosing", "mg/kg",
                     "creatinine clearance", "Cockcroft-Gault", "therapeutic range", "loading dose", "titration"],
    ))

    S.append(Scenario(
        "med_terminology_glossary", "medical", "notes", "Confluence", "Clinical terminology glossary - Health Informatics",
        files={
            "glossary/terms.json": json.dumps({"terms": [
                {"term": "eGFR", "definition": "Estimated glomerular filtration rate, used to stage kidney function."},
                {"term": "INR", "definition": "International normalized ratio, used to monitor anticoagulation."},
                {"term": "QTc", "definition": "Heart-rate corrected QT interval on an ECG."},
                {"term": "HbA1c", "definition": "Glycated hemoglobin, reflects average glucose over about three months."},
                {"term": "SpO2", "definition": ""},
            ]}, indent=2) + "\n",
            "lint_glossary.py": '''import json
terms = json.load(open("glossary/terms.json"))["terms"]
for t in terms:
    status = "ok" if t["definition"] else "MISSING definition"
    print(f"{t['term']:<8} {status:<20} {t['definition'][:60]}")
print(f"\\n{sum(1 for t in terms if not t['definition'])} of {len(terms)} terms need definitions")
''',
            "README.md": "This glossary standardizes clinical terms used in the scheduling app. Definitions are written for engineers, not clinicians. Every new lab value shown in the UI needs an entry here first.\n",
        },
        setup=[_git_init("Clinical glossary seed.")],
        capture=["python3 lint_glossary.py"],
        prose=["cat README.md", "python3 -c \"import json;[print(t['definition']) for t in json.load(open('glossary/terms.json'))['terms'] if t['definition']]\""],
        extra_terms=["LOINC", "SNOMED CT", "ICD-10", "FHIR Observation", "HL7", "troponin",
                     "lipid panel", "BNP", "reference interval", "CBC with differential"],
        terminal=False,
    ))
    return S


# ------------------------------------------------------------------ extraction
_TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-\.]{1,}[A-Za-z0-9]")
_POOL_BLOCK = {"none", "false", "true", "null", "failed", "failures", "head", "todo", "pass", "fail", "error",
               "inject", "date", "from", "subject", "inbox", "info", "main", "readme", "status", "warn", "debug"}
_MONTHS_DAYS = frozenset("jan feb mar apr jun jul aug sep sept oct nov dec mon tue wed thu fri sat sun".split())
_HEXISH = re.compile(r"x?[0-9a-f]*[0-9][0-9a-f]*")


def distractor_pool_from(text: str, extra: list[str], cap: int = 80,
                         english: frozenset[str] = frozenset()) -> list[str]:
    """Same-session terms a context-biased ASR could wrongly emit.

    Keeps code-shaped tokens (snake_case, camelCase, dotted, digits, long hyphenated),
    short acronyms, and capitalized names seen mid-sentence; drops sentence-initial
    English words, hashes, addresses, and status keywords. Adds curated `extra` terms.
    """
    text = text.replace(INJECT_MARKER, "")
    seen: dict[str, str] = {}
    for t in extra:
        seen.setdefault(t.lower(), t)
    for m in _TERM_RE.finditer(text):
        tok = m.group(0).strip(".-")
        low = tok.lower()
        if len(tok) < 3 or low in COMMON_WORDS or low in _POOL_BLOCK or "/" in tok or ".." in tok:
            continue
        if _HEXISH.fullmatch(low) and len(low) >= 4:
            continue
        before = text[: m.start()].rstrip()
        sentence_initial = not before or before[-1] in ".?!:\n#>-*|"
        codey = ("_" in tok or any(c.isdigit() for c in tok) or any(c.isupper() for c in tok[1:])
                 or "." in tok or ("-" in tok and len(tok) > 5))
        acronym = tok.isupper() and 2 <= len(tok) <= 5 and tok.isalpha()
        # Capitalized plain word: keep only real names (not a lowercase dictionary word).
        name = tok[0].isupper() and tok[1:].islower() and not sentence_initial and low not in english
        if (codey and len(tok) >= 4) or acronym or name:
            seen.setdefault(low, tok)
    return sorted(seen.values(), key=lambda s: (s.lower(), s))[:cap]


def before_cursor_variants(prose: str, env_id: str, n_each: int = 6) -> list[dict[str, str]]:
    sents: list[str] = []
    for line in prose.splitlines():
        line = line.strip().lstrip("-*> ").strip()
        for s in re.split(r"(?<=[.!?])\s+", line):
            s = s.strip()
            if s and s[0].isalpha() and 4 <= len(s.split()) <= 32:
                sents.append(s)
    sents = list(dict.fromkeys(sents))
    ends = [s for s in sents if s[-1] in ".?!"][:n_each]
    mids: list[str] = []
    for s in sents:
        words = s.split()
        if len(words) < 5:
            continue
        h = int(hashlib.sha256((env_id + s).encode()).hexdigest()[:8], 16)
        commas = [i for i, w in enumerate(words[:-2]) if w.endswith(",") and i >= 1]
        k = commas[0] if commas and h % 2 == 0 else 2 + h % (len(words) - 3)
        cut = " ".join(words[: k + 1]).rstrip(".?!:;")
        if cut and cut[-1] not in ".?!":
            mids.append(cut)
        if len(mids) >= n_each:
            break
    return [{"kind": "end", "text": s} for s in ends] + [{"kind": "mid", "text": m} for m in mids]


def build_on_screen(blocks: list[tuple[str, str]], terminal: bool) -> str:
    lines: list[str] = []
    for cmd, out in blocks:
        out_lines = out.rstrip("\n").splitlines()[:MAX_BLOCK_LINES]
        if terminal:
            lines.append(f"$ {cmd}")
        lines.extend(out_lines)
        lines.append("")
    lines = lines[:MAX_SCREEN_LINES]
    while lines and not lines[-1].strip():
        lines.pop()
    lines.insert(inject_position(lines, terminal), INJECT_MARKER)
    return "\n".join(lines)


def inject_position(lines: list[str], terminal: bool) -> int:
    """First block boundary at/after one third of the screen, so injected lines never split
    a compiler error, diff hunk, or message. Terminal: after a blank line. Apps: before an
    unindented line (new message / paragraph). Falls back to the end of the screen."""
    start = max(1, len(lines) // 3)
    for i in range(start, len(lines)):
        if not lines[i - 1].strip() and lines[i].strip():
            return i
        prev = lines[i - 1].rstrip()
        if (not terminal and lines[i].strip() and not lines[i][0].isspace()
                and prev.endswith((".", "?", "!", ")")) and not prev.startswith(("From:", "To:", "Date:"))):
            return i
    return len(lines)


# ------------------------------------------------------------------ sandbox driver
class Runner:
    def __init__(self, sb):
        self.sb = sb
        self.log: list[dict[str, Any]] = []

    def sh(self, cmd: str, cwd: str = WORK, timeout: float = 600, check: bool = True) -> str:
        t = time.time()
        script = ("set -eo pipefail\n" + cmd) if check else cmd
        r = self.sb.exec(script, cwd=cwd, env=GIT_ENV, timeout=timeout, shell="bash")
        out = (r.stdout or "") + (r.stderr or "")
        if not out and getattr(r, "output", None):
            out = r.output
        self.log.append({"cmd": cmd[:160], "cwd": cwd, "exit": r.exit_code, "s": round(time.time() - t, 2)})
        if check and r.exit_code != 0:
            raise RuntimeError(f"sandbox cmd failed ({r.exit_code}) in {cwd}: {cmd[:200]}\n{out[-2000:]}")
        return out


def build_templates(run: Runner) -> tuple[list[SessionTemplate], dict[str, str]]:
    run.sh(f"mkdir -p {WORK}/_tools", cwd="/")
    run.sb.fs.write_text(f"{WORK}/_tools/gitconfig", GITCONFIG)
    run.sb.fs.write_text(f"{WORK}/_tools/render.py", RENDER_PY)
    run.sb.fs.write_text(f"{WORK}/_tools/idents.py", IDENTS_PY)
    run.sh("pip3 install -q --root-user-action=ignore pytest 2>&1 | grep -v notice || true", timeout=300)
    run.sh("export DEBIAN_FRONTEND=noninteractive; apt-get update -qq >/dev/null && "
           "apt-get install -y -qq --no-install-recommends nodejs rustc wamerican >/dev/null", timeout=600)
    # Lowercase dictionary entries only: proper nouns are capitalized in the word list.
    english = frozenset(w for w in run.sb.fs.read_text("/usr/share/dict/american-english").split()
                        if w.islower() and w.isalpha()) | _MONTHS_DAYS
    toolchain = {}
    for tool, cmd in [("git", "git --version"), ("python", "python3 --version"), ("pytest", "python3 -m pytest --version"),
                      ("node", "node --version"), ("rustc", "rustc --version"), ("os", "grep PRETTY_NAME /etc/os-release")]:
        toolchain[tool] = run.sh(cmd).strip().splitlines()[0]

    templates: list[SessionTemplate] = []
    for sc in scenarios():
        root = f"{WORK}/{sc.env_id}"
        run.sh(f"mkdir -p {root}")
        for rel, content in sc.files.items():
            run.sh(f"mkdir -p $(dirname {root}/{rel})")
            run.sb.fs.write_text(f"{root}/{rel}", content)
        start = len(run.log)
        for cmd in sc.setup:
            run.sh(cmd, cwd=root)
        blocks = [(cmd, run.sh(cmd, cwd=root, check=False)) for cmd in sc.capture]
        prose = "\n".join(run.sh(cmd, cwd=root, check=False) for cmd in sc.prose)
        files = run.sh("find . -type f -not -path './.git/*' -not -name '*.mbox' | sed 's|^\\./||' | sort",
                       cwd=root).split()
        idents = json.loads(run.sh(f"python3 {WORK}/_tools/idents.py {root}").strip() or "[]")
        on_screen = build_on_screen(blocks, sc.terminal)
        if not any(out.strip() for _, out in blocks):
            raise RuntimeError(f"{sc.env_id}: empty capture")
        variants = before_cursor_variants(prose, sc.env_id)
        pool = distractor_pool_from(on_screen + "\n" + "\n".join(idents), sc.extra_terms, english=english)
        templates.append(SessionTemplate(
            env_id=sc.env_id, domain=sc.domain, app_category=sc.app_category, app_name=sc.app_name,
            window_title=sc.window_title, on_screen_template=on_screen, repo_files=files,
            variable_names=idents, distractor_pool=pool, before_cursor_variants=variants,
            provenance={"sandbox_root": root, "commands": run.log[start:],
                        "capture_sha256": hashlib.sha256(on_screen.encode()).hexdigest()},
        ))
        print(f"  built {sc.env_id:<32} lines={on_screen.count(chr(10)) + 1:<3} files={len(files):<3} "
              f"idents={len(idents):<3} pool={len(pool):<3} bc={len(variants)}", flush=True)
    return templates, toolchain


def ours(d) -> list[Any]:
    items, cursor = [], None
    while True:
        page = d.v2.list(cursor=cursor)
        items.extend(page.items)
        cursor = page.next_cursor
        if not cursor:
            break
    return items


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate Daytona v2 session templates")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    from daytona import Daytona, DaytonaConfig

    d = Daytona(DaytonaConfig(api_key=os.environ["DAYTONA_API_KEY"]))
    pre_total = len(ours(d))
    sb = None
    templates: list[SessionTemplate] = []
    t0 = time.time()
    meta: dict[str, Any] = {}
    try:
        sb = d.v2.create(name=f"phononbench-sessions-{int(t0)}", labels=LABELS)
        meta = {"sandbox_id": sb.id, "image": getattr(sb.image, "name", str(sb.image)), "region": sb.region}
        print(f"sandbox {sb.id} up in {time.time() - t0:.1f}s", flush=True)
        run = Runner(sb)
        templates, toolchain = build_templates(run)
        meta["toolchain"] = toolchain
        meta["exec_calls"] = len(run.log)
    finally:
        if sb is not None:
            d.v2.delete(sb)
            print(f"deleted sandbox {sb.id}", flush=True)
        leftover = None
        for _ in range(60):
            mine = [s for s in ours(d) if (s.labels or {}).get("project") == LABELS["project"]]
            leftover = len(mine)
            if leftover == 0:
                break
            time.sleep(1)
        post_total = len(ours(d))
        print(f"cleanup: ours_leftover={leftover} total_before={pre_total} total_after={post_total}", flush=True)
    if leftover != 0:
        raise SystemExit("orphan sandboxes remain")
    payload = {
        "version": "phonon_bench_v1.daytona_envs.v1",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "generator": "daytona_sessions.py",
        "daytona": {**meta, "sdk": "daytona v2", "cleanup": {"ours_leftover": leftover, "total_before": pre_total,
                                                               "total_after": post_total}},
        "build_seconds": round(time.time() - t0, 1),
        "templates": [dataclasses.asdict(t) for t in templates],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    domains = sorted({t.domain for t in templates})
    print(json.dumps({"templates": len(templates), "domains": domains, "out": args.out,
                      "build_seconds": payload["build_seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
