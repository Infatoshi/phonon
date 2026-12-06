"""Tests for the PhononBench v1 Daytona session templates and context grafting.

Runs against the real Daytona-generated library mirrored at daytona_envs_sample.json
(copied from tetra:/data/phonon/phonon_bench_v1/daytona_envs.json).
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import graft_sessions as gs  # noqa: E402
from graft_sessions import (  # noqa: E402
    INJECT_MARKER, NONSPEECH_DISTRACTORS, SPEECH_DOMAINS, STOPWORDS, classify_join, compact,
    distractor_absent, extract_vocab_positive, graft, load_templates,
)

ENVS = HERE / "daytona_envs_sample.json"
REQUIRED = {
    "env_id": str, "domain": str, "app_category": str, "app_name": str, "window_title": str,
    "on_screen_template": str, "repo_files": list, "variable_names": list,
    "distractor_pool": list, "before_cursor_variants": list,
}

# Synthetic clips. Several deliberately speak terms that sit in template distractor pools
# (TokenBucket, Kafka, pgbouncer, Avery, LaunchDarkly) to stress the absence filter.
TEXTS = {
    "code": [
        ("um so the TokenBucket refill is wrong", "So the TokenBucket refill is wrong, it overwrites _tokens instead of adding."),
        ("rename load_flags to load_flag_file", "Rename load_flags to load_flag_file and keep the lru_cache off."),
        ("we should migrate off LaunchDarkly", "We should migrate off LaunchDarkly to OpenFeature by March."),
        ("fix the borrow in ShardRouter route", "Fix the borrow in ShardRouter::route by returning a clone of the String."),
        ("add a test for applyDiscount with no coupon", "Add a test for applyDiscount with no coupon."),
        ("the merge conflict is in config dot py", "The merge conflict is in config.py, keep max_attempts at 3."),
    ],
    "technical": [
        ("the eval shard needs re packing", "The eval shard needs re-packing, shard-0007 has 384 tokens."),
        ("add an index on tenant id and created at", "Add an index on tenant_id and created_at."),
        ("drain pool three on Envoy", "Drain pool 3 on Envoy and watch the p99 in Grafana."),
        ("bench the ring buffer with crossbeam", "Bench the RingBuffer against crossbeam before we switch."),
    ],
    "ai_prompt": [
        ("write a prompt that summarizes tickets in three bullets", "Write a prompt that summarizes tickets in three bullets."),
        ("make the tool schema require duration minutes", "Make the tool schema require duration_minutes for create_calendar_hold."),
        ("you are a careful code reviewer using GPT style", "You are a careful code reviewer. Flag every N+1 query in the Django ORM."),
    ],
    "work_chat": [
        ("can we put pgbouncer in front of the database", "Can we put pgbouncer in front of the database before Friday?"),
        ("I'm rolling back the deploy now", "I'm rolling back the deploy now, will update in #inc-2291."),
        ("Priya is out today so standup is async", "Priya is out today, so standup is async."),
    ],
    "email": [
        ("hi Avery thanks for the renewal terms", "Hi Avery, thanks for the renewal terms. We'll stay on the one year plan."),
        ("please send the PO by Monday", "Please send the PO by Monday so Rosa can ship."),
        ("following up on the launch checklist", "Following up on the launch checklist for v2.0."),
    ],
    "docs_notes": [
        ("decision we will use Kafka with seven day retention", "Decision: we will use Kafka with seven day retention."),
        ("action item for Marco write the drift proposal", "Action item for Marco: write the config drift proposal."),
        ("rotate the signing keys every quarter", "Rotate the signing keys every quarter using HashiCorp Vault."),
    ],
    "long_form": [
        ("alerts are a contract with the on call engineer", "Alerts are a contract with the on-call engineer."),
        ("offline first apps need conflict resolution", "Offline-first apps need conflict resolution, and CRDTs help."),
    ],
    "personal_messaging": [
        ("are we still hiking on Saturday", "Are we still hiking on Saturday?"),
        ("I can help you move the couch at ten", "I can help you move the couch at ten, Rafa."),
    ],
    "medical": [
        ("convert point two five milligrams to micrograms", "Convert 0.25 mg to mcg in the dosecalc tests."),
        ("add eGFR and HbA1c to the glossary", "Add eGFR and HbA1c to the glossary with definitions."),
    ],
}


def make_clips() -> list[dict]:
    clips = []
    tiers = ["easy", "medium", "hard"]
    i = 0
    for domain, pairs in TEXTS.items():
        for spoken, intended in pairs:
            for tier in tiers:
                clips.append({"clip_id": f"{domain}-{i:03d}-{tier}", "tier": tier, "domain": domain,
                              "spoken_text": spoken, "intended_text": intended})
            i += 1
    for j in range(6):
        clips.append({"clip_id": f"nonspeech-{j:02d}", "tier": "hard", "domain": "nonspeech",
                      "spoken_text": "", "intended_text": "", "is_nonspeech": True})
    clips.append({"clip_id": "nonspeech-easy", "tier": "easy", "domain": "nonspeech",
                  "spoken_text": "", "intended_text": "", "is_nonspeech": True})
    # curate_clips.py-style rows: `id` key and domains outside the core nine.
    for k, (dom, txt) in enumerate([
        ("medical_clinical", "Start metoprolol 25 mg twice daily and recheck the QTc."),
        ("technical_lecture", "Backpropagation computes gradients with the chain rule."),
        ("meeting", "Let's revisit the Q3 roadmap with Jordan next week."),
        ("audiobook", "The lighthouse keeper climbed the stairs at dusk."),
    ]):
        clips.append({"id": f"curated-{k}", "tier": "hard", "domain": dom, "spoken_text": txt.lower(),
                      "intended_text": txt, "is_nonspeech": False})
    return clips


@pytest.fixture(scope="module")
def envs() -> dict:
    return json.loads(ENVS.read_text())


@pytest.fixture(scope="module")
def templates() -> list[dict]:
    return load_templates(ENVS)


@pytest.fixture(scope="module")
def manifest(templates) -> list[dict]:
    return graft(make_clips(), templates, seed=1337)


def _speech(manifest, tiers=("medium", "hard")):
    return [m for m in manifest if m["tier"] in tiers and not gs.is_nonspeech(m)]


def _cid(m):
    return m.get("clip_id") or m["id"]


# --------------------------------------------------------------- envs schema
def test_envs_schema_complete(envs):
    ts = envs["templates"]
    assert len(ts) >= 24
    assert len({t["env_id"] for t in ts}) == len(ts)
    assert set(SPEECH_DOMAINS) <= {t["domain"] for t in ts}
    for t in ts:
        for key, typ in REQUIRED.items():
            assert isinstance(t[key], typ), (t["env_id"], key)
            # Chat/email/prose windows legitimately expose no code identifiers.
            if key != "variable_names" or t["domain"] in ("code", "technical"):
                assert t[key], (t["env_id"], key)
        assert t["on_screen_template"].count(INJECT_MARKER) == 1, t["env_id"]
        assert len(t["distractor_pool"]) >= 10, t["env_id"]
        kinds = Counter(v["kind"] for v in t["before_cursor_variants"])
        assert kinds["mid"] >= 2 and kinds["end"] >= 2, t["env_id"]
        for v in t["before_cursor_variants"]:
            assert gs.before_cursor_kind(v["text"]) == v["kind"], v


def test_envs_generated_in_real_daytona_sandbox(envs):
    day = envs["daytona"]
    assert day["sandbox_id"].startswith("sbx_")
    assert day["cleanup"]["ours_leftover"] == 0
    for tool in ("git", "python", "pytest", "node", "rustc"):
        assert day["toolchain"][tool]
    for t in envs["templates"]:
        cmds = t["provenance"]["commands"]
        assert cmds and all(c["cmd"] for c in cmds), t["env_id"]


def test_envs_contain_real_tool_output(envs):
    screens = {t["env_id"]: t["on_screen_template"] for t in envs["templates"]}
    assert "error[E0499]" in screens["code_rust_borrowck_router"]
    assert "RateLimitExceeded" in screens["code_py_ratelimiter_pytest"] and "FAILURES" in screens["code_py_ratelimiter_pytest"]
    assert "TypeError" in screens["code_node_invoice_typeerror"]
    assert "<<<<<<< HEAD" in screens["code_git_merge_conflict"]
    assert "SEARCH events USING INDEX" in screens["tech_sqlite_query_plan"]
    assert "Inbox >" in screens["email_reply_chain_contract"]


# --------------------------------------------------------- distractor overlap
def test_distractor_absent_checks():
    assert not distractor_absent("TokenBucket", ["the tokenbucket refill"])          # raw, case-insensitive
    assert not distractor_absent("Data Loader", ["fix the dataloader"])              # compact alnum
    assert not distractor_absent("redis-cell", ["use the redis cache"])              # word check
    assert not distractor_absent("k8s", ["deploy to K-8s"])                          # compact across punctuation
    assert distractor_absent("Debezium", ["we will use Kafka"])


@pytest.mark.parametrize("seed", [1337, 7, 2026])
def test_zero_overlap_distractors_vs_clip_text(templates, seed):
    for m in graft(make_clips(), templates, seed=seed):
        ctx = m["session_context"]
        texts = [m["spoken_text"], m["intended_text"]]
        words = set().union(*(gs.word_set(t) for t in texts))
        for d in ctx["vocab_distractors"]:
            for t in texts:
                assert d.lower() not in t.lower(), (_cid(m), d)
                assert compact(d) not in compact(t), (_cid(m), d)
            assert not ({w.lower() for w in re.findall(r"[A-Za-z0-9]+", d)} & words), (_cid(m), d)
        assert len({compact(d) for d in ctx["vocab_distractors"]}) == len(ctx["vocab_distractors"])
        env_ids = {compact(t["env_id"]) for t in templates}
        assert not any(compact(d) in env_ids for d in ctx["vocab_distractors"])


def test_distractor_counts(manifest):
    for m in _speech(manifest):
        n = len(m["session_context"]["vocab_distractors"])
        assert 8 <= n <= 18, (_cid(m), n)


def test_distractors_are_same_domain_when_possible(manifest, templates):
    by_domain: dict[str, set] = {}
    for t in templates:
        by_domain.setdefault(t["domain"], set()).update(t["distractor_pool"])
    for m in _speech(manifest):
        ctx = m["session_context"]
        same = sum(d in by_domain[ctx["template_domain"]] for d in ctx["vocab_distractors"])
        assert same >= 0.75 * len(ctx["vocab_distractors"]), _cid(m)


# ---------------------------------------------------------------- positives
def test_vocab_positive_genuine_and_injected(manifest):
    seen_any = False
    for m in _speech(manifest):
        ctx = m["session_context"]
        assert 0 <= len(ctx["vocab_positive"]) <= 5
        for p in ctx["vocab_positive"]:
            seen_any = True
            assert re.search(r"(?<![A-Za-z0-9])" + re.escape(p) + r"(?![A-Za-z0-9])", m["intended_text"]), p
            assert p.lower() not in STOPWORDS
            assert p in ctx["on_screen"]
        assert INJECT_MARKER not in ctx["on_screen"]
    assert seen_any


def test_extract_vocab_positive_examples():
    got = extract_vocab_positive("So the TokenBucket refill is wrong, it overwrites _tokens instead of adding.", 5)
    assert "TokenBucket" in got and "_tokens" in got and "So" not in got
    assert extract_vocab_positive("Are we still hiking on Saturday?", 5) == []
    assert extract_vocab_positive("Add eGFR and HbA1c to the glossary.", 5) == ["eGFR", "HbA1c"]
    assert extract_vocab_positive("Hi Avery, thanks.", 0) == []
    got = extract_vocab_positive("Drain pool 3 on Envoy and watch the p99 in Grafana.", 5)
    assert got == ["Envoy", "p99", "Grafana"]


def test_identifier_positives_join_variable_names(manifest):
    hits = [m for m in _speech(manifest) if "load_flag_file" in m["session_context"]["vocab_positive"]]
    assert hits and all("load_flag_file" in m["session_context"]["variable_names"] for m in hits)
    files = [m for m in _speech(manifest) if "config.py" in m["session_context"]["vocab_positive"]]
    assert files and all("config.py" in m["session_context"]["repo_files"] for m in files)


# ------------------------------------------------------------ determinism
def test_deterministic_given_seed(templates):
    a = json.dumps(graft(make_clips(), templates, seed=1337), sort_keys=True)
    b = json.dumps(graft(make_clips(), templates, seed=1337), sort_keys=True)
    assert a == b


def test_order_independent(templates):
    clips = make_clips()
    shuffled = clips[:]
    random.Random(0).shuffle(shuffled)
    a = {_cid(m): m for m in graft(clips, templates, 1337)}
    b = {_cid(m): m for m in graft(shuffled, templates, 1337)}
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_seed_changes_output(templates):
    a = json.dumps(graft(make_clips(), templates, seed=1337), sort_keys=True)
    b = json.dumps(graft(make_clips(), templates, seed=1338), sort_keys=True)
    assert a != b


def test_cli_roundtrip(tmp_path):
    raw = tmp_path / "raw_clips.jsonl"
    raw.write_text("".join(json.dumps(c) + "\n" for c in make_clips()))
    out1, out2 = tmp_path / "m1.jsonl", tmp_path / "m2.jsonl"
    for out in (out1, out2):
        assert gs.main(["--raw-clips", str(raw), "--daytona-envs", str(ENVS), "--out", str(out)]) == 0
    assert out1.read_bytes() == out2.read_bytes()
    rows = [json.loads(l) for l in out1.read_text().splitlines()]
    assert len(rows) == len(make_clips()) and all("session_context" in r for r in rows)


# ------------------------------------------------------------ tier behavior
def test_easy_tier_blank(manifest):
    easy = [m for m in manifest if m["tier"] == "easy"]
    assert easy
    for m in easy:
        assert m["session_context"] == gs.blank_context()


def test_hard_nonspeech_traps(manifest):
    traps = [m for m in manifest if m["tier"] == "hard" and m["domain"] == "nonspeech"]
    assert len(traps) == 6
    for m in traps:
        ctx = m["session_context"]
        assert ctx["trap"] is True
        assert len(ctx["vocab_distractors"]) == NONSPEECH_DISTRACTORS
        assert ctx["vocab_positive"] == [] and ctx["before_cursor"] == ""
        assert len(ctx["on_screen"].splitlines()) >= 8
        assert INJECT_MARKER not in ctx["on_screen"]


def test_domain_matching(manifest):
    for m in _speech(manifest):
        assert m["session_context"]["template_domain"] == gs.DOMAIN_TEMPLATE_MAP[m["domain"]][0]
    curated = {m["id"]: m["session_context"]["template_domain"] for m in manifest if m.get("id")}
    assert curated == {"curated-0": "medical", "curated-1": "technical", "curated-2": "work_chat",
                       "curated-3": "long_form"}


def test_contexts_load_in_peer_schema(manifest):
    """Every grafted context must parse with schema.SessionContext (loaded by path so the
    package __init__ and its scorer deps are not required)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("pb1_schema", HERE / "schema.py")
    if spec is None or not (HERE / "schema.py").exists():
        pytest.skip("schema.py not present")
    schema = importlib.util.module_from_spec(spec)
    sys.modules["pb1_schema"] = schema
    spec.loader.exec_module(schema)
    for m in manifest:
        sc = schema.SessionContext.from_dict(m["session_context"])
        assert sc.expected_join_case in schema.VALID_JOIN_CASES
        assert sc.daytona_env_id == m["session_context"]["env_id"]


# ------------------------------------------------------------ before_cursor
def test_before_cursor_rate_and_split(manifest):
    elig = _speech(manifest)
    with_bc = [m for m in elig if m["session_context"]["before_cursor"]]
    assert len(with_bc) == round(0.45 * len(elig))
    kinds = Counter(m["session_context"]["before_cursor_kind"] for m in with_bc)
    assert abs(kinds["mid"] - kinds["end"]) <= 1
    for m in with_bc:
        ctx = m["session_context"]
        assert gs.before_cursor_kind(ctx["before_cursor"]) == ctx["before_cursor_kind"]
        assert ctx["expected_join_case"] == classify_join(ctx["before_cursor"], m["intended_text"], ctx["vocab_positive"])
        assert ctx["expected_join_case"] in ("lower", "upper", "any")
    for m in elig:
        if not m["session_context"]["before_cursor"]:
            assert m["session_context"]["expected_join_case"] == ""


@pytest.mark.parametrize("before,intended,known,want", [
    ("Rolling back the deploy now.", "Can you watch the dashboard?", (), "upper"),
    ("Are we still on for Saturday?", "Sounds good to me.", (), "upper"),
    ("Pool drained!", "npm audit is clean.", (), "any"),
    ("Thanks for the update.", "iPhone builds are green.", (), "any"),
    ("We should drain pool 3 and", "Watch the p99 for five minutes.", (), "lower"),
    ("Thanks Rosa,", "Please split the shipment.", (), "lower"),
    ("Can you check whether", "I pushed the fix.", (), "any"),
    ("Can you check whether", "I'm on call this week.", (), "any"),
    ("Next we move the config to", "AWS Parameter Store.", (), "any"),
    ("Ping", "Avery about the renewal.", ("Avery",), "any"),
    ("I talked to", "Marco and then Marco agreed.", (), "any"),
    ("The migration guide waits on", "the final API names.", (), "lower"),
    ("Status:", "Blocked on credentials.", (), "lower"),
])
def test_classify_join(before, intended, known, want):
    assert classify_join(before, intended, known) == want
