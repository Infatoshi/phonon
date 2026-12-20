"""Unit tests for Lane D refiner features:
- Optional `Acoustic alternatives:` prompt line & v3 marker gating
- `coherence_guard.py` bullet digit ITN (`8` vs `Eight`) & 5-digit un-hyphenation (`42118`)
- `polish_server.py` screen code entity harvesting (`variable_names`, `repo_files`)
- `polish_server.py` strictly gated Voice Edit Mode on selected text
- `polish_server.py` `read_context_lines` support for `supports_acoustic_alternatives`
"""

from __future__ import annotations

import json
from pathlib import Path

from sidecar import coherence_guard, polish_server, refiner_prompt


def test_refiner_prompt_acoustic_alternatives_line_and_backwards_compat():
    base = refiner_prompt.system_prompt(
        ["cuBLAS", "LFM3"],
        refiner_prompt.MODE_LINES["minimal"],
        screen="Editing pe.mm",
        before="We should check",
    )
    assert base == refiner_prompt.system_prompt(
        ["cuBLAS", "LFM3"],
        refiner_prompt.MODE_LINES["minimal"],
        screen="Editing pe.mm",
        before="We should check",
        alternatives=None,
    )
    assert base == refiner_prompt.system_prompt(
        ["cuBLAS", "LFM3"],
        refiner_prompt.MODE_LINES["minimal"],
        screen="Editing pe.mm",
        before="We should check",
        alternatives=[],
    )
    assert refiner_prompt.ACOUSTIC_ALT_PREFIX not in base

    with_alts = refiner_prompt.system_prompt(
        ["cuBLAS", "LFM3"],
        refiner_prompt.MODE_LINES["minimal"],
        screen="Editing pe.mm",
        before="We should check",
        alternatives=['"koo bloss" (~"cuBLAS")', '"coo blast" (~"cuBLAS")', '"koo bloss" (~"cuBLAS")'],
    )
    lines = with_alts.splitlines()
    assert lines[-2].startswith(refiner_prompt.BEFORE_PREFIX)
    assert lines[-1] == 'Acoustic alternatives: "koo bloss" (~"cuBLAS"), "coo blast" (~"cuBLAS")'


def test_coherence_guard_preserves_bullet_digit_itn():
    # dict_0407 regression: bullet conversion must preserve `8` instead of capitalizing `Eight`.
    raw_asr = "Grocery list: 8 eggs, 2 cups of milk, and 4 apples."
    refined = "Grocery list: eight eggs, two cups of milk, and four apples."
    out, actions = coherence_guard.format_structural_layout(
        refined, surface_style="notes", raw_asr=raw_asr
    )
    assert "list_heading_comma_bullets" in actions
    assert "- 8 eggs" in out, out
    assert "- 2 cups of milk" in out, out
    assert "- 4 apples" in out, out
    assert "- Eight" not in out, out

    # Ordinary pronoun "one of ..." must NOT become "1 of ...".
    prose = "Three things to check: one of the servers, two of the caches, and three of the logs."
    out2, _ = coherence_guard.format_structural_layout(prose, surface_style="notes")
    assert "1 of the" not in out2


def test_coherence_guard_repairs_spurious_five_digit_hyphenation():
    # dict_0506 regression: 5-digit ZIP/order code hyphenated as `421-18` -> `42118`.
    out1, actions1 = coherence_guard.format_structural_layout(
        "My zip code is 421-18.", surface_style="neutral"
    )
    assert out1 == "My zip code is 42118."
    assert "itn_unhyphenate_five_digit" in actions1

    out2, actions2 = coherence_guard.format_structural_layout(
        "Send it to 421-18 tomorrow.",
        surface_style="neutral",
        raw_asr="send it to four two one one eight tomorrow",
    )
    assert out2 == "Send it to 42118 tomorrow."
    assert "itn_unhyphenate_five_digit" in actions2

    # Legitimate hyphenated range/score without code cue or unhyphenated raw digits stays untouched.
    out3, actions3 = coherence_guard.format_structural_layout(
        "The score was 105-98 in overtime.",
        surface_style="neutral",
        raw_asr="the score was 105-98 in overtime",
    )
    assert out3 == "The score was 105-98 in overtime."
    assert "itn_unhyphenate_five_digit" not in actions3


def test_polish_server_harvests_screen_code_entities_and_gates_acoustic_alternatives(tmp_path: Path):
    # Legacy v2c marker (no supports_acoustic_alternatives): never emits Acoustic alternatives line.
    (tmp_path / polish_server.REFINER_MARKER_FILE).write_text(
        json.dumps({"context_lines": ["on_screen", "before_cursor"]}),
        encoding="utf-8",
    )
    legacy_ctx_lines = polish_server.read_context_lines(str(tmp_path))
    assert "acoustic_alternatives" not in legacy_ctx_lines

    ctx = {
        "app_category": "code",
        "screen_text": "Editing pa.metal, pe.mm, and Cargo.toml; checking streamRefineEnabled and asr_terms_map.",
        "asr_alternatives": [{"span": "pair a keet", "alt": "Parakeet", "margin": 0.42}],
        "asr_score": -0.35,
    }
    _, req_legacy, _, _, meta_legacy = polish_server.prepare_refiner_request(
        "check pa metal and pair a keet",
        refiner_prompt.MODE_LINES,
        polish_server.WRITING_MODE_BY_CATEGORY,
        ctx,
        legacy_ctx_lines,
        refiner=True,
    )
    assert req_legacy.alternatives == ()
    assert "pa.metal" in meta_legacy["repo_files"]
    assert "pe.mm" in meta_legacy["repo_files"]
    assert "Cargo.toml" in meta_legacy["repo_files"]
    assert "streamRefineEnabled" in meta_legacy["variable_names"]
    assert "asr_terms_map" in meta_legacy["variable_names"]

    # v3 marker with supports_acoustic_alternatives: true -> emits Acoustic alternatives!
    (tmp_path / polish_server.REFINER_MARKER_FILE).write_text(
        json.dumps(
            {
                "context_lines": ["on_screen", "before_cursor"],
                "supports_acoustic_alternatives": True,
            }
        ),
        encoding="utf-8",
    )
    v3_ctx_lines = polish_server.read_context_lines(str(tmp_path))
    assert "acoustic_alternatives" in v3_ctx_lines

    _, req_v3, _, _, _ = polish_server.prepare_refiner_request(
        "check pa metal and pair a keet",
        refiner_prompt.MODE_LINES,
        polish_server.WRITING_MODE_BY_CATEGORY,
        ctx,
        v3_ctx_lines,
        refiner=True,
    )
    assert req_v3.alternatives, "v3 model must receive formatted acoustic alternatives"
    assert any("Parakeet" in a for a in req_v3.alternatives), req_v3.alternatives


def test_voice_edit_mode_strict_gating_on_selected_text():
    selected = "We should probably schedule a meeting next week to discuss the launch."

    # Clear explicit & implicit edit commands over non-empty selection trigger Voice Edit.
    assert polish_server.detect_voice_edit_command("make this shorter", selected) == "make this shorter"
    assert polish_server.detect_voice_edit_command("turn this into bullet points", selected) == "turn this into bullet points"
    assert polish_server.detect_voice_edit_command("fix the grammar.", selected) == "fix the grammar"
    assert polish_server.detect_voice_edit_command("spell it T-O-N-I", "Tony") == "spell it T-O-N-I"
    assert (
        polish_server.detect_voice_edit_command("edit selection: translate to Spanish", selected)
        == "translate to Spanish"
    )

    # Normal replacement dictation over selected text must NEVER misfire as Voice Edit!
    assert polish_server.detect_voice_edit_command("Tuesday", "Monday") is None
    assert (
        polish_server.detect_voice_edit_command(
            "Let's meet on Thursday afternoon instead.", selected
        )
        is None
    )
    assert (
        polish_server.detect_voice_edit_command(
            "I want to make this shorter than last quarter's report and include all metrics from Q3.",
            selected,
        )
        is None
    )
    # Empty selection never triggers Voice Edit.
    assert polish_server.detect_voice_edit_command("make this shorter", "") is None
