"""Behavioral tests for discourse-filler cleanup and post-dictation coherence guard."""

from __future__ import annotations

from sidecar.coherence_guard import clean_discourse_fillers, evaluate_coherence


class TestDiscourseFillerCleanup:
    def test_strips_unambiguous_filler_like_in_casual_and_prompt_modes(self) -> None:
        cases = [
            (
                "Go have Codex like configure everything for the harness.",
                "prompt",
                "Go have Codex configure everything for the harness.",
            ),
            (
                "Look at everything we changed in the past like few days.",
                "prompt",
                "Look at everything we changed in the past few days.",
            ),
            (
                "Like, looking at the actual gameplay itself to see what broke.",
                "casual",
                "Looking at the actual gameplay itself to see what broke.",
            ),
            (
                "I want the best performing, like, top three clips from each sim.",
                "prompt",
                "I want the best performing, top three clips from each sim.",
            ),
            (
                "And like how we just kept spinning in loops with Opus.",
                "casual",
                "And how we just kept spinning in loops with Opus.",
            ),
        ]
        for text, mode, expected in cases:
            got = clean_discourse_fillers(text, mode=mode)
            assert got == expected, f"mode={mode}: {text!r} -> {got!r} != {expected!r}"

    def test_never_strips_grammatical_like_verb_or_simile(self) -> None:
        must_preserve = [
            "I like pizza and coffee.",
            "We would like to ship this tomorrow.",
            "It works like a charm on Blackwell.",
            "That looks like a memory leak in the kernel.",
            "Something like 150 milliseconds should be enough.",
            "Do you feel like running the benchmark?",
            "They sound like completely different models.",
            "More like 20% faster than before.",
            "Nothing like a clean baseline run.",
            "What is the latency like on Pixel 10a?",
            "She seems like the right owner for this.",
            "Users who like local privacy pick Light v2c.",
        ]
        for text in must_preserve:
            for mode in ("casual", "prompt", "minimal", "formal"):
                got = clean_discourse_fillers(text, mode=mode)
                assert got == text, f"corrupted grammatical 'like' in mode={mode}: {text!r} -> {got!r}"

    def test_minimal_and_formal_modes_preserve_unpunctuated_like(self) -> None:
        # Minimal mode is conservative and should not drop unpunctuated 'like'
        # unless explicitly set off as a parenthetical filler.
        text = "Look at the past like few days."
        assert clean_discourse_fillers(text, mode="minimal") == text


class TestCoherenceGuard:
    def test_flags_short_garbled_homophone_mismatch_with_active_context(self) -> None:
        # Active screen mentions harness / Bedrock / Ergo; ASR output has implausible
        # phonetic near-miss 'harmony' instead of 'harness' in a technical prompt.
        res = evaluate_coherence(
            text="What's actually the best harmony that should run through, though?",
            screen_text="Configure Ergo through the Bedrock harness and check throughput.",
            vocab=["Ergo", "Bedrock", "harness"],
        )
        assert res["suspect"] is True
        assert "harness" in res["suggested_terms"]

        # Novel unseen phonetic near-miss against active screen context (anti-hardcode check):
        # 'colonels' vs 'kernels' when screen discusses CUDA kernels.
        res2 = evaluate_coherence(
            text="Benchmark the fastest colonels on Blackwell today.",
            screen_text="Compiling Triton and CUTLASS kernels for Blackwell sm_120.",
            vocab=["Blackwell", "CUTLASS", "Triton"],
        )
        assert res2["suspect"] is True
        assert "kernels" in res2["suggested_terms"]

        # Novel unseen near-miss: 'parish' vs 'polish' when screen mentions polish pipeline.
        res3 = evaluate_coherence(
            text="Why did the parish latency jump above 500 ms?",
            screen_text="Measured polish latency and stream_commit timings in polish_server.py.",
            vocab=["polish_server.py"],
        )
        assert res3["suspect"] is True
        assert "polish" in res3["suggested_terms"]

    def test_flags_clipped_or_nonsensical_short_openers(self) -> None:
        # Clipped/garbled short utterances with implausible subject+verb collisions
        # or mid-word/missing-subject starts.
        for text in [
            "Harm is happening.",
            "Is happening now.",
            "Are running still.",
        ]:
            res = evaluate_coherence(
                text=text,
                screen_text="Lapis workspace: running benchmark suite on gpu-node-1 GPU 1.",
                vocab=["Lapis", "gpu-node-1"],
            )
            assert res["suspect"] is True, f"expected suspect=True for {text!r}: {res}"

    def test_accepts_normal_short_and_technical_developer_utterances(self) -> None:
        valid = [
            ("Run the tests.", "cargo test failed in data.rs", ["cargo"]),
            ("Ship it.", "PR #42 approved", []),
            ("Looks good to me.", "Diff review ready", []),
            ("Switch back to Light v2c on MacBook.", "Model settings", ["Light", "MacBook"]),
            ("What's the ETA on GPU 1?", "gpu-node-1 GPU 1 running", ["gpu-node-1", "GPU"]),
            ("Check why KernelBench timed out.", "KernelBench suite", ["KernelBench"]),
            ("Everything is happening in parallel.", "Multi-agent runner", []),
            ("That is working cleanly now.", "Build succeeded", []),
        ]
        for text, screen, vocab in valid:
            res = evaluate_coherence(text=text, screen_text=screen, vocab=vocab)
            assert res["suspect"] is False, f"false positive on {text!r}: {res}"
