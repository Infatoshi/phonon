"""Unit and behavioral tests for orthogonal style control, cursor-join precedence,
semantic fidelity guarding, and deterministic structural layout."""

from __future__ import annotations

from sidecar.coherence_guard import (
    apply_orthogonal_style_and_fidelity,
    check_semantic_fidelity,
    enforce_cursor_join_casing,
    format_structural_layout,
    restore_preserved_discourse_and_units,
)
from sidecar.refiner_prompt import StylePlan, plan_orthogonal_style


class TestOrthogonalStylePlan:
    def test_decouples_semantic_decoding_from_surface_layout(self) -> None:
        email_plan = plan_orthogonal_style("email")
        assert email_plan.decode_mode == "minimal"
        assert email_plan.surface_style == "email"
        assert email_plan.allow_email_layout is True

        chat_plan = plan_orthogonal_style("messaging")
        assert chat_plan.decode_mode == "minimal"
        assert chat_plan.surface_style == "chat"
        assert chat_plan.allow_email_layout is False
        assert chat_plan.allow_list_layout is False

        work_chat = plan_orthogonal_style("work_chat")
        assert work_chat.decode_mode == "minimal"
        assert work_chat.surface_style == "chat"

        notes_plan = plan_orthogonal_style("notes")
        assert notes_plan.decode_mode == "minimal"
        assert notes_plan.surface_style == "notes"
        assert notes_plan.allow_list_layout is True

        prompt_min = plan_orthogonal_style("terminal", use_prompt_decode=False)
        assert prompt_min.decode_mode == "minimal"
        assert prompt_min.surface_style == "prompt"

        prompt_dec = plan_orthogonal_style("ide", use_prompt_decode=True)
        assert prompt_dec.decode_mode == "prompt"
        assert prompt_dec.surface_style == "prompt"
        assert prompt_dec.strip_ungrounded_code_markup is True


class TestCursorJoinCasingPrecedence:
    def test_mid_sentence_continuation_lowercases_ordinary_words(self) -> None:
        assert (
            enforce_cursor_join_casing("A few things on the service.", "We need to check")
            == "a few things on the service."
        )
        assert (
            enforce_cursor_join_casing("Please verify the config,", "After lunch,")
            == "please verify the config,"
        )

    def test_mid_sentence_preserves_i_acronyms_proper_nouns_and_vocab(self) -> None:
        assert enforce_cursor_join_casing("I'm ready now.", "and then") == "I'm ready now."
        assert enforce_cursor_join_casing("I think so.", "because") == "I think so."
        assert enforce_cursor_join_casing("API keys expired.", "when the") == "API keys expired."
        assert enforce_cursor_join_casing("GitHub Actions failed.", "after") == "GitHub Actions failed."
        assert enforce_cursor_join_casing("Monday works best.", "thinking") == "Monday works best."
        assert (
            enforce_cursor_join_casing("Stripe webhooks timed out.", "noticed that", vocab=["Stripe"])
            == "Stripe webhooks timed out."
        )
        assert (
            enforce_cursor_join_casing(
                "Lakeshore sent the quote.",
                "heard that",
                on_screen="Waiting on revised quote from Lakeshore today.",
            )
            == "Lakeshore sent the quote."
        )

    def test_sentence_boundary_restores_uppercase_over_casual_lowercasing(self) -> None:
        assert (
            enforce_cursor_join_casing("thanks for watching the cat.", "My car is in the shop.")
            == "Thanks for watching the cat."
        )
        assert (
            enforce_cursor_join_casing("pushing the fix now.", "Looks clean?\n")
            == "Pushing the fix now."
        )
        assert (
            enforce_cursor_join_casing('"so we should ship it."', "Done.")
            == '"So we should ship it."'
        )

    def test_sentence_boundary_preserves_lowercase_technical_identifiers(self) -> None:
        assert enforce_cursor_join_casing("cuBLAS ran faster.", "Done.") == "cuBLAS ran faster."
        assert enforce_cursor_join_casing("iPhone battery dropped.", "Checked.") == "iPhone battery dropped."
        assert enforce_cursor_join_casing("billing.ts has a bug.", "Found it.") == "billing.ts has a bug."
        assert (
            enforce_cursor_join_casing("slog logs JSON lines.", "Updated.", vocab=["slog"])
            == "slog logs JSON lines."
        )


class TestSemanticFidelityGuard:
    def test_catches_truncation_and_unexcused_clause_drop(self) -> None:
        trunc = check_semantic_fidelity(
            "Okay, now watch the magazine.",
            "Watch the magazine.",
            mode="minimal",
        )
        assert trunc["passed"] is False
        assert "truncation_drop" in trunc["reasons"]
        assert trunc["recommended_action"] == "revert_raw"

        clause = check_semantic_fidelity(
            "PyTorch does matmul with at. How long does, and obviously gives the same answer. How long does that take to run?",
            "PyTorch does matmul with @. How long does that take to run?",
            mode="minimal",
        )
        assert clause["passed"] is False
        assert "unexcused_clause_drop" in clause["reasons"]
        assert clause["recommended_action"] == "revert_raw"

    def test_catches_contraction_expansion_in_formal_mode(self) -> None:
        res = check_semantic_fidelity(
            "I'm going to be out this afternoon and I'll check messages tonight if anything's urgent.",
            "I am going to be out this afternoon and I will check messages tonight if anything is urgent.",
            mode="formal",
        )
        assert res["passed"] is False
        assert "contraction_expansion" in res["reasons"]
        assert res["metrics"]["contraction_expansions"] >= 3
        assert res["recommended_action"] == "fallback_minimal"

    def test_catches_destructive_morphology_and_unit_drops(self) -> None:
        morph = check_semantic_fidelity(
            "Add a nullable archived timestamp and named scope.",
            "Add a nullable archive timestamp and name scope.",
            mode="minimal",
        )
        assert morph["passed"] is False
        assert "morphology_mutation" in morph["reasons"]

        unit = check_semantic_fidelity(
            "Set the rate limit to 10 requests a minute, make that 5 per IP.",
            "Set the rate limit to 5 per IP.",
            mode="minimal",
        )
        assert unit["passed"] is False
        assert "dropped_measure_unit" in unit["reasons"]

    def test_catches_over_deleted_negated_self_correction(self) -> None:
        res = check_semantic_fidelity(
            "Update the model so the default scope hides archived rows. Actually no, don't use a default scope. Add a named scope called active instead.",
            "Update the model so the named scope called active instead.",
            mode="minimal",
        )
        assert res["passed"] is False
        assert "over_deleted_self_correction" in res["reasons"]

    def test_catches_ungrounded_backticks_and_unbalanced_markup(self) -> None:
        res = check_semantic_fidelity(
            "Configure aliases so at slash points to the src folder.",
            "Configure aliases so `/points to the `src` folder.",
            mode="prompt",
        )
        assert res["passed"] is False
        assert "unbalanced_backtick" in res["reasons"]
        assert res["recommended_action"] == "fallback_minimal"

    def test_accepts_legitimate_self_correction_and_vocab_fixes(self) -> None:
        ok_sc = check_semantic_fidelity(
            "Upgrade the project to node 20, sorry, node 22, and update the Docker file.",
            "Upgrade the project to Node 22, and update the Dockerfile.",
            mode="minimal",
            vocab=["Node", "Dockerfile"],
        )
        assert ok_sc["passed"] is True
        assert ok_sc["recommended_action"] == "accept"

        ok_ctx = check_semantic_fidelity(
            "Set up a new Vyte project with React and TypeScript.",
            "Set up a new Vite project with React and TypeScript.",
            mode="minimal",
            vocab=["Vite", "React", "TypeScript"],
        )
        assert ok_ctx["passed"] is True

        # Spoken phone/currency ITN compression must NEVER trigger false truncation/clause drop.
        ok_itn = check_semantic_fidelity(
            "Her number is three one two five five five zero one four seven for six hundred and fifteen dollars.",
            "Her number is 312-555-0147 for $615.",
            mode="minimal",
        )
        assert ok_itn["passed"] is True

        # Numeric self-correction ("20, no 25") and prefix stutters ("bam, you know, bamboo") must pass.
        ok_num_sc = check_semantic_fidelity(
            "Bump the pool size from 10 to 20, no 25 and rerun tests.",
            "Bump the pool size from 10 to 25 and rerun tests.",
            mode="minimal",
        )
        assert ok_num_sc["passed"] is True

        ok_stut = check_semantic_fidelity(
            "Well, what about baskets, you know, made out of bam, you know, bamboo from the from the river?",
            "What about baskets made out of bamboo from the river?",
            mode="minimal",
        )
        assert ok_stut["passed"] is True


class TestSurgicalRestorationAndStructuralLayout:
    def test_restores_overstripped_sentence_boundary_connectives_only(self) -> None:
        raw = "We hit the cap. So we might go too far. And then we need an if check."
        ref = "We hit the cap. We might go too far. We need an if check."
        out, actions = restore_preserved_discourse_and_units(raw, ref)
        assert out == "We hit the cap. So we might go too far. And then we need an if check."
        assert len(actions) == 2

        # Never restore stutters ("So so ...").
        raw_stut = "So so we should wait."
        ref_stut = "So we should wait."
        out_stut, actions_stut = restore_preserved_discourse_and_units(raw_stut, ref_stut)
        assert out_stut == ref_stut
        assert actions_stut == []

    def test_restores_dropped_measure_unit_in_numeric_self_correction(self) -> None:
        raw = "Set the throttle to 20 requests a minute, make that 8 per client."
        ref = "Set the throttle to 8 per client."
        out, actions = restore_preserved_discourse_and_units(raw, ref)
        assert out == "Set the throttle to 8 requests a minute per client."
        assert any(a.startswith("restored_unit:") for a in actions)

    def test_unwraps_ungrounded_prompt_backticks_and_snake_case(self) -> None:
        raw = "Reads from ENV VARS and pool size defaults to 10 using slog."
        ref = "Reads from `ENV_VARS` and `POOL_SIZE` defaults to 10 using `slog`."
        out, _ = restore_preserved_discourse_and_units(raw, ref)
        assert out == "Reads from ENV VARS and pool size defaults to 10 using slog."

    def test_formats_email_greetings_and_signoffs_orthogonally(self) -> None:
        text = (
            "Hi, Owen. So the export feature is slipping by a week because of large files. "
            "I'll keep you posted as we get closer. Thanks, Greg."
        )
        out, actions = format_structural_layout(text, surface_style="email")
        assert out == (
            "Hi Owen,\n\n"
            "So the export feature is slipping by a week because of large files. "
            "I'll keep you posted as we get closer.\n\n"
            "Thanks,\nGreg"
        )
        assert "email_named_greeting" in actions
        assert "email_named_signoff" in actions

        # Never splits chat messages into email paragraphs.
        chat_out, chat_actions = format_structural_layout(
            "Hey, quick update on the deployment. Should be live in 10 minutes.",
            surface_style="chat",
        )
        assert "\n\n" not in chat_out
        assert chat_actions == []

    def test_formats_cued_spoken_lists_without_false_bullets_on_prose(self) -> None:
        notes_list = (
            "Packing list for camping: wool socks, a headlamp, board games, "
            "and bug spray, even though it might be cold."
        )
        out, actions = format_structural_layout(notes_list, surface_style="notes")
        assert out == (
            "Packing list for camping:\n"
            "- Wool socks\n"
            "- A headlamp\n"
            "- Board games\n"
            "- Bug spray, even though it might be cold"
        )
        assert "list_heading_comma_bullets" in actions

        # Ordinary inline prose with 3 nouns must NEVER be turned into bullets!
        prose = (
            "Anyone on the block can drop off leaves, coffee grounds, and vegetable scraps "
            "by the back gate this weekend."
        )
        prose_out, prose_actions = format_structural_layout(prose, surface_style="notes")
        assert prose_out == prose
        assert prose_actions == []

    def test_general_itn_url_slash_and_ampm(self) -> None:
        text = "Landing page is docs.example.io slash setup and kickoff is at 9 a.m. Pacific."
        out, actions = format_structural_layout(text, surface_style="neutral")
        assert out == "Landing page is docs.example.io/setup and kickoff is at 9 AM Pacific."
        assert "itn_url_slash" in actions
        assert "itn_ampm" in actions

        # Punctuation-followed p.m., honorifics, and US phone numbers normalize cleanly while dot-times stay untouched.
        text2 = "Call missus Alvarez at 415-555-0192 before 6:30 p.m., or check 5.52 a.m. logs."
        out2, _ = format_structural_layout(text2, surface_style="neutral")
        assert out2 == "Call Mrs. Alvarez at (415) 555-0192 before 6:30 PM, or check 5.52 a.m. logs."

    def test_round2_bullet_final_and_stripping_mid_doc_action_items_and_aborted_infinitive(self) -> None:
        # Final bullet strips sentence-initial "And " cleanly.
        agenda = (
            "Agenda for the sync. Review backlog. Check alerts. "
            "Verify release notes. And discuss budget."
        )
        out, actions = format_structural_layout(agenda, surface_style="notes")
        assert "- Discuss budget" in out
        assert "- And discuss" not in out
        assert "list_heading_sentence_bullets" in actions

        # Mid-document "Action items." heading is found non-greedily.
        doc = (
            "Summary of Q2 review. Spend was on target. "
            "Action items. Alex pulls usage metrics by Friday. "
            "I draft the memo, and we meet on Tuesday at 2 p.m. to finalize."
        )
        doc_out, doc_actions = format_structural_layout(doc, surface_style="notes")
        assert "Action items:\n- Alex pulls usage metrics by Friday\n- I draft the memo\n- We meet on Tuesday at 2 PM to finalize" in doc_out
        assert "list_heading_sentence_bullets" in doc_actions

        # Counted colon list renders numbered steps cleanly.
        counted = "Give me three ways to test this: one unit test, one smoke test, and one load test."
        cnt_out, cnt_actions = format_structural_layout(counted, surface_style="prompt")
        assert cnt_out == (
            "Give me three ways to test this:\n"
            "1. One unit test\n"
            "2. One smoke test\n"
            "3. One load test"
        )
        assert "counted_colon_numbered_list" in cnt_actions

        # Aborted comma-bound infinitive false start collapses cleanly.
        raw_ab = "Hey, for the party, I was going to. What if we order pizza?"
        ab_out, ab_actions = restore_preserved_discourse_and_units(raw_ab, raw_ab)
        assert ab_out == "Hey, for the party, what if we order pizza?"
        assert "cleaned_aborted_infinitive" in ab_actions

        # Function word ("The") appearing capitalized after a colon on screen is NOT treated as a proper noun.
        raw_fn = "Recap of the call. So the team aligned on launch."
        ref_fn = "Recap of the call. The team aligned on launch."
        fn_out, _ = restore_preserved_discourse_and_units(
            raw_fn, ref_fn, on_screen="Section: The main dashboard"
        )
        assert fn_out == "Recap of the call. So the team aligned on launch."

    def test_end_to_end_pipeline_fallback_and_cursor_precedence(self) -> None:
        raw = "Okay, so a few items on the service. Push it live now."
        bad_prompt = "A few items on the `service`. Push it live now."
        min_out = "okay, so a few items on the service. Push it live now."
        plan = StylePlan(decode_mode="prompt", surface_style="prompt", allow_list_layout=True)

        final, diag = apply_orthogonal_style_and_fidelity(
            raw,
            bad_prompt,
            style_plan=plan,
            before_cursor="Inspect the worker that drains",
            minimal_fallback=min_out,
        )
        assert final == "a few items on the service. Push it live now."
        assert "`" not in final
        assert diag["repairs"] == ["unwrapped_backtick:service"]

    def test_partial_measure_unit_tail_drop_pbv1_medium_072(self) -> None:
        raw = (
            "Set the rate limit on the login route to 10 requests a minute, "
            "make that 5 per IP, and return a 429 when they hit it."
        )
        # Refiner kept "requests" while dropping "a minute" — T1+T2 composition case.
        partial_ref = (
            "Set the rate limit on the login route to 5 requests per IP, "
            "and return a 429 when they hit it."
        )
        fid = check_semantic_fidelity(raw, partial_ref, mode="minimal")
        assert fid["passed"] is False
        assert "dropped_measure_unit" in fid["reasons"]

        final, diag = apply_orthogonal_style_and_fidelity(
            raw,
            partial_ref,
            style_plan=plan_orthogonal_style("terminal"),
        )
        assert final == (
            "Set the rate limit on the login route to 5 requests a minute per IP, "
            "and return a 429 when they hit it."
        )
        assert "restored_unit:5 requests a minute" in diag["repairs"]

        # Synonymous "per minute" already preserves the time unit tail — must not duplicate.
        syn_ref = (
            "Set the rate limit on the login route to 5 requests per minute per IP, "
            "and return a 429 when they hit it."
        )
        syn_final, syn_diag = apply_orthogonal_style_and_fidelity(raw, syn_ref, style_plan=plan_orthogonal_style("terminal"))
        assert syn_final == syn_ref
        assert not any(r.startswith("restored_unit:") for r in syn_diag["repairs"])
