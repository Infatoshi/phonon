"""Unit tests for sidecar.asr_uncertainty (acoustic uncertainty & phonetic entity grounding)."""

from __future__ import annotations

from dataclasses import dataclass

from sidecar import asr_uncertainty as au


@dataclass
class _FakeAlignedToken:
    id: int
    text: str
    start: float
    duration: float
    confidence: float


@dataclass
class _FakeSentence:
    tokens: list[_FakeAlignedToken]


@dataclass
class _FakeAlignedResult:
    sentences: list[_FakeSentence]


@dataclass
class _FakeNemoHyp:
    text: str
    score: float
    y_sequence: list[int] | None = None
    token_confidence: list[float] | None = None
    word_confidence: list[float] | None = None


class TestAcousticUncertaintyExtraction:
    def test_extracts_uncertainty_from_mlx_aligned_result(self) -> None:
        result = _FakeAlignedResult(
            sentences=[
                _FakeSentence(
                    tokens=[
                        _FakeAlignedToken(1, "Use", 0.0, 0.2, 0.96),
                        _FakeAlignedToken(2, " koo", 0.2, 0.2, 0.42),
                        _FakeAlignedToken(3, "blas", 0.4, 0.2, 0.38),
                        _FakeAlignedToken(4, " kernels.", 0.6, 0.3, 0.94),
                    ]
                )
            ]
        )
        toks = au.tokens_from_mlx_result(result)
        unc = au.extract_asr_uncertainty("Use kooblas kernels.", tokens=toks, utterance_score=-1.2)
        assert len(unc.words) == 3
        assert unc.words[0].acoustic_confidence == 0.96
        assert unc.words[1].core == "kooblas"
        assert unc.words[1].acoustic_confidence == 0.38
        assert unc.words[1].is_oov is True
        assert "low_acoustic_conf" in unc.words[1].reasons
        assert "oov" in unc.words[1].reasons
        assert 1 in unc.low_confidence_indices
        assert 0 not in unc.low_confidence_indices
        assert unc.score_per_word == -0.4

    def test_extracts_uncertainty_from_metal_pa_rows(self) -> None:
        vocab = ["<unk>", "\u2581run", "\u2581py", "dan", "tic", "\u2581now"]
        rows = [
            (1, 1, 0, 0.95),
            (2, 1, 3, 0.80),
            (3, 1, 5, 0.41),
            (4, 1, 7, 0.62),
            (5, 1, 10, 0.97),
        ]
        toks = au.tokens_from_pa_rows(rows, vocab)
        unc = au.extract_asr_uncertainty("run pydantic now", tokens=toks)
        assert len(unc.words) == 3
        assert unc.words[1].acoustic_confidence == 0.41
        assert 1 in unc.low_confidence_indices

    def test_extracts_uncertainty_from_nemo_hypothesis(self) -> None:
        hyp = _FakeNemoHyp(
            text="Check the Kneron chip.",
            score=-2.4,
            word_confidence=[0.95, 0.98, 0.44, 0.92],
        )
        toks = au.tokens_from_nemo_hypothesis(hyp)
        unc = au.extract_asr_uncertainty(hyp.text, tokens=toks, utterance_score=hyp.score)
        assert len(unc.words) == 4
        assert unc.words[2].acoustic_confidence == 0.44
        assert 2 in unc.low_confidence_indices

    def test_acoustic_agnostic_oov_stutter_and_bound_split_detection(self) -> None:
        unc = au.extract_asr_uncertainty(
            "We need Indepe Independent review to morrow on Kneron."
        )
        assert unc.stutter_prefix_indices == (2,)
        assert len(unc.compound_split_spans) == 1
        assert unc.compound_split_spans[0][2] == "tomorrow"
        oov_cores = [w.core for w in unc.words if w.is_oov]
        assert "Indepe" in oov_cores
        assert "Kneron" in oov_cores
        assert "Independent" not in oov_cores
        assert "review" not in oov_cores

    def test_regular_english_inflections_and_contractions_are_not_oov(self) -> None:
        for word in (
            "to", "on", "I'll", "don't", "they're", "we've", "markets", "tests",
            "asked", "lines", "preferences", "coordinate", "unadapted", "running",
            "studied", "leaves", "happily",
        ):
            assert au.is_known_english_word(word) is True, f"falsely marked OOV: {word!r}"


class TestPhoneticRecovery:
    def test_recovers_novel_unseen_oov_and_proper_noun_phonetic_near_misses(self) -> None:
        # Novel unseen technical/medical/name examples (anti-hardcode validation).
        cases = [
            (
                "Ask Doctor Verbeke about amoxacillin dosing.",
                ["Verbeke", "amoxicillin"],
                "Ask Dr. Verbeke about amoxicillin dosing.",
            ),
            (
                "Ping Lukas about the Kubernetees cluster.",
                ["Lukas", "Kubernetes"],
                "Ping Lukas about the Kubernetes cluster.",
            ),
            (
                "Schedule with Cristopher and Ekaterina next week.",
                ["Kristopher", "Yekaterina"],
                "Schedule with Kristopher and Yekaterina next week.",
            ),
            (
                "Talk to missus Kowalsky about the Halvorsen invoice.",
                ["Mrs", "Kowalski", "Halverson"],
                "Talk to Mrs. Kowalski about the Halverson invoice.",
            ),
            (
                "Check Pung Yong Yoon on the Valero report.",
                ["Poong", "Young", "Yoon"],
                "Check Poong Young Yoon on the Valero report.",
            ),
        ]
        for raw, vocab, expected in cases:
            prep = au.prepare_refiner_inputs(raw, vocab=vocab)
            assert prep.transcript == expected, f"{raw!r} -> {prep.transcript!r} != {expected!r}"

    def test_recovers_multi_token_camelcase_snake_kebab_and_dotted_files(self) -> None:
        prep = au.prepare_refiner_inputs(
            "In order service dot ts, call compute tax rate and check web socket reconnects for short staffed shifts.",
            vocab=["computeTaxRate", "WebSocket", "short-staffed"],
            repo_files=["src/order_service.ts"],
            variable_names=["compute_tax_rate"],
        )
        assert "WebSocket" in prep.transcript
        assert "short-staffed" in prep.transcript
        assert "computeTaxRate" in prep.transcript
        assert "WebSocket" in prep.grounded_vocab
        assert "short-staffed" in prep.grounded_vocab
        assert "computeTaxRate" in prep.grounded_vocab

        # Explicit snake_case variable grounding
        prep2 = au.prepare_refiner_inputs(
            "Set retry budget ratio to zero point two in pool config.",
            variable_names=["retry_budget_ratio", "unrelated_counter"],
        )
        assert "retry_budget_ratio" in prep2.transcript
        assert "unrelated_counter" not in prep2.grounded_vocab

    def test_recovers_version_ordinal_magnitude_and_lang_symbol_forms(self) -> None:
        prep = au.prepare_refiner_inputs(
            "Upgrade to version 5 by November 14, keep spend under $3,000, and compile the C source.",
            vocab=["v5", "14th", "3K", "C++", "unrelated_distractor"],
        )
        assert "v5" in prep.transcript
        assert "November 14th" in prep.transcript
        assert "$3K" in prep.transcript
        assert "C++ source" in prep.transcript
        assert "unrelated_distractor" not in prep.grounded_vocab

    def test_recovers_medical_and_technical_jargon_and_acronyms(self) -> None:
        prep = au.prepare_refiner_inputs(
            "Patients with Schogren's syndrome and MUCFS were studied alongside Kenyarwanda benchmarks on mtDNN.",
            vocab=["Sjogren", "ME/CFS", "Kinyarwanda", "MTDNN"],
        )
        assert "Sjogren's" in prep.transcript
        assert "ME/CFS" in prep.transcript
        assert "Kinyarwanda" in prep.transcript
        assert "MTDNN" in prep.transcript

    def test_recovers_adjacent_title_pair_but_does_not_force_capitalize_single_common_words(self) -> None:
        prep_pair = au.prepare_refiner_inputs(
            "Who won the silver trophy at the gold cup?",
            vocab=["Gold", "Cup"],
        )
        assert "Gold Cup?" in prep_pair.transcript

        # Single ordinary lowercase words matching TitleCase vocab stay hint-only (never blindly capitalized).
        prep_single = au.prepare_refiner_inputs(
            "Hi, starting next week we will bake bread and buy wool.",
            vocab=["Starting", "Bake", "Wool"],
        )
        assert prep_single.transcript == "Hi, starting next week we will bake bread and buy wool."
        assert set(prep_single.grounded_vocab) == {"Starting", "Bake", "Wool"}

    def test_surfaces_hint_tier_for_ambiguous_phonetic_and_hyphen_matches(self) -> None:
        prep = au.prepare_refiner_inputs(
            "Our booth at the Austrian Trade Show had a short house two session on shogun's syndrome.",
            vocab=["Austin", "how-to", "Sjogren", "pgbouncer", "HikariCP", "Redpanda"],
        )
        # Ambiguous real English words stay unmutated pre-refiner, but matched hints are surfaced cleanly!
        assert "Austrian" in prep.transcript
        assert "Austin" in prep.grounded_vocab
        assert "how-to" in prep.grounded_vocab
        assert "Sjogren" in prep.grounded_vocab
        # Zero-match distractors are pruned!
        assert "pgbouncer" not in prep.grounded_vocab
        assert "HikariCP" not in prep.grounded_vocab
        assert "Redpanda" not in prep.grounded_vocab


class TestStrictDistractorRejectionAndOrdinaryEnglish:
    def test_near_miss_distractors_never_trigger_replacement_or_hint(self) -> None:
        cases = [
            # Digit mismatch: Python must NEVER become python3
            ("In this case Python handles the bindings.", ["python3", "PyTorch2"]),
            # Common lowercase words vs proper-noun/code distractors
            ("The market drop on the past day was good and I'll coordinate all of it.", [
                "Marco", "DRY_RUN", "deposit", "key_id", "U-Haul", "golden_set", "Theo", "Nora", "Ines", "Avro", "Chen", "toil",
            ]),
            # Sentence-initial ordinary word must NOT be treated as proper noun
            ("Good afternoon, can we check our features and there are more items.", [
                "key_id", "Chen", "U-Haul", "FACTORS", "toil", "Nora",
            ]),
            # Single English word vs multi-part symbolic/slashed candidate
            ("We are going to keep one can of milk and wait a while.", [
                "go/no-go", "on-call", "Marco", "U-Haul", "true-up",
            ]),
            # Common English verb phrases must not merge blindly without context
            ("We can set up a call and pick up lunch from day to day.", ["unrelated_term"]),
        ]
        for raw, distractors in cases:
            prep = au.prepare_refiner_inputs(raw, vocab=distractors)
            assert prep.transcript == raw, f"corrupted ordinary speech: {raw!r} -> {prep.transcript!r}"
            assert prep.grounded_vocab == (), f"distractor leaked into grounded_vocab for {raw!r}: {prep.grounded_vocab}"

    def test_ordinary_lowercase_english_vocab_terms_never_hijack_speech(self) -> None:
        raw = "We feed the cursor and look at the pool every day."
        prep = au.prepare_refiner_inputs(
            raw,
            vocab=["feed", "cursor", "pool"],
            on_screen="feed cursor pool status",
        )
        assert prep.transcript == raw

    def test_screen_sql_keywords_and_regex_tokens_never_corrupt_english(self) -> None:
        raw = "Use this language for testing and verification."
        screen = (
            "SCAN events USING INDEX\n"
            "USE TEMP B-TREE FOR GROUP BY AND SELECT\n"
            "pattern = r'language.+'\n"
        )
        prep = au.prepare_refiner_inputs(raw, vocab=[], on_screen=screen)
        assert prep.transcript == raw
        assert "FOR" not in prep.grounded_vocab
        assert "AND" not in prep.grounded_vocab
        assert "USE" not in prep.grounded_vocab
        assert "language.+" not in prep.grounded_vocab

    def test_dotted_possessive_filename_mangle_recovers(self) -> None:
        prep = au.prepare_refiner_inputs(
            "In billing.t's check the total.",
            vocab=["billing.ts"],
        )
        assert "billing.ts" in prep.transcript
        assert "billing.ts" in prep.grounded_vocab

    def test_screen_pruning_drops_unrelated_screen_and_preserves_before_cursor(self) -> None:
        unrelated_screen = (
            "diff --git a/svc/pool.py b/svc/pool.py\n"
            "-POOL_SIZE = 20\n"
            "+POOL_SIZE = 64\n"
            "[10:47] teammate: check HikariCP timeout\n"
        )
        # Default screen_mode="full" preserves in-distribution full screen while filtering distractors.
        prep_default = au.prepare_refiner_inputs(
            "Reminder that dinner starts at seven tonight.",
            vocab=["HikariCP", "POOL_SIZE", "pgbouncer"],
            on_screen=unrelated_screen,
            before_cursor="Hey everyone, quick",
        )
        assert prep_default.grounded_vocab == ()
        assert "POOL_SIZE" in prep_default.grounded_screen
        assert prep_default.before_cursor == "Hey everyone, quick"

        # Explicit relevant_lines mode drops unrelated lines while keeping before_cursor untouched.
        prep = au.prepare_refiner_inputs(
            "Reminder that dinner starts at seven tonight.",
            vocab=["HikariCP", "POOL_SIZE", "pgbouncer"],
            on_screen=unrelated_screen,
            before_cursor="Hey everyone, quick",
            screen_mode="relevant_lines",
        )
        assert prep.grounded_vocab == ()
        assert prep.grounded_screen == ""
        assert prep.before_cursor == "Hey everyone, quick"

        # Relevant screen lines ARE retained
        relevant_screen = (
            "unrelated header line\n"
            "function calculateProratedAmount(plan) returns NaN on billing.ts\n"
            "another unrelated footer\n"
        )
        prep_rel = au.prepare_refiner_inputs(
            "In billing.ts the calculate prorated amount function returns NaN.",
            vocab=["billing.ts", "calculateProratedAmount", "NaN", "Kafka"],
            on_screen=relevant_screen,
            screen_mode="relevant_lines",
        )
        assert "calculateProratedAmount" in prep_rel.grounded_screen
        assert "unrelated header line" not in prep_rel.grounded_screen
        assert "Kafka" not in prep_rel.grounded_vocab


class TestPostRefinerVerificationAndNonspeechSafety:
    def test_post_verifier_restores_dropped_strong_entities(self) -> None:
        prep = au.prepare_refiner_inputs(
            "It bumps react query to version 5 and costs $3,000 for Jordan O'Coffer.",
            vocab=["react-query", "v5", "3K", "Okafor"],
        )
        # Simulate refiner reverting '$3K' back to '$3,000' and 'v5' back to 'version 5'.
        simulated_refiner = "It bumps react-query to version 5 and costs $3,000 for Jordan O'Coffer."
        verified = au.verify_and_ground_output(simulated_refiner, prep)
        assert verified.text == "It bumps react-query to v5 and costs $3K for Jordan Okafor."
        assert len(verified.applied_verifications) == 3

    def test_post_distractor_guard_reverts_ungrounded_vocab_hallucination(self) -> None:
        prep = au.prepare_refiner_inputs(
            "Check the market trends this quarter.",
            vocab=["Marco", "Redpanda"],
        )
        # Simulate a hallucinating refiner swapping 'market' -> 'Marco' despite zero alignment.
        hallucinated = "Check the Marco trends this quarter."
        verified = au.verify_and_ground_output(hallucinated, prep)
        assert verified.text == "Check the market trends this quarter."
        assert "Marco" in verified.reverted_distractors

    def test_empty_and_nonspeech_safety(self) -> None:
        for empty in ("", "   ", "\n\t"):
            prep = au.prepare_refiner_inputs(
                empty,
                vocab=["Kubernetes", "Okafor", "v5"],
                on_screen="Kubernetes cluster config",
                before_cursor="Previous text",
            )
            assert prep.transcript == ""
            assert prep.grounded_vocab == ()
            assert prep.grounded_screen == ""
            assert prep.alignments == ()
            verified = au.verify_and_ground_output(empty, prep)
            assert verified.text == ""
            assert verified.applied_verifications == ()
            assert verified.reverted_distractors == ()

    def test_acoustic_agnostic_url_slash_and_time_dot_and_stutter_cleanup(self) -> None:
        prep = au.prepare_refiner_inputs(
            "Indepe Independent review at 6.30 p.m. on fieldbook.app slash new to morrow."
        )
        assert prep.transcript == "Independent review at 6:30 p.m. on fieldbook.app/new tomorrow."

    def test_low_acoustic_confidence_boosts_hint_recall_without_false_overwrites(self) -> None:
        # When Parakeet flags low acoustic confidence on a mid-sentence word, phonetic hint
        # relaxation surfaces the plausible candidate to Vocabulary while keeping text safe.
        toks = au.tokens_from_dicts(
            [
                {"text": "Check", "confidence": 0.96, "log_prob": -0.05, "blank_margin": 4.2},
                {"text": " the", "confidence": 0.98, "log_prob": -0.02, "blank_margin": 5.0},
                {"text": " Pindanic", "confidence": 0.41, "log_prob": -2.8, "blank_margin": 0.6},
                {"text": " schema.", "confidence": 0.95, "log_prob": -0.08, "blank_margin": 3.9},
            ]
        )
        prep = au.prepare_refiner_inputs(
            "Check the Pindanic schema.",
            vocab=["Pydantic", "FastAPI", "Redpanda"],
            tokens=toks,
        )
        assert 2 in prep.uncertainty.low_confidence_indices
        assert "low_acoustic_conf" in prep.uncertainty.words[2].reasons
        assert "low_blank_margin" in prep.uncertainty.words[2].reasons
        assert "low_token_logprob" in prep.uncertainty.words[2].reasons
        assert "Pydantic" in prep.grounded_vocab
        assert "Redpanda" not in prep.grounded_vocab

    def test_unfiltered_vocab_mode_promotes_matched_candidates_first(self) -> None:
        prep = au.prepare_refiner_inputs(
            "Upgrade react query to version 5.",
            vocab=["Kafka", "Redpanda", "v5", "react-query"],
            filter_vocab=False,
        )
        assert prep.grounded_vocab[:2] in (("react-query", "v5"), ("v5", "react-query"))
        assert set(prep.grounded_vocab) == {"Kafka", "Redpanda", "v5", "react-query"}

    def test_glued_acronym_digit_split_and_gated_full_screen_mode(self) -> None:
        prep = au.prepare_refiner_inputs(
            "PR4821 fixes RFC2616 caching on H100.",
            vocab=["PR", "RFC", "H100"],
            on_screen="Unrelated kitchen notes about pasta and olive oil.",
            screen_mode="gated_full",
        )
        assert "PR 4821" in prep.transcript
        assert "RFC 2616" in prep.transcript
        assert "H100" in prep.transcript
        assert prep.grounded_screen == ""

        prep_keep = au.prepare_refiner_inputs(
            "PR4821 fixes caching on H100.",
            vocab=["PR", "H100"],
            on_screen="Reviewing PR 4821 benchmark notes for H100 deployment.",
            screen_mode="gated_full",
        )
        assert "Reviewing PR 4821" in prep_keep.grounded_screen

    def test_post_verifier_preserves_spoken_possessive_suffix_on_hint_grounding(self) -> None:
        prep = au.prepare_refiner_inputs(
            "Features of shogun's syndrome and folks with shogun's.",
            vocab=["Sjogren"],
        )
        # Simulate refiner copying bare 'Sjogren' from Vocabulary and dropping "'s".
        simulated = "Features of Sjogren syndrome and folks with Sjogren."
        verified = au.verify_and_ground_output(simulated, prep)
        assert verified.text == "Features of Sjogren's syndrome and folks with Sjogren's."
        assert len(verified.applied_verifications) == 2

    def test_hyphen_phonetic_requires_syntactic_anomaly_for_strong_grounding(self) -> None:
        # Syntactically anomalous pre-nominal number ('house two session') grounds to 'how-to'.
        prep_anom = au.prepare_refiner_inputs(
            "We will run a short house two session on Saturday.",
            vocab=["how-to"],
        )
        assert "how-to session" in prep_anom.transcript

        # Ordinary clause-final 'house two.' stays unmutated pre-refiner (hint-only).
        prep_ok = au.prepare_refiner_inputs(
            "Walk over to house two. Bring the keys.",
            vocab=["how-to"],
        )
        assert "house two." in prep_ok.transcript
        assert "how-to" in prep_ok.grounded_vocab
