use super::*;

fn personal_entry(phrase: &str, starred: bool, usage: u64, source: &str) -> DictionaryEntry {
    DictionaryEntry {
        phrase: phrase.to_string(),
        replacement: None,
        spoken_forms: Vec::new(),
        source: source.to_string(),
        starred,
        usage_count: usage,
        last_used_unix_ms: None,
    }
}

#[test]
fn unconditional_personal_vocab_reaches_envelope_even_on_mangled_asr() {
    let mut dict = DictionaryFile::default();
    let mut starred_phonon = personal_entry("Phonon", true, 5, "manual");
    starred_phonon.spoken_forms = vec!["phone on".to_string()];
    let puffer = personal_entry("PufferLib", false, 12, "manual");
    let zorblax = personal_entry("ZorblaxEngine", true, 1, "auto-learn:user-edit");
    let stock_noise = personal_entry("Emrakul", false, 0, "phonon-term-list");
    let stock_noise2 = personal_entry("SpecDeck", false, 0, "phonon-term-list");
    dict.entries = vec![stock_noise, stock_noise2, puffer, starred_phonon, zorblax];

    // Raw transcript is heavily mangled ("phone on" / "buffer lip" / "zor blacks")
    // so fuzzy retrieval might miss terms; starred & personal manual/learned entries
    // MUST still enter canonical_terms unconditionally while stock terms stay out!
    let envelope = dict.prepare_polish_input_with_screen_terms(
        "move it to the phone on feature in buffer lip",
        "",
        &[],
    );
    assert!(
        envelope.contains("Phonon"),
        "starred personal term must appear: {envelope}"
    );
    assert!(
        envelope.contains("PufferLib"),
        "personal manual term must appear: {envelope}"
    );
    assert!(
        envelope.contains("ZorblaxEngine"),
        "starred auto-learned term must appear: {envelope}"
    );
    assert!(
        !envelope.contains("Emrakul") && !envelope.contains("SpecDeck"),
        "stock bundled terms must never flood unconditional personal slots: {envelope}"
    );
}

#[test]
fn personal_vocab_ranking_prioritizes_starred_then_recent_then_usage_within_budget() {
    let mut dict = DictionaryFile::default();
    let now_ms: u64 = 1_796_200_000_000;
    // 50 old low-usage manual terms + 2 starred + 2 recent (within 24h) + 2 high-usage
    for i in 0..50 {
        let mut e = personal_entry(&format!("OldManualTerm{i:02}"), false, 1, "manual");
        e.last_used_unix_ms = Some(now_ms - 30 * 86_400_000);
        dict.entries.push(e);
    }
    let mut recent = personal_entry("RecentEditTerm", false, 2, "auto-learn:user-edit");
    recent.last_used_unix_ms = Some(now_ms - 3_600_000); // 1h ago
    dict.entries.push(recent);

    let mut frequent = personal_entry("HighFreqManual", false, 99, "manual");
    frequent.last_used_unix_ms = Some(now_ms - 10 * 86_400_000);
    dict.entries.push(frequent);

    let starred = personal_entry("StarredAnchor", true, 0, "manual");
    dict.entries.push(starred);

    let ranked = dict.unconditional_personal_terms(now_ms, 20);
    assert!(ranked.len() <= 20);
    assert_eq!(ranked[0], "StarredAnchor", "starred terms must rank first");
    let recent_pos = ranked.iter().position(|t| t == "RecentEditTerm");
    let freq_pos = ranked.iter().position(|t| t == "HighFreqManual");
    assert!(recent_pos.is_some(), "recent 24h term must make top 20");
    assert!(
        freq_pos.is_some(),
        "high-usage manual term must make top 20"
    );
    assert!(
        recent_pos.unwrap() < freq_pos.unwrap(),
        "recent 24h edit should rank ahead of older entries"
    );
}

#[test]
fn vocab_md_parser_loads_bracketed_spoken_aliases_without_touching_plain_english() {
    let md = r#"
# vocab.md
Proposed by onboarding miner.

## project
- KernelBench [Colonel Bench; colonel bench]
- Phonon [foh non; fun on; phone on]
- netherite [neather ite; nether ite]
- PufferLib
- blaze
"#;
    let parsed = DictionaryFile::parse_vocab_md(md);
    let kb = parsed
        .iter()
        .find(|e| e.phrase == "KernelBench")
        .expect("KernelBench");
    assert!(kb.spoken_forms.contains(&"Colonel Bench".to_string()));
    assert!(kb.spoken_forms.contains(&"colonel bench".to_string()));

    let ph = parsed
        .iter()
        .find(|e| e.phrase == "Phonon")
        .expect("Phonon");
    assert_eq!(ph.spoken_forms.len(), 3);

    let pl = parsed
        .iter()
        .find(|e| e.phrase == "PufferLib")
        .expect("PufferLib");
    assert!(pl.spoken_forms.is_empty());

    // Merging vocab.md into a DictionaryFile resolves safe unambiguous aliases
    // deterministically while keeping collision-prone common-English aliases (`phone on`,
    // `fun on`, `new on`), colliding multi-target aliases (`Kublass`), and superset aliases
    // (`Andrej Karpathy`) in `spoken_forms` for the refiner instead of corrupting text.
    let md_with_traps = format!(
        "{md}\n- Muon [mew on; moon; new on]\n- Karpathy [Andrej Karpathy; car pathy]\n- CUTLASS [Kublass; cut lass]\n- cuBLAS [Kublass; cu blast]\n"
    );
    let mut dict = DictionaryFile::default();
    dict.merge_vocab_md(&md_with_traps);

    let fixed =
        dict.apply_exact_replacements("switch to foh non for colonel bench and neather ite");
    assert_eq!(fixed.text, "switch to Phonon for KernelBench and netherite");

    // Collision-prone English phrases and superset/ambiguous aliases must NOT be blindly rewritten.
    let untouched = dict.apply_exact_replacements(
        "please put my phone on the table and have fun on Friday with Andrej Karpathy on Kublass",
    );
    assert_eq!(
        untouched.text,
        "please put my phone on the table and have fun on Friday with Andrej Karpathy on Kublass"
    );

    // Yet `phone on` and `Kublass` MUST still surface Phonon / CUTLASS / cuBLAS in the
    // refiner envelope via spoken_forms so context-aware refinement resolves them.
    let envelope = dict.prepare_polish_input_with_screen_terms(
        "move it to the phone on feature using Kublass",
        "",
        &[],
    );
    assert!(
        envelope.contains("Phonon"),
        "spoken_forms alias must surface Phonon: {envelope}"
    );
    assert!(
        envelope.contains("CUTLASS"),
        "ambiguous alias must surface CUTLASS: {envelope}"
    );
    assert!(
        envelope.contains("cuBLAS"),
        "ambiguous alias must surface cuBLAS: {envelope}"
    );

    let untouched2 = dict.apply_exact_replacements("the colonel read a phonetic guide");
    assert_eq!(untouched2.text, "the colonel read a phonetic guide");
}
