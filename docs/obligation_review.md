# Phase 2 obligation extraction — precision review

Manual (assistant) review of 30 sampled obligations against the ingested source text
(`data/raw/eu_ai_act_2024_1689_en.html`). Educational review, **not legal advice**.

## Setup

- Model: `eu.amazon.nova-lite-v1:0` (Bedrock Converse, temperature 0), prompt `p2-extract-v2`.
- Scope: Articles 6 and 8–15. All 48 extracted obligations are persisted in
  `data/processed/obligations.json` and loaded into Neo4j (`Article -[:DEFINES]-> Obligation`,
  `Obligation -[:HAS_SUBJECT_ROLE]-> Role`, `Obligation -[:ADDRESSES]-> Concept`).
- Deterministic guards in code (`src/govgraph/ingest/extract_obligations.py`):
  - chunks without `shall|must|should` are never sent to the LLM (Annex III points are
    descriptive category labels, so they produce 0 extraction units);
  - the LLM must return a **verbatim** substring of the chunk; non-verbatim or non-normative
    outputs are dropped;
  - `modality` is derived from the quoted text (`shall`/`must` → MUST, `should` → SHOULD), not
    taken from the model.
- Sampling: `random.Random(42).sample(range(48), 30)`, sorted by index — reproducible from
  `data/processed/obligations.json` order.
- Why v2: the first run (prompt `p2-extract-v1`, no verbatim guard) returned 94 obligations and
  **invented obligations for Annex III points** (e.g. "Education and vocational training
  providers must ensure that their training programs include modules on the ethical use of AI"),
  which do not exist in the source. That output was discarded; the grounding guard prevents it.

## Result

| Metric | Value |
|---|---|
| Sampled obligations | 30 of 48 |
| Verbatim quotes (literal substring of the source article) | 30/30 (100%) |
| Fully correct (verbatim, normative, modality, role, concepts) | 26/30 (**86.7%**) |
| Partially correct (verbatim but classification/scope rule, role inferred) | 4/30 (13.3%) |
| Incorrect / fabricated | 0/30 (0%) |
| Target | ≥ 80% fully correct — **met** |

All 48 obligations are MUST (the in-scope articles contain 0 occurrences of "should").
Roles: 43 `provider`, 4 `commission`, 1 `deployer`.

## Sampled obligations

| # | id | Art. | Mod. | Role | Quote (truncated) | Verdict | Note |
|---|---|---|---|---|---|---|---|
| 1 | `b1f313fe1d8049e7` | 6 | MUST | provider | "that AI system shall be considered to be high-risk where both of the following conditions are fulfilled" | **partial** | Starts mid-sentence; classification rule (6(1)), not a duty; actor not stated |
| 2 | `eefd5823d18b9459` | 6 | MUST | provider | "In addition to the high-risk AI systems referred to in paragraph 1, AI systems referred to in Annex III shall be considered to be high-risk" | **partial** | Classification rule (6(3)); actor not stated |
| 3 | `af03a6c46fff0de4` | 6 | MUST | provider | "…an AI system referred to in Annex III shall always be considered to be high-risk where the AI system performs profiling of natural persons." | **partial** | Classification rule (6(3) subpara 2); actor not stated |
| 4 | `bff9930f4fd1dca5` | 6 | MUST | provider | "Upon request of national competent authorities, the provider shall provide the documentation of the assessment." | correct | Provider duty, conditional on request |
| 5 | `43fb23c20b74d4ab` | 6 | MUST | commission | "The Commission shall… provide guidelines specifying the practical implementation of this Article…" | correct | Commission duty (Art. 6(5)) |
| 6 | `5f8d7b634971e0e9` | 6 | MUST | commission | "The Commission shall adopt delegated acts… by deleting any of the conditions…" | correct | Commission power/duty (Art. 6(6)) |
| 7 | `8ce4581e57bd39b3` | 6 | MUST | commission | "Any amendment… shall not decrease the overall level of protection…" | correct | Normative constraint on amendments |
| 8 | `df6c6a507929db1e` | 9 | MUST | provider | "The risks referred to in this Article shall concern only those which may be reasonably mitigated or eliminated…" | **partial** | Scope rule for Art. 9 risks; not a duty on an actor |
| 9 | `93b5c0900a6edb4d` | 9 | MUST | provider | "The risk management measures referred to in paragraph 2, point (d), shall give due consideration to the effects…" | correct | Art. 9(5); provider duty implicit in Section 2 |
| 10 | `dc06350c78471516` | 9 | MUST | provider | "The risk management measures… shall be such that the relevant residual risk… is judged to be acceptable." | correct | Art. 9(5) |
| 11 | `37ea60df37d716e3` | 9 | MUST | provider | "In identifying the most appropriate risk management measures, the following shall be ensured: (a)… (b)… (c)…" | correct | Full (a)-(c) list quoted |
| 12 | `684cb25971e8ea09` | 9 | MUST | provider | "…due consideration shall be given to the technical knowledge, experience, education, the training to be expected by the deployer…" | correct | Art. 9(6) |
| 13 | `ac09f9ec1b9f95dc` | 9 | MUST | provider | "High-risk AI systems shall be tested for the purpose of identifying the most appropriate and targeted risk management measures." | correct | Tested obligation (Art. 9(7)) |
| 14 | `19d4fba05bb4ee18` | 9 | MUST | provider | "Testing shall ensure that high-risk AI systems perform consistently for their intended purpose…" | correct | Art. 9(7) |
| 15 | `fb3785c97299523e` | 9 | MUST | provider | "The testing of high-risk AI systems shall be performed… prior to their being placed on the market or put into service." | correct | Timing requirement (Art. 9(7)) |
| 16 | `c73284bc3148f4e6` | 10 | MUST | provider | "High-risk AI systems which make use of techniques involving the training of AI models with data shall be developed on the basis of training, validation and testing data sets…" | correct | Art. 10(1) |
| 17 | `9fde77b1b15916a8` | 10 | MUST | provider | "Data sets shall take into account… the characteristics or elements that are particular to the specific geographical, contextual, behavioural or functional setting…" | correct | Art. 10(4) |
| 18 | `1a2d3e7359526036` | 11 | MUST | provider | "The technical documentation shall be drawn up in such a way as to demonstrate that the high-risk AI system complies…" | correct | Art. 11(1) |
| 19 | `b555ff7812acada4` | 12 | MUST | provider | "Logging capabilities shall enable the recording of events relevant for: (a)… (b)… and (c)…" | correct | Full list quoted |
| 20 | `d754806462e68c18` | 12 | MUST | provider | "For high-risk AI systems referred to in point 1 (a), of Annex III, the logging capabilities shall provide, at a minimum: (a)… (d)…" | correct | Art. 12(3) |
| 21 | `d93acab22ff7f1de` | 13 | MUST | provider | "High-risk AI systems shall be accompanied by instructions for use… accessible and comprehensible to deployers." | correct | Art. 13(2) |
| 22 | `c43adaab7d6409e4` | 14 | MUST | provider | "Human oversight shall aim to prevent or minimise the risks to health, safety or fundamental rights…" | correct | Art. 14(2) |
| 23 | `8a13f78e604427d3` | 14 | MUST | provider | "The oversight measures shall be commensurate with the risks, level of autonomy and context of use… (a)… (b)…" | correct | Art. 14(3) |
| 24 | `f29faba0591a3d7f` | 14 | MUST | deployer | "For high-risk AI systems referred to in point 1(a) of Annex III… no action or decision is taken by the deployer… unless… verified and confirmed by at least two natural persons…" | correct | Role is explicit in the quote (Art. 14(5)) |
| 25 | `533e4ba7325e082e` | 15 | MUST | provider | "High-risk AI systems shall be designed and developed in such a way that they achieve an appropriate level of accuracy, robustness, and cybersecurity…" | correct | Art. 15(1) |
| 26 | `5c21add174503cd2` | 15 | MUST | provider | "The levels of accuracy and the relevant accuracy metrics of high-risk AI systems shall be declared in the accompanying instructions of use." | correct | Art. 15(3) |
| 27 | `f0b7ba043d82383b` | 15 | MUST | provider | "High-risk AI systems that continue to learn… shall be developed in such a way as to eliminate or reduce as far as possible the risk of possibly biased outputs… (feedback loops)…" | correct | Art. 15(4) |
| 28 | `c53c70eeb1fedfcd` | 15 | MUST | provider | "High-risk AI systems shall be resilient against attempts by unauthorised third parties to alter their use, outputs or performance…" | correct | Art. 15(5) |
| 29 | `b5c70220b3ddd8bc` | 15 | MUST | provider | "The technical solutions aiming to ensure the cybersecurity of high-risk AI systems shall be appropriate to the relevant circumstances and the risks." | correct | Art. 15(5) |
| 30 | `cb682294519a9752` | 15 | MUST | provider | "The technical solutions to address AI specific vulnerabilities shall include… measures to prevent, detect, respond to, resolve and control for attacks…" | correct | Verbatim; 6 concept labels (> 3 requested) — minor |

## Known limitations (carried to later phases)

- **Role inference**: "provider" is inferred for passive duties in Chapter III Section 2 and
  wrongly applied to classification/scope rules in Art. 6 and Art. 9 (4 partials above). A
  future version could mark `subject_role = "not stated"` or keep a per-article role mapping.
- **Concept vocabulary**: 68 distinct labels for 48 obligations, near-synonyms included
  (`high-risk` / `high-risk ai systems`); prompt asks 1–3 but two obligations exceed it.
  Curate in Phase 3 (retrieval/eval) before using concepts as a facet.
- **Granularity**: sub-items without their own modal verb (e.g. Art. 13(3)(a)-(f)) are not
  extracted as separate obligations; the parent quote covers them. The article text remains in
  the graph for retrieval.
- Quotes preserve source quirks (e.g. "kept up-to date" in Art. 11(1)).

## Reproduce

```sh
make up
make extract          # cached under data/cache/llm; free to re-run
uv run pytest tests/test_extract_obligations.py tests/test_obligations_artifact.py -q
```
