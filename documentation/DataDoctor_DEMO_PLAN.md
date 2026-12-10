# DataDoctor — Final Implementation Plan: Demoable Prototype

> **Put this at `documentation/DataDoctor_DEMO_PLAN.md`.** It is the plan for the remaining product work. `documentation/DataDoctor_IMPLEMENTATION_PLAN.md` stays the plan for the research benchmark (AG News, CIFAR-10, CIFAR-10N), which continues separately (§6).
>
> **Goal:** a user opens the app, loads any labelled text dataset (CSV, TSV, JSONL, Excel or text files), watches DataDoctor audit it, understands *why* each sample was flagged, reviews the suggestions, and downloads a corrected dataset, a change list, an audit log and a readable report. A one-click demo mode tells the same story on known noisy data, offline, without failing.
>
> Work through the packages (P1–P9) in order. Tick the checkboxes as you go. Each package ends with the standard end-of-WP report.
>
> **Branch:** all work happens on branch `demo-prototype`, never directly on `main`. Commit each package separately and push. Nikhil merges into `main` after the AG News research run finishes.
>
> **Acceptance target: these 8 features, in priority order.** Polish them before anything else in the plan.
> 1. Demo mode, one click, offline (P7, Home)
> 2. Live audit with a pipeline view (P1, P3, P6a jobs, Data Intake)
> 3. "Why was this flagged?" card (P3 neighbours, Sample Inspector)
> 4. Embedding map with click-to-inspect (P3 coordinates, Embedding Map)
> 5. Routing funnel with LLM calls vs. N (Routing and Triage)
> 6. Budget slider and fix-and-retrain proof (Budget and Impact)
> 7. Results explorer (Research Results)
> 8. Hygiene panel and export with audit trail (P4, Data Hygiene, Export and Reports)
>
> End the branch with a short click-through checklist Nikhil can follow to verify all 8 himself.
>
> **Frontend:** a React + TypeScript frontend on a FastAPI backend (P6). The look and shell come from `documentation/DataDoctor_Frontend_Brief.md`; the scope comes from this plan.

---

## 0. Rules (in addition to §0 of the implementation plan, which still applies)

0. **Prerequisite check before P1:** confirm the branch contains the confident-joint fix (`estimate_confident_joint_and_noise_rate` excludes below-threshold samples and calibrates rows; regression test `tests/test_confident_joint_regression.py` exists and passes) and the shared embedding cache (`--cache-dir` / `DATADOCTOR_CACHE_DIR`; `benchmarks/runner/grid.py` no longer hard-codes `<output>/.embedding_cache`). If either is missing, stop and tell Nikhil to push them from the research machine first. Do not reimplement them on this branch.

1. **Every number on screen comes from a pipeline output.** No placeholder, sample or hand-written numbers anywhere in the UI, the report or the demo.
2. **The UI holds no detection logic.** React calls the FastAPI API, which calls `datadoctor/service.py`. The CLI and the demo builder call the same service. One pipeline, three front doors.
3. **Original data is never modified.** Corrections are a separate column and file. Every change is traceable to a decision or an explicit auto-apply policy.
4. **Mock LLM output is always labelled.** Any rationale from the mock client shows a visible "Mock LLM (placeholder)" badge in the UI and the report.
5. **Real-Use mode never shows `true_label` or `is_noisy`**, and estimates are labelled as estimates. This is enforced **in the API** (P6a), not only by hiding things in the UI.
6. **Don't break the research runner.** Do not change `benchmarks/runner/*` behaviour. If a shared module must change, the full test suite and the smoke grid must stay green, and the change goes in the end-of-WP report.
7. **Messy input never produces a stack trace.** Every user-facing failure is a clear message saying what is wrong and how to fix it.

---

## 1. Verified state of the code (checked against the latest upload)

**Works and is reused as is:** the detectors (V1/V2/V3), fusion, router (both modes), LLM judge (mock, Groq, Gemini, SQLite cache, D10 reference handling), hygiene scanner, review store and audit log. Tests: 87 pass.

**Gaps this plan closes:**

| # | Gap | Where |
|---|---|---|
| G1 | `datadoctor audit` re-extracts embeddings on every run; there is no cache for user files | `datadoctor/cli.py::audit` |
| G2 | The CSV loader is a plain `pd.read_csv`: no encoding fallback, delimiter sniffing, or TSV/JSONL/Excel/TXT support | `datadoctor/io/loaders.py::load_from_csv` |
| G3 | The OOF probe always uses 5-fold stratified CV. Classes with fewer than 5 samples cause warnings and unreliable scores; 1-sample classes break it. | `datadoctor/detectors/oof_probe.py` |
| G4 | Neighbour lists and 2D coordinates are never saved, so the "why flagged" card and the embedding map have no data | audit output |
| G5 | Export writes **only reviewed rows**, uses integer labels, and has no auto-apply policy | `datadoctor/review/export.py` |
| G6 | There is no human-readable report | — |
| G7 | The mock LLM returns "Deterministic offline classification." for every sample, so it can't be shown as a real judgement | `router/llm_judge.py:77` |
| G8 | The UI is a 145-line Streamlit viewer that needs a terminal-made parquet file. It is replaced by the React + FastAPI app; `app/dashboard.py` is deleted at the end of P6. | `app/dashboard.py` |
| G9 | Unlabelled files are rejected outright; they could still get a hygiene-only scan | loaders |
| G10 | Without a split column all data is train, so there is no basis for a retrain proof | loaders / budget page |

---

## 2. Decisions already made (don't re-ask)

| ID | Decision |
|---|---|
| DD1 | **React + TypeScript (Vite) frontend on a FastAPI backend**, using the stack and design in `documentation/DataDoctor_Frontend_Brief.md` (Parts A, C, D). Streamlit is retired. |
| DD2 | **Every audit is a run directory** `runs/<run_id>/` (§P1). The UI, CLI, report and export all read from it. `runs/` is git-ignored. |
| DD3 | **Live audits are text-only.** CIFAR appears only in the Results explorer. |
| DD4 | **Supported inputs:** CSV, TSV, JSONL/JSON (records), Excel (.xlsx), and plain text in three layouts: fastText (`__label__x text`), tab-separated (`label<TAB>text` or `text<TAB>label`, auto-detected), and a folder or zip of `<label>/*.txt`. |
| DD5 | **No label column → hygiene-only mode** (duplicates and near-duplicates only), clearly marked in the UI. |
| DD6 | **Export format mirrors the input format** (CSV in → CSV out, fastText in → fastText out, folder in → zip of folders out). A CSV copy is always written as well. |
| DD7 | **Default export policy is `reviewed_only`.** Auto-apply policies exist, but only by explicit choice. |
| DD8 | **Size guard:** for more than 3,000 rows without cached embeddings, show the estimated extraction time and offer (a) a stratified 2,000-row quick audit or (b) the full run. The full run continues in a background thread with progress shown, and resumes from cache if restarted. |
| DD9 | **Test split:** if the file has a split column, use it. Otherwise all rows are audited (train), and the retrain proof uses an internal stratified 80/20 holdout **of the given labels**, labelled on screen as "holdout from your labels (may itself contain errors)". |
| DD10 | **Demo data:** AG News, 20k train subsample (`data_seed` 42), 20% asymmetric noise, seed 42, produced by the real pipeline after the confident-joint fix. LLM rationales come from one live run on that cell's routed samples (about 400 calls), cached and bundled. If the live run hasn't happened yet, the demo uses mock output and shows the mock badge. |
| DD12 | **Review Queue and Decisions and History work in both modes.** The brief tags them Real-Use only, but the demo runs in Benchmark mode and must show reviewing. In Benchmark mode the inspector may also show the true label; in Real-Use it never does. |
| DD13 | **No composite "data health score"** (brief B3.8 is dropped). Show estimated noise and hygiene counts as separate, labelled figures. |
| DD14 | **Running the product needs Python only.** The built frontend is committed to `datadoctor/api/static/`. Node is needed only to develop the frontend. |
| DD11 | **Default text backbones stay MiniLM-L6 + BGE-small (English).** Add an optional `--multilingual` profile using `paraphrase-multilingual-MiniLM-L12-v2` for A and `intfloat/multilingual-e5-small` for B. Run a cheap language check on a sample; if most text looks non-English, the UI suggests the profile. |

---

## 3. Work packages

### P1 — Service layer and run directory
- [x] Create `datadoctor/service.py` with pure functions the UI, CLI and demo builder all use:
  `inspect_file()`, `load_dataset()`, `run_audit(..., progress_cb)`, `run_hygiene_only()`, `load_run()`, `record_decision()`, `export_run()`, `build_report()`.
- [x] Run directory layout:
  ```
  runs/<run_id>/
    run.json            # input file name + sha256, column mapping, mode, backbones, router settings, LLM provider, versions, timings, warnings
    input_preview.csv   # first 50 rows after parsing (for the UI)
    scores.parquet      # one row per sample: ids, text, split, given_label (+name), views, fused score/rank, bucket, suggestion, confidence, rationale, llm_source(mock|live|none)
    neighbours.parquet  # sample_id, rank(1..5), neighbour_id, similarity, neighbour_label
    coords.parquet      # sample_id, x, y   (UMAP; PCA fallback)
    hygiene.csv         # HygieneReport.to_dataframe()
    review.sqlite       # decisions for this run
    exports/            # corrected dataset, changes_only, audit_log.json, report.html, report.md
  ```
- [x] `run_id` = short hash of (file sha256 + column mapping + settings), so rerunning an identical audit reuses the existing run directory.
- [x] Embeddings use the shared cache from the research work (`--cache-dir`, default `.cache/embeddings`, env `DATADOCTOR_CACHE_DIR`), keyed by content hash (fixes G1).
- [x] `datadoctor audit` becomes a thin wrapper over `service.run_audit`. **Remove the hidden `subsample=500` default for user files**; it becomes an explicit `--max-rows` that defaults to no limit.

**Accept:** auditing the same file twice makes zero extractor calls the second time (call-counting test), and every listed file exists after an audit.

### P2 — Universal input (any CSV or text file)
- [x] `datadoctor/io/universal.py::inspect_file(path) -> FileInspection`: detects format by extension and content; detects encoding (try utf-8, utf-8-sig, then cp1252/latin-1, and record which one was used); sniffs the delimiter for CSV/TSV; parses all DD4 formats; returns a DataFrame, the detected format and warnings.
- [x] Column auto-suggest: the text column is the string column with the longest mean length; the label column is the low-cardinality column (2 to min(100, N/5) unique values); the split column is one whose values ⊆ {train, test, val, validation, dev}, mapping val/dev to test with a warning; the id column is unique-valued. The user can always override.
- [x] Validation report, shown before the run and stored in `run.json`:
  - rows read; rows dropped for empty text or missing labels (with counts and examples);
  - number of classes and per-class counts;
  - classes below the minimum (P3);
  - duplicate ids;
  - texts longer than 256 tokens (they will be truncated; give the count);
  - encoding used.
- [x] No label column → offer hygiene-only mode (DD5).
- [x] Hard limits with clear messages: fewer than 20 labelled rows, or fewer than 2 classes after cleaning, means "not enough data to audit labels"; hygiene-only is still offered.
- [x] `load_from_csv` is kept for backward compatibility and delegates to the new loader.
- [x] Fixtures in `tests/fixtures/inputs/`: clean CSV, semicolon CSV, cp1252 CSV with accents, TSV, JSONL, xlsx, fastText txt, `label\ttext` txt, `text\tlabel` txt, folder-per-class zip, unlabelled CSV, a file with empty rows and NaN labels, numeric labels, a file with val/dev splits.

**Accept:** every fixture loads with the right text and label columns auto-suggested; messy fixtures report their problems without crashing.

### P3 — Robust audit on arbitrary data
- [x] **Rare classes (G3):** `n_folds = min(5, smallest class count)` with a floor of 2. Classes with fewer than 2 samples are excluded from scoring; their rows get bucket `too_rare_to_score`, are shown in the UI, and are listed in the report. Record the fold count in `run.json`.
- [x] Tiny datasets (fewer than 200 labelled rows): run anyway, with a visible warning that the scores are noisy.
- [x] **Many classes:** above 50 classes, disable the LLM judge with an explanation (the prompt's class list becomes unwieldy). Above 20 classes, limit the medoid block to the 20 classes nearest to the sample.
- [x] Long texts are truncated at 256 tokens (count recorded, P2).
- [x] Multilingual profile (DD11).
- [x] `progress_cb(stage, fraction, message)` called for each real stage: parse, hygiene, embedding A, embedding B, OOF A, OOF B, V1/V2/V3, fusion, routing, LLM, neighbours/coords, report.
- [x] Size guard (DD8). The audit runs as a background job (P6a) so the UI stays responsive. *(Plan/estimate, quick audit and resumable extraction done in P3; the background job lands with P6a.)*
- [x] **Per-sample artifacts (G4):** save the top-5 neighbours from backbone A (reuse the k-NN index already built for V2; never recompute). Compute coordinates with UMAP on backbone A train embeddings (`umap-learn` in the `ui` extra, which also holds `fastapi` and `uvicorn`; fall back to PCA when it's unavailable or N < 15), with a fixed random state.

**Accept:** audits complete on every P2 fixture that has labels; the rare-class fixture completes with a `too_rare_to_score` row; a 1,000-row CSV runs end-to-end offline (mock LLM) in a test marked `slow`.

### P4 — Corrections and outputs (G5, G6)
- [x] `export_run(run_dir, policy, drop_exact_duplicates=False, drop_test_leakage=False)` writes to `exports/`:
  - `corrected.<input format>` and `corrected.csv`: **all rows**, with `sample_id, text, split, original_label, final_label, label_source (original | human | llm_accepted | auto_flag_suggested), changed, route_bucket, fused_score, decision_id`. Labels are class **names**, and `*_id` columns hold the integers.
  - `changes_only.csv`: only the rows where `changed`.
  - `dropped_rows.csv`: rows removed by a hygiene drop flag, with the reason.
  - `audit_log.json`: all decisions, the policy, the drop flags, the input sha256, `run.json` settings and the DataDoctor version.
- [x] Policies (DD7): `reviewed_only` (default), `reviewed_plus_llm_accepted`, `reviewed_plus_auto_flag`. A human decision always overrides an auto-applied suggestion.
- [x] `build_report(run_dir)` writes `report.html` (self-contained: inline CSS, charts as inline SVG or base64 PNG, no CDN) and `report.md`. Contents:
  - dataset summary and validation warnings;
  - estimated noise rate, labelled "estimate";
  - bucket counts and LLM calls used vs. N;
  - the top-50 suspected errors with text, given label, suggestion, rationale and mock/live badge;
  - hygiene findings;
  - review progress;
  - a list of output files and the settings used.
  The report is regenerated at export.
- [x] CLI: `datadoctor export <run_dir> --policy ... [--drop-exact-duplicates] [--drop-test-leakage]` and `datadoctor report <run_dir>`.

**Accept:** row count is preserved (minus explicit drops); class names are correct; each policy is tested; originals are untouched; the report renders offline (test that the HTML has no external URLs); for every input format, re-loading the exported corrected file gives back the same text and final labels.

### P5 — LLM in the product (G7)
- [x] Every rationale stores `llm_source ∈ {live, mock, none}`. The UI and report show the mock badge when it applies.
- [x] In the UI, the live LLM is opt-in: a provider is available only if its API key is in the environment or `.env`. Show the planned call count after cache hits and the configured rate limit before the user confirms. *(Service and CLI done in P5: `llm_provider_status`, `plan_live_llm`, `run_live_llm`, `datadoctor llm-status` / `live-llm`; the UI controls arrive with P6.)*
- [x] Respect the existing 2% cap, rate limiter, cost accounting and degraded-reference policy.

**Accept:** with no key set, the live option is disabled with an explanation; mock runs always show the badge.

### P6 — The app: FastAPI backend + React frontend (G8)

**Design source:** `documentation/DataDoctor_Frontend_Brief.md` (Nikhil's frontend brief). Use its **Part A** (app shell), **Part C** (architecture and stack) and **Part D** (appearance, tokens, things to avoid) as written. Use **Part B** only for the items listed in P6b below. Where this plan and the brief differ, this plan wins. The brief's other [P2]/[P3] items are Phase 2 (§7).

#### P6a — API (`datadoctor/api/`, FastAPI)
- [x] The FastAPI app sits on top of `datadoctor/service.py`. Handlers only read and reshape run-directory files; they never recompute models (brief C1). Use one router per page group and pydantic response models for every endpoint.
- [x] Endpoints: implement the brief's C4 list. `{ds}` is a `run_id` (a `runs/<run_id>/` or `demo/<name>/` directory). Add these:
  - `GET /api/{ds}/embedding-map?bucket=&class=&max_points=`: coordinates + label + bucket + fused score. Return a stratified sample above 20,000 points; flagged points are always included.
  - `GET /api/{ds}/neighbours/{sample_id}`
  - `GET /api/{ds}/budget?fraction=`: errors found (Benchmark) or estimated errors (Real-Use, labelled), plus the fix-and-retrain curve.
  - `GET /api/demo`: lists the available demos and says which one is the default.
- [x] Audit jobs (brief C5): `POST /api/audits` starts `service.run_audit` in a background worker. `GET /api/audits/{job_id}/events` streams progress over SSE, fed by P3's `progress_cb`. Jobs can be cancelled, and they survive a page refresh: job state lives in `runs/<run_id>/job.json`.
- [x] **Real-Use enforcement on the server:** one response filter removes `true_label`, `is_noisy` and every oracle metric from every response when the run's mode is Real-Use. Add an API test that walks **every** endpoint in Real-Use mode and asserts none of those fields appear.
- [x] Every list endpoint has server-side pagination, sorting, filtering and a total count.
- [x] Generate TypeScript types from the OpenAPI schema into `frontend/src/api/types.ts`. Add a CI check that fails if they're out of date.
- [x] `datadoctor serve [--run <dir>] [--port 8000]` starts the API and serves the built frontend from `datadoctor/api/static/`. **Running the product must not need Node.** `npm run build` writes into `datadoctor/api/static/`, and that build is committed on this branch so a fresh clone works with Python alone (DD14). *(P6a: `serve` and the static serving are done, with a placeholder page; the committed build arrives with P6b.)*

**Accept:** API tests pass against the dev demo and a P2 fixture run; the Real-Use field-stripping test covers every endpoint; the OpenAPI types check passes.

#### P6b — Frontend (`frontend/`, React + TypeScript + Vite)
Stack, folder structure, tokens and theme: exactly as in brief C2, C3 and D1–D3. Fonts load locally (`@fontsource/inter`). Use one ECharts theme, one component system and one data layer. Build the shared components first: `KpiCard`, `StatusBadge`, `ChartCard`, `DataTable`, `InfoTooltip`, `EmptyState`, `PageHeader`, `FilterBar`, `ModeBanner`, `MockLlmBadge`, `DevDataBanner`.

**Shell:** brief A1–A3, A6–A8 and A11, with this sidebar: Home, Data Intake, Overview, Embedding Map, Routing and Triage, Review Queue, Sample Inspector, Budget and Impact, Data Hygiene, Decisions and History, Export and Reports, Research Results, Methodology and Help. Items marked (Phase 2) below are not built yet; don't show them in the sidebar.

**Pages and features for this branch** (brief IDs where they exist; *new* = not in the brief):

| Page | Build now | Notes |
|---|---|---|
| Home | B1.1, B1.2, **B1.4 raised to P1** ("Load demo" is the primary button), B1.3 | Feature 1. |
| Data Intake | B2.1 (**all DD4 formats**, not only CSV/parquet), B2.2, B2.3, B2.4, B2.5, B2.6, B2.7 | Feature 2. Includes the size guard (DD8) and the live-LLM confirmation with a call-count preview. |
| Overview | B3.1, B3.2, B3.3, B3.4, B3.5, B3.6, B3.9, B3.10, B3.13 [BENCH] | **B3.8 health score is dropped (DD13).** |
| Embedding Map | *new*: ECharts scatter of coordinates, coloured by given label, flagged points outlined and sized by fused score; filter by bucket and class; clicking a point opens the Sample Inspector (URL state) | Feature 4. Large-N sampling is done by the API. |
| Routing and Triage | B6.1, B6.2 (as a Sankey), B6.3, **plus "LLM calls used: X of N (Y%)" next to the hypothetical "send all N to the LLM"**, B6.6 [BENCH] | Feature 5. |
| Review Queue | B8.1, B8.2, B8.3, B8.6. **Available in both modes (DD12).** | |
| Sample Inspector | B9.1, B9.2, B9.3, B9.4, **B9.5 nearest neighbours raised to P1**, B9.6, B9.8; the mock/live LLM badge | Feature 3: the "why was this flagged?" card. |
| Budget and Impact | *new*: review-fraction slider (1–20%); Benchmark mode shows actual errors found, precision and recall; Real-Use shows estimated errors (labelled); fix-and-retrain accuracy chart with the DD9 holdout wording when there's no test split | Feature 6. |
| Data Hygiene | B4.1, B4.2, B4.3, B4.4, B4.6, B4.7 | Feature 8. |
| Decisions and History | B10.1, B10.2, B10.6. **Available in both modes (DD12).** | |
| Export and Reports | B11.1 (in the input's own format + CSV, all export policies and drop flags from P4), B11.2, B11.3, B11.4 (the P4 HTML report) | Feature 8. |
| Research Results | B12.1, B12.2, B12.3, B12.4, B12.5, B12.10, B12.11; reads `reports/full`; shows "results not available yet" for anything missing | Feature 7. |
| Methodology and Help | B13.1, B13.2 | |
| Detection Analysis, LLM Judge | (Phase 2) | Not built on this branch. |

- [x] MSW handlers serve the dev demo fixture so every page works in `npm run dev` without the pipeline (brief C7).
- [x] Error boundary per page; skeletons that match the final layout; no raw errors shown (brief C6, A7).
- [x] Banners: Real-Use info strip, Benchmark strip, "Development data (synthetic)" for the dev demo, "Mock LLM (placeholder)" on every mock rationale.

**Accept:**
- Vitest unit tests for formatters, colour maps and mode-gating; component tests for `StatusBadge`, `KpiCard` and the decision buttons.
- Playwright flows:
  1. load the demo → Embedding Map → click a flagged point → inspector → accept the suggestion → Export → download the corrected CSV;
  2. upload a P2 fixture → audit with live progress → Overview;
  3. in Real-Use mode, no page ever shows `true_label` or `is_noisy`;
  4. the demo works with the network blocked.
- Every page passes an axe accessibility check with no serious violations.

### P7 — Demo package
- [x] `scripts/build_demo.py --source ag_news --cache-dir .cache/embeddings [--llm-provider mock|groq --confirm-live]` runs the **single** demo cell (AG News, 20k subsample, `data_seed` 42, 20% asymmetric noise, seed 42) directly through the service layer, in Benchmark mode. It does **not** need `--grid-dir` or the full research grid; it needs only the post-fix estimator and the cached AG News embeddings (it extracts them if missing). Output: `demo/ag_news_asym20_seed42/` as a normal run directory (P1 layout), plus `demo/MANIFEST.json` recording the code commit, settings, cache keys, LLM source (live/mock) and build time. *(Code path built and tested with a stand-in provider; NOT yet run on real AG News data, by instruction. Build it with the commands in the final report.)*
- [x] **Development demo:** `build_demo.py --source synthetic` builds `demo/dev_synthetic/` from the synthetic smoke provider (known noise, mock LLM). Every page shows a visible "Development data (synthetic)" banner. It is never committed as the demo or presented as AG News. `datadoctor demo` loads `demo/ag_news_asym20_seed42` if it exists, otherwise the dev demo with its banner. *(Not committed: `demo/dev_synthetic/` is git-ignored; `datadoctor demo` builds it on first use, about 1–2 minutes, offline.)*
- [x] **Reproducibility check:** `build_demo.py --verify` rebuilds the demo from the cached embeddings and cached LLM responses into a temp dir. It checks that `scores.parquet`, `neighbours.parquet` and the bucket counts match the committed demo exactly, and coordinates within a small float tolerance. *(Tested on a stand-in build, including a live-answer replay with the network refused and a tamper check; the real demo's verify runs after the real build.)*
- [x] **No hard-coded results:** add a test that scans `app/` and `datadoctor/service.py` for numeric result literals in display code (metric values, percentages, counts shown to the user) and fails if any appear outside config/constants. *(`tests/test_p7_demo.py`: scans `frontend/src` display code, `datadoctor/service.py` and the API routers.)*
- [ ] Keep the demo under ~50 MB (parquet, float32 coordinates, no embeddings). Commit it via Git LFS if larger than GitHub's soft limits; otherwise commit it normally. *(Pending the real build; the dev demo is about 1 MB.)*
- [x] Bundle a small `demo/sample_inputs/` set (a ~1,500-row CSV slice and a fastText-format txt) for the live "audit your own file" part of the demo.
- [x] `datadoctor demo` runs `datadoctor serve` with the demo preloaded and opens the browser.
- [x] **Offline guarantee test:** with network access blocked and no API keys, the demo loads and every built page renders (Playwright flow 4 in P6b, plus an API-level test with a monkeypatched socket).

**Accept:** a fresh clone + `pip install -e ".[ui]"` + `datadoctor demo` works offline, **without Node installed**.

### P8 — Hardening
- [x] API errors return a friendly message and an error code; full tracebacks only in the server log. The frontend shows the friendly message with a next step.
- [ ] Structured logging to `runs/<run_id>/log.jsonl`. *(Skipped for speed, by instruction.)*
- [ ] Performance notes in `run.json` (rows/s per stage) and shown on the Pipeline page. *(`run.json` already records `performance_rows_per_s`; the Pipeline page view was skipped.)*
- [x] Windows path safety (the user develops on Windows): no colons in run ids or file names; `pathlib` everywhere.
- [x] README **Demo** section: install, `datadoctor demo`, and the presenter script (§5).
- [ ] Pin dependency versions (pandas, transformers, torch, sentence-transformers, numpy) to match the research machine before the real demo build; add a lock/constraints file. *(`constraints.txt` records this machine's versions; compare with the research machine and edit it before the real build.)*

**Accept:** the whole Python suite is green, smoke grid is unchanged, Vitest and Playwright pass, and the offline demo test passes.

### P9 — Final check
- [ ] Run every P2 fixture through the full flow (load → audit → review 3 decisions → export under each policy → report) in one integration test.
- [ ] Do the §5 demo script by hand and record any friction points in the end-of-WP report.

---

## 4. Order and dependencies
1. **P1 → P2 → P3 → P4** (the engine). These don't depend on the research runs and can start now.
2. **P5, P6** (product surfaces).
3. **P7:** everything except building the real AG News demo can be done now: the builder script, the dev demo, `--verify`, sample inputs and `datadoctor demo`. Building the real demo needs only the post-fix estimator and the cached AG News embeddings, **not** the full 90-cell grid. Do not run it on real data, and make no live LLM calls, until Nikhil says so. The live LLM batch is about 400 calls.
4. **P8, P9.**

---

## 5. Demo script (for the README)
1. `datadoctor demo` → Home → **Try the demo** (AG News, 20k samples, 20% injected label errors).
2. **Overview:** estimated vs. actual noise rate; label distribution; given-vs-suggested confusion heatmap.
3. **Routing and Triage:** how many samples were auto-flagged, sent to the LLM and auto-cleared; LLM calls used vs. sending all 20k; each bucket's true error rate.
4. **Embedding map:** flagged points sitting inside the "wrong" cluster; click one.
5. **Sample Inspector:** the "why flagged" card (three views, neighbours, LLM rationale); accept a suggestion and keep one original.
6. **Budget & impact:** reviewing the top 2% / 5% finds X real errors, and accuracy improves from A to B.
7. **Data Hygiene:** duplicates and leakage found in AG News.
8. **Export and Reports:** download the corrected CSV, change list and report; open the report.
9. **Data Intake:** upload `demo/sample_inputs/*.txt`, watch the pipeline run live, show the overview.
10. **Research Results:** the benchmark table with CIs, answering "does it actually work?" with the real numbers, whatever they are.

---

## 6. Research track (continues in parallel; tracked in IMPLEMENTATION_PLAN.md)
- Finish the post-fix AG News grid (90 cells) and report `eta_abs_error` per condition, cache hits and the `eta_calibration` figure.
- CIFAR-10 pre-flight (`--max-cells 1`). Extract the vision embeddings once (a Colab GPU is fine; copy the cache folder back). Then run **CIFAR-10N (30 cells) first**: it is the real-human-noise test and has the most value per hour of compute. Run CIFAR-10 synthetic (90 cells) after that. Both reuse the same cached embeddings. If CIFAR cells are slow, restrict budget curves to 3 of the 10 seeds while detection metrics use all 10, and document that.
- Re-aggregate and regenerate the figures. Then the Research Results page (P6b) shows the full 210-cell results.

## 7. Out of scope (Phase 2)
- All [P2]/[P3] items in the frontend brief that P6b doesn't list, including the Detection Analysis and LLM Judge pages, bulk actions, the command palette, run comparison and chart PNG downloads.
- Live auditing of image datasets in the UI, multi-user authentication and cloud deployment.
