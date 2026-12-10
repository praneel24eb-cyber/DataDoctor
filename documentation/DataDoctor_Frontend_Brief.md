# DataDoctor Frontend Brief

> Design source for P6 of `DataDoctor_DEMO_PLAN.md`. Where the two differ, the demo plan wins: Review Queue and Decisions work in both modes (DD12), B3.8 is dropped (DD13), and P6b lists exactly which items to build now.

```text
=====================================================================
DATADOCTOR - FRONTEND FEATURE LIST AND DESIGN BRIEF
=====================================================================

Purpose
-------
The current dashboard is a temporary Streamlit prototype: a file
upload box, two operating modes (Real-Use / Benchmark) and 3-4 charts.
It is being replaced by a proper React frontend that talks to a small
Python API (see Part C). This document lists the pages, features and
analytics a complete DataDoctor frontend should offer, the React
architecture notes, and an appearance brief (light theme,
professional, not flashy) that can be pasted into a coding agent as a
prompt.

How to read the feature list
----------------------------
Priority tags:
  [P1] must have - the core product experience
  [P2] should have - makes the dashboard feel complete
  [P3] stretch - polish / extra analytics

Mode tags:
  [REAL]   shown in Real-Use Mode (no ground truth exists)
  [BENCH]  shown only in Benchmark Mode (ground truth / experiment
           results exist)
  [BOTH]   shown in both modes

Golden rule: Real-Use Mode must NEVER show true_label, is_noisy,
oracle metrics or anything that assumes the labels are verified.
It may show only estimated quantities (for example the estimated
noise rate) and clearly label them as estimates. In the React
version this is enforced SERVER-SIDE: in Real-Use mode the API strips
those fields from every response, so hiding them in the UI is never
the only protection.

Data the backend exposes to the frontend (confirm column names in the repo)
-------------------------------------------------------------------
- Scores parquet from `datadoctor audit`: sample id, text, given
  label, per-view scores/percentiles (V1, V2, V3, V2_B), baseline
  scores, fused RRF score and percentile, route bucket
  (auto_flag / llm_judge / human_queue / auto_clear), ensemble
  suggested label, LLM suggested label / confidence / rationale.
- hygiene.csv: one row per (pair, issue): exact_dup, near_dup,
  cross_split_leak, label_conflict, with similarity and detection
  method.
- Run metadata: estimated noise rate and confident-joint matrix,
  router thresholds and mode, LLM usage (calls, cache hits, tokens,
  virtual cost), reference-pool status (per-class medoid tier),
  config, versions.
- Review decisions store (SQLite): append-only decisions per sample.
- Benchmark outputs (reports/full): method_results, routing_results,
  budget_curves, spearman, stats/summary, paired tests, LLM
  evaluation tables, figures, run manifests.

The React app never reads parquet, SQLite or CSV files directly. It
calls the Python API, which reads these files and returns JSON (see
Part C). The API, not the browser, enforces the Real-Use rule below.


=====================================================================
PART A - APPLICATION SHELL (applies to every page)
=====================================================================

A1 [P1][BOTH] Left sidebar navigation with icons and page names:
   Home, Data Intake, Overview, Data Hygiene, Detection Analysis,
   Routing and Triage, LLM Judge, Review Queue, Sample Inspector,
   Decisions and History, Export and Reports, Benchmark Explorer
   (BENCH only), Methodology and Help.

A2 [P1][BOTH] Top bar showing: project name, loaded dataset name,
   dataset fingerprint (short), current mode badge (Real-Use or
   Benchmark), run timestamp, and reviewer name field.

A3 [P1][BOTH] Mode switch with a short explanation of what each mode
   shows and hides. Real-Use mode shows a persistent info strip:
   "Ground truth is hidden. All noise figures are estimates."

A4 [P1][BOTH] Global filters that persist across pages: class,
   split (train/test), route bucket, suspicion range, decision
   status (unreviewed / confirmed / changed / dismissed / skipped).

A5 [P2][BOTH] Progress strip: reviewed / total in queue, changes
   made, remaining auto_flag items.

A6 [P1][BOTH] Tooltips (info icons) on every metric and chart title
   explaining the term in one or two plain sentences, for example
   "Suspicion percentile: 1.0 means the label looks the most likely
   to be wrong."

A7 [P1][BOTH] Friendly empty states, loading skeletons and clear
   error messages that say what to do. Example: if a CSV is uploaded
   where a scores parquet is expected, show "This looks like a raw
   dataset. Use Data Intake to run an audit, or upload the scores
   parquet produced by `datadoctor audit`."

A8 [P1][BOTH] State in the URL: filters, active tab, selected sample,
   sort order and queue position live in the URL query string, so any
   view can be bookmarked, shared with a teammate and survives a page
   refresh. UI preferences (table density, column visibility) are kept
   in local storage.

A9 [P2][BOTH] Keyboard shortcuts in review pages (next, previous,
   confirm, accept suggestion, skip) with a visible shortcut legend.

A10 [P3][BOTH] Global search / command palette (Ctrl+K): find a sample
   by id or text keyword, or jump to any page or action.

A11 [P2][BOTH] Toast notifications for saved decisions, exports and
   errors; confirmation dialogs for bulk or irreversible actions.

A12 [P2][BOTH] Breadcrumbs and back/forward navigation that work with
   the browser history (a React Router requirement, not an extra).


=====================================================================
PART B - PAGES AND FEATURES
=====================================================================

---------------------------------------------------------------------
B1. HOME (landing page)                                   [BOTH]
---------------------------------------------------------------------
B1.1 [P1] Short product statement: what DataDoctor does in two
     sentences, plus a three-step "how it works" strip:
     Upload -> Detect -> Review and Export.
B1.2 [P1] Static pipeline diagram: Dataset -> Embeddings (two
     backbones) -> Three detection views -> Rank fusion -> Router ->
     LLM judge / human queue -> Corrected dataset.
B1.3 [P2] Recent sessions list (dataset, date, number of samples,
     review progress) with a "resume" button.
B1.4 [P2] Quick-start buttons: "Load AG News demo audit" and
     "Upload my dataset".
B1.5 [P3] Version and environment panel (DataDoctor version,
     backbones used, LLM provider).

---------------------------------------------------------------------
B2. DATA INTAKE                                          [REAL]
---------------------------------------------------------------------
B2.1 [P1] Upload CSV / parquet / existing scores parquet, with
     drag-and-drop and accepted-format hints.
B2.2 [P1] Column mapping wizard: text column, label column, optional
     split column, optional ground-truth column (enables Benchmark
     mode). Auto-detect likely columns.
B2.3 [P1] Validation report before running: row count, number of
     classes, label distribution, missing values, empty or very long
     texts, label values out of range, invalid split values. Each
     issue shown as a warning card with a suggested fix.
B2.4 [P1] Data preview table (first 100 rows) and class balance bar.
B2.5 [P1] "Run audit" button with a stepper and progress bar for
     stages: embeddings, out-of-fold probabilities, views, fusion,
     hygiene, routing, LLM judge. Show elapsed time and cache hits.
B2.6 [P2] Audit options panel: noise-rate source (estimated),
     router mode, LLM provider (mock / live) with an explicit
     "I confirm live calls" checkbox, call budget and a planned-call
     and virtual-cost preview before starting.
B2.7 [P2] Degraded reference policy selector (no-reference prompt or
     send everything to the human queue) with a plain explanation.
B2.8 [P3] Dataset statistics: text length histogram, vocabulary
     size, duplicate rate preview.

---------------------------------------------------------------------
B3. OVERVIEW (executive summary)                          [BOTH]
---------------------------------------------------------------------
B3.1 [P1] KPI card row:
     - Total samples (train / test)
     - Number of classes
     - Estimated noise rate and estimated number of wrong labels
       (labelled "estimate")
     - Auto-flagged count
     - Sent to LLM judge
     - Human queue
     - Auto-cleared
     - Review progress (percent)
B3.2 [P1] Label distribution bar chart (given labels), with optional
     overlay of suspected-error counts per class.
B3.3 [P1] Suspicion score histogram with vertical lines for the
     router thresholds and coloured bucket regions.
B3.4 [P1] Route bucket composition (stacked bar or donut) with
     counts and percentages.
B3.5 [P1] Suspected error rate per class (horizontal bar chart) so
     the reader sees which classes are noisiest.
B3.6 [P1] "Given label -> suggested label" confusion heatmap among
     flagged samples: shows which classes are being confused.
B3.7 [P2] Top confusions table (for example "Business -> Sci/Tech:
     312 samples") that links to a pre-filtered queue.
B3.8 [P2] Data health score: a single 0-100 gauge combining
     estimated noise rate and hygiene issues, with an explanation of
     how it is computed.
B3.9 [P2] Auto-generated plain-language insights (rule based, not
     LLM): "Class X has the highest estimated error rate (n %)",
     "n samples have conflicting duplicate labels", "The LLM
     reference pool is degraded for class Y".
B3.10 [P2] Warning banners: degraded reference pool, estimated noise
     rate unusually high, many parse errors, test-split leakage found.
B3.11 [P3] Text length distribution of flagged vs unflagged samples.
B3.12 [P3] Most frequent words / n-grams among flagged samples vs the
     rest (horizontal bar chart pair).
B3.13 [BENCH][P1] Oracle strip: true noise rate, estimated noise rate
     and absolute error, plus AUROC / AUPRC / Precision@K of the
     fused score on this dataset.

---------------------------------------------------------------------
B4. DATA HYGIENE                                          [BOTH]
---------------------------------------------------------------------
B4.1 [P1] Summary cards: exact duplicates, near duplicates,
     cross-split leakage, label conflicts, samples affected, and the
     percentage of the dataset affected.
B4.2 [P1] Per-split breakdown table and stacked bar by issue type.
B4.3 [P1] Issue table (one row per pair and issue) with columns:
     issue, sample ids, splits, labels, similarity, detection
     method. Sortable, filterable, downloadable.
B4.4 [P1] Duplicate group viewer: pick a group id and see all member
     texts side by side with their labels highlighted when they
     differ.
B4.5 [P2] Similarity histogram for near-duplicate pairs with the
     calibrated threshold marked.
B4.6 [P2] Label-conflict explorer: pairs of near-identical texts with
     different labels, with one-click jump to the Sample Inspector.
B4.7 [P2] Leakage explorer: test samples that have a near copy in
     train, with a side-by-side view.
B4.8 [P2] Recommendation chips: "Remove exact duplicates",
     "Review label conflicts first" (recommendations only; nothing
     is changed automatically).
B4.9 [P3] Network or cluster graph of duplicate groups.

---------------------------------------------------------------------
B5. DETECTION ANALYSIS                                    [BOTH]
---------------------------------------------------------------------
B5.1 [P1] Per-view score distributions (V1 self-confidence, V2 k-NN
     disagreement, V3 cross-backbone, fused) as small-multiple
     histograms or violin plots.
B5.2 [P1] View agreement matrix: Spearman correlation heatmap
     between views, with a note on what low correlation means.
B5.3 [P1] Pairwise scatter of view percentiles (for example V1 vs
     V3), coloured by route bucket; click a point to open the
     sample.
B5.4 [P2] Overlap of the top 5 percent of each view (UpSet plot or
     Venn diagram) showing how many flagged samples are found by
     one, two or all three views.
B5.5 [P2] Disagreement explorer: table of samples where the views
     disagree most (spread = max minus min percentile).
B5.6 [P2] Fusion explanation panel: for a chosen sample, show each
     view's rank and the resulting reciprocal-rank contribution as a
     small stacked bar.
B5.7 [P2] Baseline comparison panel (if baseline scores exist):
     overlap of DataDoctor's top-K with Confident Learning, Deep
     k-NN and SimiFeat top-K.
B5.8 [P3] Sensitivity viewers for k and the RRF constant, if
     precomputed results exist.
B5.9 [P3] Class-wise score profile: mean suspicion per class and
     per view.
B5.10 [BENCH][P1] Detection quality: ROC curve, precision-recall
     curve, Precision@K and Recall@K curves for each view and for
     the fused score, using ground truth.
B5.11 [BENCH][P2] Score distributions split by clean vs noisy
     samples, per view.
B5.12 [BENCH][P2] Spearman matrices for clean vs noisy samples side
     by side (view independence).

---------------------------------------------------------------------
B6. ROUTING AND TRIAGE                                    [BOTH]
---------------------------------------------------------------------
B6.1 [P1] Router configuration summary: router mode, thresholds
     (auto-flag, auto-clear, disagreement gap), budget and actual
     coverage (routed / budget).
B6.2 [P1] Funnel chart: all samples -> auto_flag / llm_judge /
     human_queue / auto_clear.
B6.3 [P1] Scatter of V1 vs V2 (or three-view spread) percentiles
     with the bucket regions drawn.
B6.4 [P2] "What-if" threshold sliders: adjust thresholds and see
     live bucket counts (display only; applying requires a re-run).
B6.5 [P2] Bucket profile table: size, mean suspicion, class mix,
     mean text length, LLM agreement rate.
B6.6 [BENCH][P1] Per-bucket true noise rate (the key routing result)
     and routing precision / recall versus Top-B RRF and Random-B at
     equal size.
B6.7 [BENCH][P2] Router mode comparison (pairwise vs three-view
     spread) and a delta sweep chart.

---------------------------------------------------------------------
B7. LLM JUDGE                                             [BOTH]
---------------------------------------------------------------------
B7.1 [P1] Usage cards: calls made, cache hits, parse errors, input
     and output tokens, virtual cost, provider and model name.
B7.2 [P1] Reference pool panel: per-class medoid status (verified,
     relaxed, none), the medoid texts, and a banner if the pool is
     degraded.
B7.3 [P1] LLM outcome summary: confirmed the given label, suggested
     a different label, invalid or low-confidence response.
B7.4 [P1] Confidence histogram of LLM responses.
B7.5 [P2] Label change matrix: given label -> LLM label.
B7.6 [P2] Rationale browser: searchable list of LLM rationales with
     the sample text, given label and suggested label.
B7.7 [P2] LLM vs ensemble suggestion agreement chart.
B7.8 [P2] Call budget meter (used / maximum) and rate-limit status
     during a live run.
B7.9 [P3] Prompt viewer: show the exact prompt used for one sample
     (read-only), including prompt mode and template version.
B7.10 [BENCH][P1] LLM evaluation tables: clean-test classification
     accuracy (zero-shot and reference-assisted), per-class
     accuracy, confusion matrix, and LLM vs ensemble accuracy on
     routed corrupted samples with confidence intervals, harm rate
     on clean samples and the paired test result.

---------------------------------------------------------------------
B8. REVIEW QUEUE                                          [REAL]
---------------------------------------------------------------------
B8.1 [P1] Tabs per bucket (auto_flag, llm_judge, human_queue,
     auto_clear) with counts and per-tab progress.
B8.2 [P1] Sortable, filterable table with columns: id, text
     preview, given label, suggested label and source, confidence,
     suspicion percentile, bucket, hygiene flags, decision status.
B8.3 [P1] Row actions: open in inspector, confirm, accept
     suggestion, skip.
B8.4 [P2] Bulk actions with a confirmation dialog: accept all LLM
     suggestions above a chosen confidence, confirm all selected,
     dismiss selected.
B8.5 [P2] Saved filter presets (for example "High confidence LLM
     disagreements", "Conflicting duplicates").
B8.6 [P2] "Next unreviewed" button and queue position indicator.
B8.7 [P3] Reviewer assignment field for team use.

---------------------------------------------------------------------
B9. SAMPLE INSPECTOR                                      [BOTH]
---------------------------------------------------------------------
B9.1 [P1] Full text with a clean reading layout, sample id, split
     and hygiene flags.
B9.2 [P1] Label panel: given label, ensemble suggestion, LLM
     suggestion with confidence and rationale (in Benchmark mode,
     also true label and whether the sample is noisy).
B9.3 [P1] Per-view evidence: bar chart of V1, V2, V3 percentiles and
     the fused percentile, plus a one-line explanation such as "All
     three views rank this label in the top 3 percent".
B9.4 [P1] Decision buttons: confirm original, accept suggestion,
     choose another label, dismiss, skip; optional note field.
B9.5 [P2] Nearest neighbours: top similar samples with their labels,
     showing whether neighbours agree with the given label (if
     neighbour data is saved).
B9.6 [P2] Hygiene relationships: duplicates and conflicting copies
     of this sample.
B9.7 [P2] Decision history timeline for the sample (every decision
     ever made, with time and reviewer).
B9.8 [P2] Previous / next controls following the current queue
     order.
B9.9 [P3] Probability bars: out-of-fold class probabilities from
     each backbone.

---------------------------------------------------------------------
B10. DECISIONS AND HISTORY                                [REAL]
---------------------------------------------------------------------
B10.1 [P1] Summary cards: total decisions, labels changed,
      confirmed, dismissed, skipped.
B10.2 [P1] Decision log table (append-only history) with filters and
      search, showing original label, final label, source of
      suggestion, reviewer, note and time.
B10.3 [P2] Before / after label distribution chart.
B10.4 [P2] Change matrix: original label -> final label.
B10.5 [P2] Acceptance rates: how often reviewers accepted LLM
      suggestions vs ensemble suggestions.
B10.6 [P2] Undo / re-decide on a sample (adds a new decision; history
      is kept).
B10.7 [P3] Review pace chart (decisions per session) and estimated
      time remaining.

---------------------------------------------------------------------
B11. EXPORT AND REPORTS                                   [BOTH]
---------------------------------------------------------------------
B11.1 [P1] Export corrected dataset (CSV or parquet) with original
      label, final label, changed flag, decision and suggestion
      source. Original label columns are never modified.
B11.2 [P1] Export audit log (JSON) and hygiene table (CSV).
B11.3 [P2] Export preview: number of changes, label distribution
      before and after, and a warning if unreviewed flagged items
      remain.
B11.4 [P2] One-click audit report (HTML or PDF): summary KPIs, key
      charts, hygiene findings, LLM usage, decision summary, config,
      versions and data fingerprint.
B11.5 [P3] Download buttons for every chart as PNG and for every
      table as CSV.

---------------------------------------------------------------------
B12. BENCHMARK EXPLORER (research results)               [BENCH]
---------------------------------------------------------------------
B12.1 [P1] Experiment overview: datasets, noise types, noise rates,
      seeds, total cells and a completion tracker (done / pending
      per dataset), plus the run manifest viewer.
B12.2 [P1] Main results table: methods by noise condition showing
      mean with confidence interval, best value per column
      highlighted; metric selector (AUROC, AUPRC, Precision@5%,
      Recall@5%, F1).
B12.3 [P1] Detection vs noise rate line charts with confidence
      bands, faceted by dataset and noise type, one line per method.
B12.4 [P1] Real-noise results (CIFAR-10N) bar chart: aggregate,
      random and worst labels.
B12.5 [P1] Fusion ablation: single views vs pairs vs the full
      three-view fusion.
B12.6 [P2] k and RRF-constant sensitivity charts.
B12.7 [P2] View independence heatmaps (clean vs noisy).
B12.8 [P2] Routing results: precision by strategy at equal size and
      per-bucket noise rates.
B12.9 [P2] Review-budget curves: test accuracy recovered versus
      review budget for each ordering and repair mode, with random
      and oracle reference curves.
B12.10 [P2] Noise-rate estimation quality: scatter of estimated vs
      true noise rate, per noise type.
B12.11 [P2] Significance table: pooled paired comparisons against
      each baseline (mean difference, seed-level interval, wins and
      losses per seed, adjusted p-value) with a plain explanation
      and a note on what the test does and does not generalise to.
B12.12 [P2] LLM evaluation section (see B7.10).
B12.13 [P3] Cell drill-down: pick any (dataset, noise type, rate,
      seed) and open its per-method metrics, thresholds and timings.
B12.14 [P3] Compare two runs side by side.
B12.15 [P3] Download tables as Markdown, LaTeX and CSV; download
      figures as PNG and PDF.

---------------------------------------------------------------------
B13. METHODOLOGY AND HELP                                 [BOTH]
---------------------------------------------------------------------
B13.1 [P1] Plain-language explanation of each detection view,
      rank fusion and the router, with the pipeline diagram.
B13.2 [P1] Glossary: suspicion score, percentile, RRF, out-of-fold,
      confident joint, auto_flag, human_queue, review budget, etc.
B13.3 [P2] FAQ and "how to read this dashboard" guide, including a
      short note on limitations (text only, estimates are estimates,
      the LLM can be wrong).
B13.4 [P3] About page: project title, team members, mentor, and
      references.


=====================================================================
PART C - REACT ARCHITECTURE AND IMPLEMENTATION NOTES
=====================================================================

C1. Overall architecture
------------------------
Browser (React single-page app)  <-- JSON over HTTP -->  Python API
(FastAPI recommended, since DataDoctor is Python)  -->  parquet /
CSV / SQLite files, the review decision store, and the audit job
runner.

- The browser never touches files directly. All data comes from the
  API, paginated and filtered on the server.
- A single command (for example `datadoctor serve`) should start the
  API and serve the built React app as static files, so users do not
  need Node installed to run the product. During development, run
  the Vite dev server with a proxy to the API.
- Heavy analytics are precomputed by `datadoctor audit` and stored;
  the API only reads and reshapes them. Do not recompute models in a
  request handler.

C2. Suggested frontend stack
----------------------------
- React 18+ with TypeScript, built with Vite.
- Routing: React Router (one route per page in Part B, query-string
  state as in A8).
- Server state: TanStack Query (caching, loading and error states,
  background refetch, optimistic updates for review decisions).
- Local UI state: Zustand (or React context for small things).
- Tables: TanStack Table plus TanStack Virtual. Use server-side
  pagination, sorting and filtering for the review queue and issue
  tables; virtualise long lists.
- Charts: ECharts (echarts-for-react) with ONE shared light theme
  object. It handles heatmaps, histograms, line charts with bands,
  Sankey and large scatter plots on canvas. Downsample or bin
  scatter plots above ~20,000 points (the API can return a binned or
  sampled version).
- UI components: Tailwind CSS with shadcn/ui (Radix primitives)
  restyled with the design tokens in Part D, plus Lucide icons.
- Forms and validation: React Hook Form with Zod schemas.
- Tooling: ESLint, Prettier, Vitest and React Testing Library for
  unit tests, Playwright for a few end-to-end flows, and MSW (mock
  service worker) so the UI can be developed and tested against
  fixture data without running the pipeline.

(Any equivalent stack is fine, but keep one charting library, one
component system and one data-fetching layer for the whole app.)

C3. Suggested project structure
-------------------------------
  frontend/
    src/
      api/          typed API client and TanStack Query hooks
      components/   shared UI (KpiCard, StatusBadge, ChartCard,
                    DataTable, InfoTooltip, EmptyState, ...)
      charts/       chart wrappers and the shared ECharts theme
      pages/        one folder per page in Part B
      layouts/      app shell (sidebar, top bar, mode banner)
      state/        filters, mode, reviewer name
      styles/       tokens.css and Tailwind config
      lib/          formatters, colour maps, constants
      mocks/        MSW handlers and demo fixtures
  backend/ (or datadoctor/api/)
    FastAPI app, routers per page group, pydantic response models

Generate TypeScript types from the API's OpenAPI schema so the
frontend and backend cannot drift apart.

C4. API endpoints the frontend needs (suggested)
------------------------------------------------
Sessions / data intake
  POST /api/datasets/upload              upload file, return preview
  POST /api/datasets/{id}/validate       column mapping + validation
  POST /api/audits                       start an audit job
  GET  /api/audits/{job_id}/events       progress stream (SSE) or
                                         polling endpoint
  GET  /api/sessions                     recent sessions
Overview and analytics (all accept the global filters)
  GET  /api/{ds}/summary                 KPI cards, estimates, health
  GET  /api/{ds}/distributions           label, score, text-length
  GET  /api/{ds}/confusions              given -> suggested matrix
  GET  /api/{ds}/hygiene/summary and /hygiene/issues
  GET  /api/{ds}/views/correlations and /views/scatter
  GET  /api/{ds}/routing/summary and /routing/scatter
  GET  /api/{ds}/llm/usage, /llm/reference-pool, /llm/outcomes
Review workflow
  GET  /api/{ds}/queue?bucket=&sort=&page=&filters...
  GET  /api/{ds}/samples/{sample_id}     full inspector payload
  POST /api/{ds}/decisions               append a decision
  GET  /api/{ds}/decisions               history, summary
  GET  /api/{ds}/export?format=csv|parquet and /export/audit-log
  POST /api/{ds}/report                  build HTML/PDF report
Benchmark mode
  GET  /api/benchmark/overview, /results, /routing, /budget-curves,
       /significance, /llm-eval, /manifests

All list endpoints: server-side pagination, sorting, filtering and a
total count. In Real-Use mode, every response omits true_label,
is_noisy and oracle metrics.

C5. Long-running audit jobs
---------------------------
The audit (embeddings, probes, views, fusion, hygiene, router, LLM)
can take minutes. The UI should: start a job, show a stepper with the
current stage and percentage, stream progress (SSE or polling every
1-2 s), allow cancelling, survive a page refresh (re-attach to the
running job by id), and show cache-hit information. Live LLM runs need
the explicit confirmation checkbox from B2.6, and the planned call
count and virtual cost must be shown before the job starts.

C6. Performance and robustness
------------------------------
- Debounce filter and search inputs; keep previous data visible while
  new data loads (no layout jumps).
- Virtualise tables; render only visible rows.
- Lazy-load heavy pages and chart code (route-level code splitting).
- Use optimistic updates for review decisions, with rollback and an
  error toast if the API call fails.
- Error boundaries per page so one failed chart never blanks the app.
- Show friendly messages for API errors; never show raw stack traces.

C7. Testing and demo data
-------------------------
- Ship a demo fixture (a small AG News audit) so every page works
  with no pipeline run, in the dev server and in tests.
- Unit-test formatters, colour maps and mode-gating logic; component
  test the status badge, KPI card and decision buttons; write
  Playwright flows for: upload -> audit -> review a sample -> export,
  and Real-Use mode never shows ground-truth fields.
- Add a test on the API side that asserts Real-Use responses contain
  no true_label / is_noisy fields.

C8. Accessibility and browser support
-------------------------------------
Keyboard-operable controls with visible focus outlines, semantic
HTML, ARIA labels on icon buttons and chart containers, WCAG AA
colour contrast, and a text table alternative ("view as table") for
the main charts. Support current Chrome, Edge, Firefox and Safari.


=====================================================================
PART D - APPEARANCE AND THEME BRIEF
=====================================================================

D1. Paste-ready prompt for a coding agent
-----------------------------------------
"Build the DataDoctor frontend as a clean, professional single-page
React application (TypeScript, Vite, Tailwind CSS, shadcn/ui
components, TanStack Query and TanStack Table, ECharts for charts,
Lucide icons) backed by a Python API, with a LIGHT theme only. The look should be
calm, modern and trustworthy, similar to a polished data-quality or
MLOps tool used by analysts: plenty of white space, restrained
colour, crisp typography and consistent components. It must not look
playful or flashy: no neon colours, no gradients, no glow or
glassmorphism, no emojis in the interface, no animated
backgrounds, and no dark mode.

Layout: a slim left sidebar for navigation with simple line icons
and page names, a thin top bar with the project name, dataset name,
mode badge and run information, and a spacious content area with a
maximum width of about 1400 px. Each page starts with a clear title,
a one-line description, and a row of KPI cards, followed by
well-spaced sections in white cards with a 1 px light-grey border and
a very subtle shadow, 10 px corner radius and 20-24 px padding.

Colour palette: page background very light grey-blue (#F6F8FB);
cards white (#FFFFFF); borders #E3E8EF; primary text #1F2937;
secondary text #6B7280; primary accent deep navy (#0B2A5B) for
headings, active navigation and primary buttons; secondary accent
muted blue (#2F6FB5) for links and chart highlights. Use a small set
of muted status colours only for meaning: red #C0392B for
auto-flagged / likely wrong, amber #D9822B for human review, blue
#2F6FB5 for LLM judge, green #2E8B57 for auto-cleared / healthy,
neutral grey #9AA5B1 for skipped / unknown. Use each colour for the
same meaning everywhere (bucket badges, chart series, table chips).

Typography: Inter (fallback: Source Sans 3, system sans-serif).
Page title 28-30 px semibold; section titles 18-20 px semibold;
body 14-15 px; captions and axis labels 12 px in secondary grey.
Use tabular numerals for numbers in KPI cards and tables. Numbers in
KPI cards are large (28-32 px) with a small grey label above and an
optional small trend or note below.

Components: KPI cards in a single aligned row; rounded status
badges (pill chips) for route buckets and decisions; tables with a
light header row, subtle row dividers, no heavy zebra striping,
compact row height, sticky header, and in-cell progress bars for
scores; primary buttons solid navy with white text, secondary
buttons white with a navy outline, destructive actions in muted red;
inline info icons with tooltips next to metric names; tabs with a
thin navy underline for the active tab; consistent empty-state
cards with a simple icon and one helpful sentence.

Implementation of the look: define all colours, radii, spacing and
shadows once as CSS variables / Tailwind theme tokens (tokens.css)
and use only those tokens in components; restyle the shadcn/ui
primitives with them so no component keeps its default look. Build
a small shared component library (KpiCard, StatusBadge, ChartCard,
DataTable, InfoTooltip, EmptyState, PageHeader, FilterBar) and reuse
it on every page so pages are consistent by construction.

Charts: one shared ECharts theme object for all charts: white background,
very light grey horizontal gridlines only, no chart borders, axis
labels and titles in grey 12-13 px, legends placed above or to the
right, rounded or flat bars, 2 px lines, and the muted palette above
with at most six categorical colours. Always label axes and units,
add a short caption under each chart saying what it shows, and show
confidence intervals as light translucent bands.

Mode cues: Real-Use mode shows a subtle navy badge and a thin
info strip stating that ground truth is hidden and figures are
estimates. Benchmark mode shows a subtle teal-grey badge and a
strip stating that results use ground truth. The rest of the design
is identical in both modes.

Behaviour and polish: keep animations to simple fades under 150 ms;
use skeleton loaders while data loads and a stepper with a progress
message for long operations; keep filters, sort order and selection
in the URL; keep consistent 8 px spacing increments; keep
contrast at WCAG AA or better; make tables and charts responsive;
add clear focus outlines for keyboard users; never show raw
exceptions to the user, only friendly messages with a next step."

D2. Suggested tokens.css (CSS variables, mapped into tailwind.config)
---------------------------------------------------------------------
:root {
  --bg-page:        #F6F8FB;
  --bg-card:        #FFFFFF;
  --border:         #E3E8EF;
  --text-primary:   #1F2937;
  --text-secondary: #6B7280;
  --accent-navy:    #0B2A5B;
  --accent-blue:    #2F6FB5;
  --status-flag:    #C0392B;   /* auto_flag, likely wrong   */
  --status-human:   #D9822B;   /* human_queue               */
  --status-llm:     #2F6FB5;   /* llm_judge                 */
  --status-clear:   #2E8B57;   /* auto_clear, healthy       */
  --status-neutral: #9AA5B1;   /* skipped, unknown          */
  --radius-card:    10px;
  --radius-button:  8px;
  --shadow-card:    0 1px 2px rgba(16, 24, 40, 0.05);
  --font-sans: "Inter", "Source Sans 3", system-ui, sans-serif;
}
Load the font locally (for example with @fontsource/inter) so the app
works offline. Set color-scheme: light on the root element.

D3. Design tokens (values; implemented once in tokens.css above)
------------------------------------------
Spacing scale: 4, 8, 12, 16, 24, 32 px
Card radius: 10 px   Button radius: 8 px   Chip radius: 999 px
Card border: 1 px solid #E3E8EF
Card shadow: 0 1px 2px rgba(16, 24, 40, 0.05)
Chart palette (in order): #0B2A5B, #2F6FB5, #6FA3D9, #2E8B57,
                          #D9822B, #C0392B, #9AA5B1
Bucket colours: auto_flag #C0392B | llm_judge #2F6FB5 |
                human_queue #D9822B | auto_clear #2E8B57

D4. Consistency with the project presentation
---------------------------------------------
The EL Phase-I deck uses navy (#002060) and dark red (#C00000) on a
white background. The navy primary above keeps the dashboard visually
consistent with the deck; use the red sparingly, only for "likely
wrong / flagged" meaning.

D5. Things to avoid
-------------------
- Dark mode, neon or saturated colours, gradients, glow effects.
- Emojis or cartoon icons in the interface.
- More than two font families.
- Full-width walls of text; use cards and short captions instead.
- Different colours for the same bucket on different pages.
- Charts without titles, axis labels or captions.
- Showing ground truth in Real-Use mode, ever.
- Unstyled default component-library looks (default Material or
  Bootstrap appearance): always restyle with the tokens.
- Layout jumps while data loads; use skeletons that match the final
  layout.

D6. Suggested build order
-------------------------
1. API skeleton (FastAPI) serving demo data, with Real-Use field
   stripping and its test; OpenAPI types generated for the frontend.
2. Frontend foundation: Vite + TypeScript project, tokens, app shell
   (sidebar, top bar, mode banner), shared components, shared chart
   theme, MSW demo fixtures.
3. Core reviewer workflow: Overview, Review Queue, Sample Inspector,
   Decisions, Export.
4. Data Intake with validation, audit job runner and progress stepper.
5. Hygiene, Detection Analysis, Routing and LLM Judge pages.
6. Benchmark Explorer and report generation.
7. Methodology/Help page, accessibility pass, Playwright flows and
   final visual polish.

=====================================================================
END OF DOCUMENT
=====================================================================
```
