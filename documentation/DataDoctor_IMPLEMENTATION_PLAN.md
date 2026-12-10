# DataDoctor — Implementation Plan for Codex

> **How to use this file.** Put it at the repository root as `IMPLEMENTATION_PLAN.md`. Work through the work packages (WP) **in order**. Each WP has a goal, exact file-level changes, and acceptance criteria. Do not start a WP until the previous one's acceptance criteria pass. Tick the checkboxes in this file as you go and commit the updated file with each WP.
>
> The authoritative research spec is `documentation/datadoctor_prd_agent_technical_specification (1).md` (referred to below as **the PRD**). Where this plan and the PRD disagree, this plan wins. Every such case is listed in §2 "Decisions already made".

---

## 0. Rules for the agent (read first, apply to every WP)

1. **Preserve the architecture.** Keep the extraction → detection → fusion → routing → evaluation layering and the `DatasetArtifact` contract (`datadoctor/schema.py`). No detector, baseline, fusion method or router may load raw data itself.
2. **Train/test isolation is non-negotiable.** Test data must never influence detector training, preprocessing fits (including *unsupervised* fits such as TF-IDF/SVD), OOF, k-NN graphs, scoring, fusion, routing, or any threshold or hyperparameter selection. Test data may be read only by these explicitly designated procedures: (a) the hygiene scanner, (b) budget-curve retraining evaluation, (c) the WP3 E1 clean-test LLM evaluation, which is isolated from detector development and whose results never feed back into any detector, router or threshold choice, and (d) `DatasetArtifact.validate()` invariant checks, which only assert and never compute anything downstream.
3. **Score convention.** Higher score = more suspicious. Rank 1 = most suspicious. Percentile `u = 1.0` = most suspicious. Never invert this in new code.
4. **AGPL isolation.** `cleanlab` may only be imported lazily inside `datadoctor/baselines/cleanlab_wrap.py`.
5. **No network in tests.** Unit and integration tests must pass offline. Use the `mock` LLM provider and synthetic artifacts. Anything that needs downloads gets `@pytest.mark.network` and is skipped when deps or network are absent.
6. **Never overwrite original labels** in product code paths. Repairs and reviewer decisions are stored separately and applied only at export.
7. **Keep the smoke path green.** After every WP, run:
   ```bash
   python -m pytest -q
   python benchmarks/run_grid.py --smoke-test --output-dir reports/smoke
   python benchmarks/run_budget_curve.py --smoke-test --output reports/smoke/budget_curves.csv
   python benchmarks/make_figures.py --results reports/smoke/grid_results.csv --budget-curves reports/smoke/budget_curves.csv --output-dir reports/smoke/figures
   ```
   (Once WP2 replaces these entry points, run the new smoke commands listed there instead.)
8. **One WP per branch/PR.** Small commits. Every bug fix ships with a regression test that fails before the fix.
9. **Don't delete existing tests.** If an existing test encodes buggy behaviour, change it and explain why in the commit message.
10. **Don't invent results.** Never hard-code or assert a particular research outcome (detector rankings, AUROC levels, routing precision, significance) in code or tests. Experiments must report whatever happens. Never fabricate benchmark results, API usage, model outputs or statistical findings.
11. **Verify before changing.** Before modifying a file, inspect it and confirm that the issue listed here still exists. If it doesn't, note that in the WP report and move on. Do not rewrite working algorithms just to restructure them; extend or refactor only where a task requires it.
12. **No silent methodology changes.** Any deviation from the PRD must be listed in §2 (or added there) with its justification, and mentioned in the README.
13. **Long runs must be cheap to resume.** Long-running work uses caching, resumability, atomic writes and progress reporting. Never redo completed embedding extraction or benchmark cells.
14. **"It runs" is not "it's done".** Validate output shapes, metric bounds, data isolation and determinism before marking a WP complete. Do not continue past a failing acceptance criterion; find and fix the cause, or stop and report it.
15. **End-of-WP report.** At the end of each WP, report: files created, modified and deleted; problems fixed; tests added and their results; existing tests and smoke workflows run; acceptance criteria passed or failed; and remaining known issues.

---

## 1. Verified current state

Verified by unpacking the repo and running the suite (Python 3.13, CPU torch).

**Tests:** 62 collected, 60 pass, 2 fail. Both failures are `ModuleNotFoundError: datasets` in `tests/test_phase1_loaders_and_cache.py` (AG News loader). These are environment failures, not logic failures.

**Smoke workflows:** all three run, but the synthetic data is so separable that AUROC/AUPRC ≈ 1.0. That proves the code runs; it says nothing about how well detection works.

**Confirmed bugs (each reproduced with a script):**

| # | Where | Bug | Evidence |
|---|---|---|---|
| B1 | `benchmarks/run_grid.py::_full_cell` | Passes `artifact.estimated_noise_rate` (default `0.10`) to metrics. The Confident Joint estimate is never computed in the grid path. | At true η=0.40, F1 reported 0.400 using the default vs 0.703 at the correct rate |
| B2 | `hygiene/scanner.py::calibrate_neardup_threshold` | Only evaluates the ground-truth pairs, so FP is always 0 and it always returns the **lowest** candidate threshold | Returns 0.90 regardless of data |
| B3 | `hygiene/scanner.py::scan_dataset_hygiene` | Crashes when `n_total <= k_mutual` | `ValueError: kth(=14) out of bounds (10)` on 10 samples |
| B4 | `hygiene/scanner.py` | Exact (SHA-1) duplicates occupy top-k slots *before* filtering, which pushes real near-duplicates out of the mutual-kNN check | Code inspection |
| B5 | `hygiene/scanner.py` Pass 3 | `if split differs … elif labels differ` makes the issues exclusive: a cross-split pair with conflicting labels is reported only as leakage | Code inspection |
| B6 | `io/loaders.py::load_from_dataframe` | Integer labels are used raw. Labels `{1,2,3,4}` produce label 4 with only 4 classes (out of range). | Reproduced |
| B7 | `io/loaders.py::load_from_dataframe` | Custom (real-use) data sets `true_labels = given_labels` and `is_noisy = zeros`, which falsely asserts the data is clean | Code inspection |
| B8 | `extractors/text.py` | TF-IDF+SVD is fit on train **and test** texts | Code inspection |
| B9 | `run_grid.py::_attach_benchmark_embeddings` | Extracts Backbone C for every cell, although the docstring says "only when IDN requests it" | Code inspection |
| B10 | `run_grid.py::_full_cell` | Runs only fused RRF. No individual views, no baselines, no k/κ ablations, no budget curves. Config values `knn_k_ablations` and `rrf_k_ablations` are never read. | Code inspection |
| B11 | `evaluation/budget_curve.py::llm_priority_order` and `llm_relabel` branch | "Accepted LLM" does not require `llm_label != given_label` (the PRD requires disagreement) | Code inspection |
| B12 | `router/llm_judge.py::_parse_response` | A parse failure returns `class_names[0]`, so the label maps to class 0 instead of −1 | Code inspection |
| B13 | `router/llm_judge.py::extract_clean_medoids` | Silently falls back to all class samples when no clean candidates exist | Code inspection |
| B14 | `router/sqlite_cache.py` | Primary key `(sample_sha1, medoids_hash, model_id, prompt_mode)` has no prompt-template or temperature version, so stale responses survive prompt edits | Code inspection |
| B15 | `configs/llm.yaml`, `configs/backbones.yaml` | Never read by any code. No rate limiting, no cost accounting. Gemini token counts are hard-coded to 0. | `grep` |
| B16 | `benchmarks/make_figures.py` | Averages over everything except `noise_type`, so datasets and noise rates are mixed together | Code inspection |
| B17 | `detectors/v2_knn.py::build_knn_index` | When fewer than k valid neighbours exist, pads by repeating the last neighbour | Code inspection |
| B18 | `schema.py` | `DatasetArtifact` has no construction-time validation | Code inspection |
| B19 | `evaluation/bootstrap.py` + planned stats | **Statistical trap:** a paired Wilcoxon over 5 seeds has a minimum two-sided p-value of **0.0625**, so it can never reach p < 0.05 | `wilcoxon(n=5, all positive).pvalue == 0.0625` |
| B20 | `run_grid.py` | AG News draws a different 20k subsample per seed, which confounds data-sampling variance with noise variance and forces 5× embedding extraction | Code inspection |
| B21 | `run_grid.py` smoke path | `_run_smoke_cell` is a separate code path from `_full_cell`, so the smoke test does not exercise the real runner | Code inspection |

**Implemented and sound (do not rewrite):** noise injectors (exact counts, NaN-safe IDN, CIFAR/AG asymmetric maps), OOF L-BFGS engine, V1/V2/V3, RRF + `mean_percentile` + `rrf_v1_v3` + `rrf_v1_v2B_v3`, Confident Joint estimator, the three baselines, the router cascade (equivalent to the PRD's if/elif order because τ_low < τ_high), metrics, the CIFAR-10N loader (sets `is_noisy` from human labels correctly), SQLite cache, and the mock LLM.

---

## 2. Decisions already made (do not re-ask)

| ID | Decision | Rationale |
|---|---|---|
| D1 | **Fix the AG News data subsample seed** with a new config key `datasets.ag_news.data_seed: 42`. The cell `seed` controls noise injection and CV folds only. | Isolates noise variance, makes embeddings cacheable across seeds (fixes B20). Record `data_seed` in the manifest. |
| D2 | **Report F1 at both η̂ and true η.** `f1_at_estimated_noise_rate` uses the Confident Joint η̂. `f1_at_true_noise_rate` is an oracle reference. Also log `eta_hat`, `eta_true`, `eta_abs_error`. | Fixes B1 transparently and evaluates the η̂ estimator itself, which the router depends on. |
| D3 | **Use 10 seeds, and the seed is the independent unit for significance** (see WP4). Set `random_seeds: [42..51]` and `real_noise_grid.cv_seeds: [42..51]`, giving 210 cells. Per-condition results get mean ± 95% t-CI and **no per-condition p-values**. Pooled tests average over conditions *within each seed* first, then test across seeds with an exact sign-flip permutation test. | B19: with 5 seeds, both a paired Wilcoxon and a seed-clustered sign-flip test have a minimum two-sided p of 0.0625 (verified), so 5 seeds can never show significance. Treating 45 condition × seed cells as independent would be pseudo-replication, because conditions share the seed's data, folds and noise RNG stream. With 10 seeds the minimum p is ≈ 0.002. The extra seeds are cheap because D1 lets embeddings be cached and reused: each new cell only costs OOF, scoring and budget-curve retraining. |
| D4 | **LLM-confirmed samples are demoted** in `π_llm`. If the LLM agrees with the given label (conf ≥ 0.60), the sample goes to the end of the repair order instead of being ensemble-relabelled. Expose `llm_confirmed_policy: "demote" \| "ignore"` with default `"demote"`. Also run `"ignore"` once so the ablation is visible. | The LLM call has said the label is probably fine, so spending repair budget on it wastes the call. This is a deliberate extension of the PRD; document it in the README. |
| D5 | **Routing comparisons use equal sample counts.** Disagreement routing may route fewer than B samples. Top-B RRF and Random-B must use the same `n_routed` that disagreement actually produced. Also report "Top-B RRF excluding auto_flag". | Otherwise the comparison measures how many samples were selected, not how well they were selected. |
| D6 | **Live LLM calls are opt-in.** All runners default to `--provider mock`. Live calls need `--provider groq|gemini --confirm-live`. LLM cells are a configured subset (§WP3), not the full grid. | Free-tier rate limits and the user's quota. |
| D7 | **Smoke and full share one code path** (fixes B21). Smoke differs only in its artifact provider (synthetic) and a tiny config. | The smoke test must exercise the real runner. |
| D8 | **Custom CSV data without a ground-truth column has `true_labels=None, is_noisy=None`.** An optional `true_label_col` enables benchmark mode. | Fixes B7. Real-use mode must never pretend labels are verified. |
| D9 | **Add a three-view spread router as a variant. Keep the PRD's V1/V2 router as the reference.** `router_mode: "pairwise_v1v2" \| "spread3"`. The spread is `D(i) = max(u_V1,u_V2,u_V3) − min(u_V1,u_V2,u_V3)`. `spread3` routes an item when `u_rrf ≥ 0.85`, `D(i) ≥ δ` (default 0.30) and the item is not `auto_flag`, then caps at B = 2% by fused score. Neither mode ever pads the budget: if fewer candidates qualify, fewer are routed, and the actual coverage is reported. Run both modes in WP2/WP3, plus a δ sweep {0.20, 0.25, 0.30, 0.35} for `spread3`. | The PRD router only looks at V1 vs V2, which share Backbone A, so it ignores V3 (the independent backbone) and may route very few samples at low η. Making `spread3` the default without evidence would be a silent methodology change (rule 12), so both are measured. Pick a default only after the WP7 results are in, using a validation seed rather than the reported seeds (see WP4). |
| D10 | **Tier-3 medoid fallback uses no references.** If no class gets a Tier-1 or Tier-2 verified medoid, the judge uses a reference-free prompt (`prompt_mode="blind_noref"`). Unverified samples are never shown to the LLM as "verified reference examples". | Showing possibly mislabelled samples as verified references could bias the judge toward the noise. |
| D11 | **CIFAR sweep cost is limited to three seeds.** For CIFAR datasets, compute default-parameter detection metrics, routing, and pooled significance from all ten seeds; compute k/κ sweeps and budget curves only for seeds 42–44. Aggregate tables must derive and report each group's actual seed count. | Retains the planned ten-seed independent units for headline results and significance while controlling the cost of secondary sweeps. |

### Deviations/Fixes

- **Confident Joint calibration (2026-12-10):** Correct `estimate_confident_joint_and_noise_rate` to exclude samples below every class threshold, rescale each confident-joint row to that given-label class count, normalize to a joint distribution, and estimate `eta_hat = 1 - trace(C_normalized)`. The four-class Gaussian regression test passes (clean accuracy 0.941, true noise 0.201, corrected estimate 0.223); the previous calculation gives 0.246 and misses the test's ±0.03 bound.
- **Shared embedding cache (2026-12-10):** Add a shared default at `<repo>/.cache/embeddings`, overridable by `DATADOCTOR_CACHE_DIR` or `--cache-dir`; use a warning-bearing legacy output-local fallback. Record resolved path and per-backbone hits/misses in manifests. `reports/full/` completed 90 AG News cells with 5,940 method rows using the corrected estimator. **pre-fix AG News outputs unavailable; comparison not performed**. No old run values were reconstructed. The mock LLM run, aggregation, and figure generation completed; CIFAR-10 is limited to the requested one-cell pre-flight.
- **SimiFeat-R ranking score (2026-12-10):** The prior implementation was algebraically identical to V2's weighted disagreement score: on AG News asymmetric 10%, seed 42, score correlation was 0.9999999999999793 and max absolute difference was 2.61e-7. Replace it with the paper's cosine similarity between the k-NN soft-label vector and the given-label one-hot vector, expressed as `-log(cosine)` so higher scores mean more suspicious. Added a regression test and recomputed only the 450 SimiFeat-R rows (five k values across 90 AG News cells) from cached embeddings; statistics and figures were regenerated. At default k=15/κ=60, mean AUROC/AUPRC/Precision@5%/Recall@5%/F1@η̂ changed from 0.9238/0.7684/0.8139/0.2370/0.7628 to 0.9290/0.7807/0.8262/0.2408/0.7728.

---

## 3. Work packages

### WP0 — Environment and test hygiene
- [x] In `tests/test_phase1_loaders_and_cache.py`, guard the two AG News tests with `pytest.importorskip("datasets")` and mark them `@pytest.mark.network`.
- [x] Register `network` and `slow` markers in `pyproject.toml` under `[tool.pytest.ini_options]`. Make `addopts = "-m 'not network and not slow'"` the default, and document `pytest -m network` for the full set.
- [x] Add `datasets` to the `dev` extra so `pip install -e ".[dev]"` gives a complete test environment.
- [x] Add a minimal GitHub Actions workflow (`.github/workflows/tests.yml`) that installs CPU torch and runs `pytest -q` plus the smoke commands.

**Accept:** `python -m pytest -q` is fully green offline. With `datasets` installed and network on, `pytest -m network` passes.

---

### WP1 — Correctness fixes (P0)

#### 1.1 Confident Joint η̂ in the benchmark path (B1, D2)
- In the runner's scoring step (currently `_prepare_scores`), after computing `oof_probs["A"]`, call `estimate_confident_joint_and_noise_rate(train_labels, oof_probs["A"])`. Set `artifact.estimated_noise_rate` and store the confident-joint matrix in `artifact.meta["confident_joint"]`.
- In `evaluation/metrics.py::evaluate_detection_metrics`, add an optional `true_noise_rate` argument. When given, also emit `f1_at_true_noise_rate`. Keep the `f1_at_noise_rate` alias pointing at the η̂ version for compatibility.
- Emit `eta_hat`, `eta_true` (`is_noisy.mean()`), and `eta_abs_error` per cell.
- **Test:** a synthetic artifact with 40% symmetric noise must produce `eta_hat` well above 0.10 (assert > 0.25 on a separable fixture), and the metric row must use it.

#### 1.2 Near-duplicate threshold calibration (B2)
Rewrite `calibrate_neardup_threshold`:
```python
@dataclass
class NearDupCalibration:
    threshold: float
    f1: float
    precision: float
    recall: float
    table: pd.DataFrame  # one row per candidate threshold: tp, fp, fn, precision, recall, f1

def calibrate_neardup_threshold(
    embeddings: np.ndarray,
    ground_truth_pairs: set[tuple[int, int]],
    sha1_hashes: np.ndarray | None = None,
    k: int = 15,
    mutual: bool = True,
    threshold_candidates: np.ndarray | None = None,  # default np.linspace(0.85, 0.995, 30)
) -> NearDupCalibration: ...
```
- Generate **predicted** pairs with the same candidate generator the scanner uses (shared helper, see 1.3): mutual k-NN pairs, excluding SHA-1-identical pairs, with similarity ≥ the threshold.
- TP = predicted ∩ GT. FP = predicted − GT. FN = GT − predicted. Ground-truth pairs that never appear in the candidate graph count as FN at every threshold.
- Pick the max-F1 threshold. Break ties toward the **higher** threshold, which is more conservative.
- Add `hygiene/synthetic_dups.py::make_text_near_duplicates(texts, n_pairs, seed)`. It creates perturbed copies (case changes, punctuation and whitespace edits, 1–2 word drops or swaps, a short appended suffix) and returns `(augmented_texts, gt_pairs)`. Split the GT pairs 50/50 into calibration and held-out sets, calibrate on one, and report on the other.
- **Tests:** (a) plant a non-duplicate pair with similarity 0.95 and a GT pair at 0.98; the chosen threshold must be > 0.95 and FP must be counted (> 0 at low thresholds). (b) Held-out F1 is reported separately from calibration F1.

#### 1.3 Scanner robustness and actionable output (B3, B4, B5)
- Extract a shared `_mutual_knn_candidates(embeddings, sha1_hashes, k)` helper used by both the scanner and calibration:
  - `k_eff = min(k, n_total - 1)`. If `n_total < 2`, return no pairs.
  - Before top-k selection, set similarity to `-inf` for self **and every same-hash index** (B4).
  - Never pad with repeated neighbours. Use `-1` padding plus a validity mask, or variable-length lists.
  - Mutual check uses sets, not `i in array`.
- Pass 3: make issue flags **non-exclusive** (B5). A pair can be both `cross_split_leak` and `label_conflict`.
- Add `HygieneReport.to_dataframe()` with one row per (pair, issue) and the columns `issue` (`exact_dup | near_dup | cross_split_leak | label_conflict`), `group_id`, `i`, `j`, `sample_id_i`, `sample_id_j`, `split_i`, `split_j`, `label_i`, `label_j`, `similarity` (1.0 for exact), `detection` (`sha1 | mutual_knn`).
- Add `summary["n_samples_affected"]` and a per-split breakdown.
- **Tests:** 1, 2, 5 and 10-sample datasets do not crash. A dataset where 20 exact copies of A sit next to a true near-duplicate B still finds (A, B). A cross-split conflicting pair carries both flags.

#### 1.4 Custom CSV/DataFrame loader (B6, B7, D8)
- Always build `class_names` from sorted unique values unless the caller passes them. Always remap to contiguous `0..C-1`. Store `meta["label_mapping"]`.
- Validate that every label appears in `class_names` and raise with the offending values otherwise.
- Validate `split_col` values ⊆ `{"train", "test"}`. Require ≥ 1 train sample and ≥ 2 classes in train.
- Add optional `true_label_col`. Without it: `true_labels=None, is_noisy=None`.
- **Tests:** labels `{1,2,3,4}` → `{0,1,2,3}`; string labels; a bad split value raises; no `true_label_col` → `None`s.

#### 1.5 TF-IDF/SVD train-only fit (B8)
- Change `extract_text_embeddings(..., fit_mask: np.ndarray | None = None)`. For `tfidf_svd384`, fit the vectorizer and SVD on `texts[fit_mask]` and transform all texts. The runner passes `artifact.train_mask`.
- Include `"fit=train"` in the cache key (see 5.2), so old caches are not reused.
- **Test:** changing only test texts leaves train TF-IDF embeddings unchanged.

#### 1.6 Backbone C only when needed (B9)
- In the runner, extract C only if the cell's `noise_type == "idn"`. Assert C is absent for symmetric and asymmetric cells in a unit test using a call-counting fake extractor.

#### 1.7 `DatasetArtifact.validate()` (B18)
Add `validate(self, stage: Literal["loaded", "scored", "routed"] = "loaded") -> None`. Call it at the end of every loader, after noise injection, and after scoring in the runner. Check:
- `sample_ids` unique; `split`, `raw_references`, `sha1_hashes` and `given_labels` all have length N_total.
- `split ⊆ {"train", "test"}`. Labels are int64 in `[0, C)`.
- If `true_labels` is present: same length, and `given_labels[test] == true_labels[test]`.
- If `is_noisy` is present: shape `(N_train,)` and equal to `given[train] != true[train]`.
- Embeddings have `N_total` rows; `oof_probs` have shape `(N_train, C)`; view scores and fused fields have length `N_train`.

**Tests:** one negative test per invariant.

#### 1.8 k-NN padding (B17)
- In `build_knn_index`, return a `valid` mask in `KNNIndexData` (new optional field, default all-true for backward compatibility). Pad indices with `-1`. V2, Deep k-NN, SimiFeat and medoid extraction must use only valid neighbours. A sample with zero valid neighbours gets score 0.5 (uninformative) and is logged.
- **Test:** a dataset where one class has a single sample and the rest are exact duplicates produces no repeated neighbours.

#### 1.9 LLM judge fixes (B11–B15)
- **B11:** in `llm_priority_order` and the `llm_relabel` branch, `accepted = routed & (llm_label >= 0) & (conf >= 0.60) & (llm_label != given_label)`. Implement D4: `confirmed = routed & (llm_label == given_label) & (conf >= 0.60)` → placed after the fallback order when `policy == "demote"`.
- **B12:** a parse failure returns `(None, 0.0, "Invalid LLM JSON response.")`, so the suggested label becomes `-1`. Count failures in `meta["llm_judge"]["parse_errors"]`.
- **B13 (D10):** `extract_clean_medoids` returns per-class status. Tier 1 is the PRD rule (`u_rrf < 0.25` and 5/5 neighbour agreement). Tier 2 relaxes to `u_rrf < 0.5` and ≥ 4/5 agreement. If no candidate survives Tier 2, the class gets **no medoid** and status `"no_trusted_reference"`. Never fall back to arbitrary class members. If any class lacks a medoid, the whole reference block is dropped (partial references would bias the judge toward the classes that have examples). The judge then uses a new `BLIND_NOREF_PROMPT_TEMPLATE` (same as the blind prompt, minus the "Verified reference examples" section), with `prompt_mode="blind_noref"` in the cache key. Store the status in `meta["llm_judge"]["reference_pool"]`, set `reference_pool_degraded = True`, emit `warnings.warn`, and have the CLI print this prominently. In real-use mode, also add a `--degraded-reference-policy {noref,human_queue}` option (default `noref`). `human_queue` moves every `llm_judge` item to `human_queue` instead of calling the LLM.
- **B14:** add a `prompt_hash` column (sha1 of template text + temperature + parser version) to the cache primary key. On opening a DB that lacks the column, create a new table `llm_cache_v2` and leave the old one untouched.
- **B15:** add `router/llm_config.py`, which loads `configs/llm.yaml`. Implement a thread-safe token-bucket rate limiter driven by `max_rpm`, and retry with exponential backoff and jitter on 429/5xx (max 5 attempts). Record per-call input/output tokens and compute virtual cost from the configured prices. Read Gemini token counts from the response's usage metadata instead of returning 0. Totals go to `meta["llm_judge"]["usage"] = {calls, cache_hits, input_tokens, output_tokens, virtual_cost_usd}`.
- **Tests:** the mock client covers acceptance with and without disagreement, demotion, parse errors (a mock returning garbage), the no-trusted-reference path (assert the prompt contains no reference block and that no sample with `u_rrf ≥ 0.5` ever appears in any prompt), a cache miss after a template change, and the rate limiter. For the limiter, use an injected fake clock and assert that N calls at `max_rpm=60` take ≥ (N−1) s.

#### 1.10 Three-view spread router variant (D9)
- In `router/percentile_router.py`, add `router_mode` and `spread_delta` parameters to `assign_route_buckets`, plus `min_u_rrf=0.85` for `spread3`. The default stays `"pairwise_v1v2"`, so existing tests and behaviour are unchanged.
- `auto_flag` and `auto_clear` rules are identical in both modes. Only the disagreement-candidate rule changes.
- Store `router_mode`, `spread_delta`, `n_candidates`, `n_routed`, `budget` and `coverage = n_routed / budget` in `meta["router_thresholds"]`.
- **Tests:** (a) buckets stay disjoint and the cap is respected in both modes; (b) a fixture where V3 disagrees with V1 and V2 while V1 ≈ V2 is routed under `spread3` but not under `pairwise_v1v2`; (c) when there are fewer candidates than B, `n_routed < budget` (no padding).

**WP1 accept:** every B1–B18 item and 1.10 has a passing regression test, and the smoke commands still pass.

---

### WP2 — Benchmark runner as the central component (highest research priority)

**Goal:** one resumable runner. For every cell it computes every method and ablation, records per-method metrics, routing-precision comparisons and budget curves, then moves to the next cell.

#### 2.1 Structure
Create `benchmarks/runner/`, keeping `benchmarks/run_grid.py` as a thin CLI wrapper:
```
benchmarks/runner/
  providers.py   # ArtifactProvider protocol + AGNewsProvider, CIFAR10Provider, CIFAR10NProvider, SyntheticProvider
  methods.py     # method registry (2.2)
  cell.py        # run_cell(cell, config, provider) -> CellResult
  io.py          # atomic per-cell writes, resume logic, manifest
  grid.py        # expand cells, loop, resume
```
- `ArtifactProvider.load(cell) -> DatasetArtifact` returns clean labels and attaches cached embeddings (A, B, and C only for IDN). `SyntheticProvider` produces a **harder** fixture with overlapping classes, so the smoke results are not trivially perfect. Test the *fixture*, not detector performance:
  - a clean-label 5-fold linear probe on the fixture scores below 1.0 accuracy, and some samples have a nearest neighbour of a different clean class (the classes overlap);
  - after noise injection, `is_noisy.sum()` equals the configured exact count;
  - every metric is finite and within its mathematical bounds (AUROC/AUPRC/P@K/R@K in [0, 1]);
  - two runs with the same seed are identical.
  Do **not** assert any AUROC range. Look at the smoke AUROC by hand, and retune the fixture if it is trivially 1.0.
- The smoke path uses `SyntheticProvider` + `configs/grid_smoke.yaml` and the **real** OOF engine (fixes B21). Delete `_surrogate_oof_probs` once nothing uses it.

#### 2.2 Method registry
Every method is a function `(artifact, params) -> np.ndarray[N_train]` of suspicion scores. Register:

| Group | Method ids |
|---|---|
| Individual views | `v1`, `v2`, `v3`, `v2_B` |
| Baselines | `loss_self_conf` (= v1, kept as an explicitly named baseline), `cleanlab_cl`, `deep_knn`, `simifeat_r`, `random` (seeded `rng.random(N_train)`, seed = cell seed) |
| Fusion | `rrf_v1_v2_v3` (the DataDoctor default), `rrf_v1_v2`, `rrf_v1_v3`, `rrf_v2_v3`, `rrf_v1_v2B_v3`, `mean_percentile` |

Add `rrf_v1_v2` and `rrf_v2_v3` to `fusion/rrf.py` next to the existing ablations.

#### 2.3 Ablations
- **k sweep** `knn_k_ablations = [5, 10, 15, 25, 50]`: build each k-NN index **once** with `k_max = 50` and slice it. Recompute `v2`, `v2_B`, `deep_knn`, `simifeat_r` and every fusion that contains V2 for each k. Other methods are k-independent; do not duplicate their rows.
- **κ sweep** `rrf_k_ablations = [1, 10, 60, 600]`: recompute every `rrf_*` method for each κ at the default k=15.
- Default rows use k=15 and κ=60.

#### 2.4 Per-cell outputs
Write atomically (temp file + rename) to `<out>/cells/<cell_id>/`:
- `method_metrics.parquet`: one row per `(method, k, kappa)` with every metric from `evaluate_detection_metrics` (now including `f1_at_true_noise_rate`), plus the cell keys `dataset`, `benchmark_kind` (`synthetic|real_noise`), `noise_type`, `noise_rate`, `source_eta`, `global_eta`, `label_type`, `seed`, `data_seed`, `n_train`, `eta_hat`, `eta_true`.
- `spearman.parquet`: the clean, noisy and all matrices for `v1, v2, v3, v2_B` in long format.
- `routing.parquet` (text datasets only, **no LLM calls needed**): one block per router configuration, covering `pairwise_v1v2` and `spread3` at δ ∈ {0.20, 0.25, 0.30, 0.35} (D9). Each block records `router_mode`, `spread_delta`, `n_candidates`, `n_routed`, `budget` and `coverage`. For that configuration's routed set size `n_routed`, record error precision (`is_noisy.mean()` over the selection) and recall (selected errors / all errors) for `disagreement`, `top_b_rrf`, `top_b_rrf_excl_autoflag` and `random_b` (D5). Also bucket sizes and per-bucket noise rates for all four buckets. Per-bucket noise rates are one of the most informative results for the routing claim.
- `budget_curves.parquet`: `evaluate_review_budget_curve` for orderings `rrf_v1_v2_v3`, `cleanlab_cl` and `random`, modes `oracle_relabel | remove | ensemble_argmax_relabel`, budgets `[0.01, 0.02, 0.05, 0.10, 0.20]`, plus R(b) and the random/oracle bounds. Generalise `evaluate_review_budget_curve` to accept an explicit `ranking` instead of always reading `fused_score`.
- `cell_meta.json`: timings per stage, noise meta (including the transition matrix), router thresholds, confident joint.
- `DONE` marker written last. Resume = skip cells whose `DONE` exists.

`grid.py` then concatenates the per-cell files into `<out>/method_results.csv`, `routing_results.csv`, `budget_curves.csv` and `spearman.csv`. Also keep writing `<out>/grid_results.csv` with one `rrf_v1_v2_v3` default row per cell, so the existing figure script and README commands keep working.

#### 2.5 Run manifest
Write `<out>/run_manifest.json` once per invocation: config file contents and sha256, git commit (if available), Python, torch, transformers, sklearn and numpy versions, device, backbone model ids and revisions, `data_seed`, CLI args, and start/end timestamps. Append to a `manifests/` list on resume rather than overwriting.

#### 2.6 CLI
```bash
python benchmarks/run_grid.py --config configs/grid_smoke.yaml --provider synthetic --output-dir reports/smoke
python benchmarks/run_grid.py --config configs/grid.yaml --datasets ag_news --output-dir reports/full
python benchmarks/run_grid.py ... --only-cells "noise_type=idn,noise_rate=0.2" --max-cells 3
```
Keep `--smoke-test` as an alias for the first command.

**WP2 accept:**
- The smoke run produces all four result CSVs with the expected row counts: methods × k/κ rows per cell, checked against counts computed from the config in a test.
- Kill-and-resume test: run with `--max-cells 1`, then rerun without it. The first cell is not recomputed (assert via mtime or a counter) and the final output equals an uninterrupted run.
- The B1 regression is visible in the smoke output: `eta_hat` differs from 0.10.

---

### WP3 — LLM Judge evaluation

Add `benchmarks/run_llm_eval.py` and a config section in `configs/grid.yaml`:
```yaml
llm_eval:
  dataset: ag_news
  cells:            # subset of the synthetic grid that gets live LLM calls
    noise_types: [symmetric, asymmetric, idn]
    noise_rates: [0.20]
    seeds: [42]
  clean_test_sample: 500
  prompt_modes: [blind]       # add anchored as an optional ablation
  routing_strategies: [disagreement, top_b_rrf, random_b]
  router_modes: [pairwise_v1v2, spread3]   # D9; "disagreement" is evaluated under each mode
```
It reuses the WP2 provider and scoring and pulls cached embeddings from the grid output directory.

**E1 — LLM clean-test classification accuracy (two protocols).** Stratified 500-sample slice of the AG News **test** split (125 per class, seed 42). Run it twice on the same slice:
- **E1a zero-shot:** `blind_noref` prompt with no medoids, no examples and no label hint.
- **E1b reference-assisted:** blind prompt with the same medoid reference block the train-cell judge uses (the judge's real protocol).

For each, output accuracy, per-class accuracy, confusion matrix, parse-error rate and mean confidence → `llm_clean_test.csv` (column `protocol`). This is a designated test-data evaluation (rule 2c): it measures the judge, never the detector, and nothing downstream uses it.

**Wording rule:** do not call this a contamination test, and do not claim contamination from it. High accuracy is consistent with pretraining exposure, but also with general language understanding or domain knowledge. Report it as "clean-test classification accuracy" and mention possible pretraining exposure only as an untested limitation.

**E2 — Routing precision.** Already produced for every AG News cell by WP2 (`routing.parquet`), at zero cost. `run_llm_eval.py` only reads and summarises it.

**E3 — LLM vs ensemble relabel accuracy.** For each LLM cell and each routing strategy (equal `n_routed`, D5), call the judge on the union of routed samples (the cache dedups). Per strategy, report:
- on routed **corrupted** samples: `acc_llm = mean(llm_label == true_label)`, `acc_ensemble_excl = mean(argmax_{c≠ỹ}(pA+pB) == true_label)`, `acc_ensemble_incl = mean(argmax_c(pA+pB) == true_label)`;
- on routed **clean** samples: `harm_llm` = fraction the LLM would change (accepted and ≠ given), `harm_ensemble_excl` = 1.0 by construction (say this in the table note);
- `coverage` = fraction of routed samples with an accepted LLM label;
- a 95% bootstrap CI over samples for each accuracy (`compute_bootstrap_ci`), plus an exact McNemar test for LLM vs ensemble on the paired corrupted samples (implement as `scipy.stats.binomtest` on the discordant counts; do not add statsmodels just for this). McNemar is appropriate here because the pairing is per sample, not per seed.

**E3b — Budget curve with LLM.** For each LLM cell, `llm_relabel` vs `ensemble_argmax_relabel` vs `oracle_relabel` at b ∈ {0.01, 0.02}, under both D4 policies.

**Execution rules:** default `--provider mock`, which runs the whole pipeline with a deterministic fake. Live calls need `--provider groq --confirm-live`. Before the first call, print the planned call count (after cache hits) and the estimated virtual cost, and abort if `--max-calls` would be exceeded. Write `llm_usage.json` with totals.

**WP3 accept:** the full E1–E3b pipeline runs end-to-end with the mock provider in a test, using a 3-cell tiny config. Outputs have the documented columns. A second run makes 0 provider calls (all cache hits).

---

### WP4 — Statistical aggregation

Add `benchmarks/aggregate.py`, which reads the WP2/WP3 CSVs and writes to `<out>/stats/`:

1. **`summary.csv`**: for every `(dataset, benchmark_kind, noise_type, noise_rate | label_type, method, k, kappa, metric)`, the mean, std, n_seeds and a 95% CI from the t-distribution with `n_seeds − 1` degrees of freedom. Optionally add a percentile bootstrap over seeds via `--seed-bootstrap`.
2. **`paired_vs_datadoctor.csv`**: for each dataset and metric (AUROC, AUPRC, P@5%, R@5%, F1@η̂), compare `rrf_v1_v2_v3` against each other method at default k/κ:
   - **Pooled test (the headline, D3):** the independent unit is the **seed**. For each seed, compute the paired difference in each condition (`(noise_type, noise_rate)`, or `label_type` for CIFAR-10N), then average over conditions to get one number per seed. Test those `n_seeds` values with an **exact sign-flip permutation test** (enumerate all 2^n sign patterns; n=10 gives 1024). Report the mean difference, a seed-level bootstrap CI (resample seeds, 10,000 draws; label it approximate with 10 clusters), wins/losses per seed, `n_independent_units = n_seeds` and `n_conditions`, and the Holm-adjusted p across the comparison family `(dataset, metric)`.
   - **Secondary (descriptive only):** the condition × seed Wilcoxon over all cells may appear in an appendix table, labelled "not independent; descriptive". It is never used for a significance claim.
   - **Per-condition:** mean difference with a 95% t-CI only, and no p-values.
   - **Router default selection (D9):** use seed 42 as the validation seed for choosing `router_mode` and δ. Report the router comparison on seeds 43–51 only, so the reported numbers are not the ones used to make the choice.
3. **`routing_summary.csv`**: routing precision and recall per strategy with t-CIs, plus the same pooled paired test of disagreement vs top_b_rrf vs random_b.
4. **`budget_summary.csv`**: test-accuracy curves with t-CIs.
5. **`tables/*.md` and `tables/*.tex`**: the main results table (methods × noise conditions, AUROC mean ± CI half-width, best per column in bold), the ablation tables (k, κ, fusion subsets) and the LLM table.

Replace or extend `evaluation/bootstrap.py::paired_wilcoxon_test` so it returns `(statistic, p, n_nonzero)` and handles `zero_method="wilcox"` explicitly.

**WP4 accept:** unit tests on fabricated result frames check CI arithmetic against hand-computed values, Holm adjustment, the exact sign-flip p (for 5 all-positive seeds it must equal 0.0625; for 10 it must equal 2/1024), that pooling collapses conditions to one value per seed before testing, and that per-condition rows contain no p-values.

---

### WP5 — Figures

Rewrite `benchmarks/make_figures.py` to read `stats/summary.csv` and friends. Always facet by dataset (fixes B16). Produce:
1. **Detection vs noise rate:** grid of `dataset × noise_type`, x = noise rate, y = AUROC (and a second figure for AUPRC), one line per method with CI bands. Label the CIFAR-10 asymmetric x-axis with both source η and global η.
2. **Real-noise bar chart:** CIFAR-10N `aggre / random1 / worse`, methods side by side with CI error bars.
3. **Fusion ablation:** single views vs pairs vs triple, per dataset.
4. **k and κ sensitivity:** line plots with CIs.
5. **View independence:** Spearman heatmaps, clean vs noisy panels, per dataset (averaged over cells).
6. **Routing:** precision by strategy at equal `n_routed`, plus per-bucket noise rate (auto_flag / llm_judge / human_queue / auto_clear) per noise condition.
7. **Budget curves:** test accuracy vs budget per dataset and noise condition, ordering × mode, with the LLM points overlaid on AG News.
8. **η̂ calibration:** scatter of `eta_hat` vs `eta_true` per noise type.

Save PNG at 180 dpi and PDF. Use consistent method colours across all figures, defined once in a `STYLE` dict.

**Accept:** running on the smoke output produces every figure without error. A test asserts the expected file list.

---

### WP6 — Integration tests and reproducibility
- [x] `tests/test_integration_runner.py`: smoke grid → aggregate → figures, end-to-end, offline.
- [x] Resume test from WP2.
- [x] Determinism test: two smoke runs with the same config give identical `method_results.csv` (up to float tolerance 1e-9).
- [x] Isolation test: mutate test-split labels in the synthetic provider and assert that all detection outputs are unchanged.
- [x] Update the README report commands; remove the hard-coded pytest output and static test badge.

---

### WP7 — Run the real experiments (runbook)

Run in this order. Each step is resumable; check outputs before starting the next.
```bash
# 1. AG News synthetic grid (90 cells). Text backbones are light; CPU works, a GPU is faster.
python benchmarks/run_grid.py --config configs/grid.yaml --datasets ag_news --output-dir reports/full
# 2. CIFAR-10 synthetic grid (90 cells). A GPU is strongly recommended for the DINOv2/CLIP/ResNet extraction.
python benchmarks/run_grid.py --config configs/grid.yaml --datasets cifar10 --output-dir reports/full
# 3. CIFAR-10N real noise (30 cells)
python benchmarks/run_grid.py --config configs/grid.yaml --datasets cifar10n --output-dir reports/full
# 4. LLM evaluation: mock first, then live
python benchmarks/run_llm_eval.py --config configs/grid.yaml --grid-dir reports/full --provider mock --output-dir reports/full/llm_mock
python benchmarks/run_llm_eval.py --config configs/grid.yaml --grid-dir reports/full --provider groq --confirm-live --max-calls 5000 --output-dir reports/full/llm_groq
# 5. Stats and figures
python benchmarks/aggregate.py --input-dir reports/full
python benchmarks/make_figures.py --input-dir reports/full --output-dir reports/full/figures
```
Before step 1, add a hygiene scan of clean AG News and CIFAR-10 and save `reports/full/hygiene_<dataset>.csv`. Exact duplicates and cross-split leakage in the clean data are worth reporting in their own right.

**Accept:** `reports/full/stats/summary.csv` covers all 210 cells. Every figure in WP5 exists for real data. `run_manifest.json` files are present.

**Execution status (2026-12-10):** the full AG News grid completed (90/90 cells, 5,940 method rows); the mock LLM evaluation completed (1,578 planned calls); aggregation generated the statistics tables; and all configured WP5 figures were written. The one-cell CIFAR-10 synthetic pre-flight was stopped during DINOv2 extraction at batch 187/1,875; it wrote no CIFAR embeddings. This host is CPU-only, so CIFAR-10N is blocked until A/B embeddings are extracted elsewhere and placed in `.cache/embeddings`. The full CIFAR-10 synthetic grid is deferred. The CIFAR-10N real-noise grid and overall research definition of done remain open.

---

### WP8 — Product: reviewer workflow (P2, after WP7)

#### 8.1 Decision store (`datadoctor/review/store.py`) — [x]
SQLite, **append-only**:
```sql
CREATE TABLE review_decisions (
  decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
  dataset_fingerprint TEXT NOT NULL,   -- sha1 over sorted sample sha1s + class_names
  sample_id INTEGER NOT NULL,
  sample_sha1 TEXT NOT NULL,
  original_label INTEGER NOT NULL,
  suggested_label INTEGER,             -- NULL if none
  suggestion_source TEXT,              -- 'llm' | 'ensemble' | 'none'
  decision TEXT NOT NULL CHECK (decision IN ('confirm_original','accept_suggestion','custom_label','dismiss','skip')),
  final_label INTEGER,                 -- NULL for dismiss/skip
  reviewer TEXT,
  note TEXT,
  created_at TEXT NOT NULL
);
```
The latest decision per `(dataset_fingerprint, sample_id)` wins at export. History is never deleted.

#### 8.2 Export (`datadoctor/review/export.py` + `datadoctor export` CLI) — [x]
Writes `corrected.csv|parquet` with `sample_id, text|ref, original_label, final_label, changed, decision, decision_id, suggestion_source`, plus `audit_log.json` (all decisions, the scores file hash, the DataDoctor version and the config). Original label columns are never modified.

#### 8.3 Streamlit (`app/dashboard.py`) — [x]
1. **Overview:** label distribution, suspicion histogram, bucket counts, hygiene summary, and the degraded-reference-pool warning.
2. **Review queue:** tabs auto_flag / llm_judge / human_queue / auto_clear, sorted by fused score, with a progress counter.
3. **Sample inspector:** text, current label, suggested label + source + confidence + rationale, per-view percentiles (small bar chart), and the hygiene relationships for that sample.
4. **Decision buttons:** confirm, accept suggestion, custom label, dismiss. Each writes through 8.1.
5. **Export page.**

Keep the existing Real-Use vs Benchmark separation: real-use never shows `true_label` or `is_noisy`.

#### 8.4 CLI completeness — [x]
- `datadoctor audit`: add `--text-col/--label-col/--split-col/--true-label-col`. Compute `v2_B` and the baselines into the parquet. Run hygiene and write `hygiene.csv` beside the scores. Print the reference-pool status.
- `datadoctor hygiene`: support CSV input and `--output hygiene.csv` via `HygieneReport.to_dataframe()`.

**Accept:** [x] a scripted Streamlit-free test simulates decisions through the store and checks export correctness (latest decision wins, originals untouched, audit log complete).

---

### WP9 — Scalability and polish (P3)
- [x] **Vectorised k-NN:** `build_knn_index` and scanner candidates use chunked `torch.topk` with pre-selection same-hash masking; no Faiss backend is included.
- [x] **Cache versioning:** content/backbone/extractor/max-length/fit-mask metadata sidecars reject stale caches; a configured Hugging Face revision is loaded and recorded (`main` by default, immutable commit recommended for reported runs).
- [x] **Structured logging:** JSON log option, per-cell stage timings, and `--profile` cProfile output for one cell.
- [x] **Docs:** runner/output guidance, D1–D10 decisions, limitations, install smoke check, and corrected headings.

---

## 4. Definition of done (research milestone)

- [ ] WP0–WP7 complete, CI green.
- [ ] `reports/full/` contains the 210-cell results, LLM evaluation outputs, `stats/`, `figures/` and manifests.
- [ ] The main results table and the pooled significance table can be regenerated from scratch with the WP7 commands.
- [ ] The README states the central claim and points to the exact table or figure that supports or refutes each part:
  1. Does fusion beat the best single view and each baseline? (pooled test, WP4 §2)
  2. Is V3 independent? (Spearman on clean vs noisy samples; fusion ablation)
  3. Does disagreement routing select more errors than Top-B / Random at equal size, and what is each bucket's noise rate? (WP2 routing)
  4. Does the LLM beat free ensemble relabelling on routed errors, and at what harm rate? (E3, McNemar)
  5. Is it robust across symmetric, asymmetric, IDN and real CIFAR-10N noise? (WP5 fig. 1–2)

Report negative results as they come out. For example, disagreement routing *may* have lower raw error precision than Top-B RRF, because it deliberately selects ambiguous cases. In that case the defensible claim is about the combined auto_flag + LLM pipeline and the per-bucket noise rates, not about routing precision alone.

## 5. Out of scope for now
- A vision LLM judge (the PRD scopes the LLM to text).
- Fine-tuning backbones or end-to-end noisy-label training methods.
- Multi-user auth for the dashboard.
