"""Pydantic response and request models for every API endpoint (source of frontend/src/api/types.ts).

Fields that carry ground truth or oracle metrics are Optional: in Real-Use mode the
server removes them from every response (see core.strip_ground_truth).
"""

from __future__ import annotations

from typing import Any, Dict, Generic, List, Literal, Optional, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")

Mode = Literal["real-use", "benchmark"]
Bucket = str
DecisionStatus = Literal["unreviewed", "confirmed", "changed", "dismissed", "skipped"]


class Page(BaseModel, Generic[T]):
    items: List[T]
    total: int
    page: int
    page_size: int


class Message(BaseModel):
    detail: str


# --- system --------------------------------------------------------------------------------


class Health(BaseModel):
    status: str
    version: str


class DemoInfo(BaseModel):
    name: str
    ds: str
    title: str
    is_default: bool
    dev_data: bool
    banner: Optional[str] = None
    n_rows: int
    created_at: Optional[str] = None


class DemoList(BaseModel):
    demos: List[DemoInfo]
    default: Optional[str] = None


class AppConfig(BaseModel):
    version: str
    default_ds: Optional[str] = None
    mode_header: str
    demos: List[DemoInfo]
    reports_available: bool


class SessionInfo(BaseModel):
    ds: str
    dataset_name: str
    file_name: Optional[str] = None
    kind: str
    mode: Mode
    created_at: Optional[str] = None
    n_rows: int
    n_classes: int
    llm_provider: Optional[str] = None
    dev_data: bool = False


class ProviderStatus(BaseModel):
    provider: str
    live: bool
    available: bool
    reason: str
    model_id: Optional[str] = None
    max_rpm: Optional[float] = None
    key_name: Optional[str] = None
    key_source: Optional[str] = None


class ProviderList(BaseModel):
    items: List[ProviderStatus]


# --- intake --------------------------------------------------------------------------------


class ColumnInfo(BaseModel):
    name: str
    dtype: str
    n_unique: int
    n_missing: int
    example: Optional[str] = None


class Preview(BaseModel):
    columns: List[str]
    rows: List[Dict[str, Any]]


class UploadOut(BaseModel):
    dataset_id: str
    file_name: str
    format: str
    encoding: Optional[str] = None
    n_rows: int
    columns: List[ColumnInfo]
    suggestion: Dict[str, Any]
    preview: Preview
    warnings: List[str]
    details: Dict[str, Any]


class MappingIn(BaseModel):
    text_col: Optional[str] = None
    label_col: Optional[str] = None
    split_col: Optional[str] = None
    id_col: Optional[str] = None
    true_label_col: Optional[str] = None
    text_join: Optional[List[str]] = None
    # None = the detected mode ("text", or "tabular" when the file has no text column).
    mode: Optional[Literal["text", "tabular", "text_tabular"]] = None
    feature_cols: Optional[List[str]] = None
    merge_label_variants: bool = True


class QualityScanOut(BaseModel):
    """A data-quality scan (not label-error detection) of an uploaded file."""

    dataset_id: str
    file_name: str
    n_rows: int
    n_columns: int
    profile: List[Dict[str, Any]]
    findings: List[Dict[str, Any]]
    n_findings: int
    summary: Dict[str, Any]
    notes: List[str] = []
    disclaimer: str
    annotated_url: str
    report_url: str


class SettingsIn(BaseModel):
    mode: Mode = "real-use"
    profile: Literal["english", "multilingual"] = "english"
    llm_provider: Literal["none", "mock", "groq", "gemini"] = "mock"
    degraded_reference_policy: Literal["noref", "human_queue"] = "noref"
    budget_cap_fraction: float = Field(0.02, ge=0.0, le=0.2)
    # Which rows the LLM sees: "top_b" fills the budget with the most suspicious human-queue rows; "disagreement" is the research rule.
    llm_selection: Literal["top_b", "disagreement"] = "top_b"
    quick: bool = False
    max_rows: Optional[int] = Field(None, ge=20)


class ValidateIn(BaseModel):
    mapping: MappingIn = MappingIn()
    settings: SettingsIn = SettingsIn()
    header: Optional[bool] = None


class LLMPreRun(BaseModel):
    provider: str
    live: bool
    available: bool
    reason: str
    max_calls: int
    max_rpm: Optional[float] = None
    estimated_minutes_at_most: Optional[float] = None
    estimated_virtual_cost_usd_at_most: Optional[float] = None
    # Free-plan view (Groq): estimated tokens against the daily allowance, and whether one day is enough.
    est_total_tokens: Optional[int] = None
    tokens_per_day: Optional[int] = None
    requests_per_day: Optional[int] = None
    fits_in_one_day: Optional[bool] = None
    days_needed: Optional[int] = None
    day_warning: Optional[str] = None
    message: str


class ValidateOut(BaseModel):
    dataset_id: str
    mapping: Dict[str, Any]
    validation: Dict[str, Any]
    can_audit: bool
    blocking_reason: Optional[str] = None
    hygiene_only_available: bool
    plan: Optional[Dict[str, Any]] = None
    llm: Optional[LLMPreRun] = None
    run_id: Optional[str] = None
    existing_run: bool = False
    class_balance: List[Dict[str, Any]]


class AuditIn(BaseModel):
    dataset_id: str
    mapping: MappingIn = MappingIn()
    settings: SettingsIn = SettingsIn()
    header: Optional[bool] = None
    hygiene_only: bool = False
    confirm_live: bool = False


class JobOut(BaseModel):
    job_id: str
    kind: str
    title: str
    status: Literal["queued", "running", "complete", "failed", "cancelled", "interrupted"]
    stage: Optional[str] = None
    fraction: float
    message: str
    stages: List[str]
    completed_stages: List[str]
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    error: Optional[str] = None
    run_id: Optional[str] = None
    reused: bool = False
    cache_stats: Dict[str, Any] = {}
    info: Dict[str, Any] = {}
    live: Optional[Dict[str, Any]] = None
    version: int = 0


class RoutingStrategyEvidence(BaseModel):
    precision: float
    recall: float


class RoutingEvidence(BaseModel):
    """Equal-size routing results from the paper report, when that report is present."""
    available: bool
    source: Optional[str] = None
    disagreement: Optional[RoutingStrategyEvidence] = None
    top_b: Optional[RoutingStrategyEvidence] = None


class LivePlanOut(BaseModel):
    run_id: str
    provider: str
    available: bool
    reason: str
    model_id: Optional[str] = None
    max_rpm: float
    n_scored: int
    budget_cap_fraction: float
    routed: int
    judged: int
    cached: int
    planned_calls: int
    estimated_seconds: float
    estimated_virtual_cost_usd: float
    routed_to_human_queue: bool
    est_total_tokens: Optional[int] = None
    tokens_per_day: Optional[int] = None
    requests_per_day: Optional[int] = None
    fits_in_one_day: Optional[bool] = None
    days_needed: Optional[int] = None
    day_warning: Optional[str] = None
    message: str


class LiveRunIn(BaseModel):
    provider: Literal["groq", "gemini"]
    confirm_live: bool = False
    max_calls: Optional[int] = Field(None, ge=0)


# --- overview ------------------------------------------------------------------------------


class Summary(BaseModel):
    ds: str
    kind: str
    mode: Mode
    dataset_name: str
    file_name: Optional[str] = None
    fingerprint: Optional[str] = None
    created_at: Optional[str] = None
    dev_data: bool = False
    # Built by scripts/build_demo.py: no input file, so no live LLM re-run (UI disables the action).
    prebuilt: bool = False
    # "text" | "tabular" | "text_tabular": how the rows were represented for the audit.
    input_mode: Literal["text", "tabular", "text_tabular"] = "text"
    representation: Optional[Dict[str, Any]] = None
    banner: Optional[str] = None
    n_rows: int
    n_train: int
    n_test: int
    n_classes: int
    n_scored: int
    n_filtered: int
    class_names: List[str]
    estimated_noise_rate: Optional[float] = None
    estimated_errors: Optional[int] = None
    suspected_definition: str
    bucket_counts: Dict[str, int]
    llm: Dict[str, Any]
    hygiene: Dict[str, int]
    review: Dict[str, int]
    warnings: List[str]
    insights: List[str]
    rare_classes: Dict[str, int]
    oof_folds: Optional[int] = None
    settings: Dict[str, Any]
    true_noise_rate: Optional[float] = None
    injected_noise: Optional[Dict[str, Any]] = None
    oracle_metrics: Optional[Dict[str, Any]] = None


class LabelCount(BaseModel):
    label: str
    count: int
    suspected: int
    suspected_rate: float


class Histogram(BaseModel):
    edges: List[float]
    counts: List[int]
    caption: str


class Distributions(BaseModel):
    labels: List[LabelCount]
    score_histogram: Histogram
    thresholds: Dict[str, Any]
    text_length_histogram: Histogram
    bucket_composition: List[Dict[str, Any]]
    suspected_definition: str


class Confusions(BaseModel):
    labels: List[str]
    matrix: List[List[int]]
    n: int
    definition: str


# --- hygiene -------------------------------------------------------------------------------


class HygieneSummary(BaseModel):
    counts: Dict[str, int]
    samples_affected: int
    per_split: List[Dict[str, Any]]
    n_exact_groups: int
    labelled: bool


class HygieneIssue(BaseModel):
    issue: str
    group_id: int
    sample_id_i: int
    sample_id_j: int
    source_id_i: Optional[str] = None
    source_id_j: Optional[str] = None
    split_i: str
    split_j: str
    label_name_i: Optional[str] = None
    label_name_j: Optional[str] = None
    similarity: float
    detection: str
    text_i: str
    text_j: str


class HygieneGroup(BaseModel):
    group_id: int
    members: List[Dict[str, Any]]


# --- views / routing / llm -----------------------------------------------------------------


class Correlations(BaseModel):
    views: List[str]
    matrix: List[List[Optional[float]]]
    n: int


class ScatterOut(BaseModel):
    x: str
    y: str
    points: List[Dict[str, Any]]
    total: int
    sampled: bool


class RoutingSummary(BaseModel):
    router_mode: Optional[str] = None
    thresholds: Dict[str, Any]
    budget_cap_fraction: float
    bucket_counts: Dict[str, int]
    sankey: Dict[str, Any]
    llm_calls_used: int
    llm_rows_judged: int
    n_scored: int
    llm_share: Optional[float] = None
    send_all_calls: int
    llm_provider: Optional[str] = None
    mock_llm: bool
    llm_disabled_reason: Optional[str] = None
    per_bucket_true_noise_rate: Optional[Dict[str, Optional[float]]] = None


class LLMUsage(BaseModel):
    provider: Optional[str] = None
    model_id: Optional[str] = None
    mock: bool
    usage: Dict[str, Any]
    parse_errors: int
    disabled_reason: Optional[str] = None
    reference_pool_degraded: Optional[bool] = None


class ReferencePool(BaseModel):
    degraded: Optional[bool] = None
    policy: Optional[str] = None
    effective_prompt_mode: Optional[str] = None
    routed_to_human_queue: Optional[bool] = None


class LLMOutcomes(BaseModel):
    judged: int
    confirmed_given: int
    suggested_change: int
    no_answer: int
    confidence_histogram: Histogram
    mock: bool


# --- review --------------------------------------------------------------------------------


class QueueItem(BaseModel):
    sample_id: int
    # The user's own row id (e.g. T00501) when the input has an id column; sample_id stays as the internal key.
    source_id: Optional[str] = None
    text: str
    split: str
    given_label: int
    given_label_name: str
    suggested_label: Optional[int] = None
    suggested_label_name: Optional[str] = None
    suggestion_source: Optional[str] = None
    suggestion_confidence: Optional[float] = None
    llm_source: str
    llm_origin: Optional[str] = None
    route_bucket: str
    fused_score: Optional[float] = None
    fused_rank: Optional[int] = None
    u_rrf: Optional[float] = None
    decision_status: DecisionStatus
    final_label: Optional[int] = None
    final_label_name: Optional[str] = None
    hygiene_issues: List[str] = []
    true_label: Optional[int] = None
    true_label_name: Optional[str] = None
    is_noisy: Optional[bool] = None


class QueuePage(Page[QueueItem]):
    bucket_counts: Dict[str, int]
    status_counts: Dict[str, int]


class QueuePosition(BaseModel):
    sample_id: int
    index: Optional[int] = None
    total: int
    prev_id: Optional[int] = None
    next_id: Optional[int] = None
    next_unreviewed_id: Optional[int] = None


class Neighbour(BaseModel):
    rank: int
    sample_id: int
    similarity: float
    label: int
    label_name: str
    text: str
    route_bucket: Optional[str] = None


class NeighbourList(BaseModel):
    sample_id: int
    items: List[Neighbour]
    agreeing_with_given: int


class ViewEvidence(BaseModel):
    view: str
    title: str
    score: Optional[float] = None
    percentile: Optional[float] = None
    explanation: str


class Sample(BaseModel):
    sample_id: int
    source_row: Optional[int] = None
    source_id: Optional[str] = None
    text: str
    split: str
    scored: bool
    given_label: int
    given_label_name: str
    suggested_label: Optional[int] = None
    suggested_label_name: Optional[str] = None
    suggestion_source: Optional[str] = None
    suggestion_confidence: Optional[float] = None
    p_given_label: Optional[float] = None
    llm_suggested_label: Optional[int] = None
    llm_suggested_label_name: Optional[str] = None
    llm_confidence: Optional[float] = None
    llm_rationale: Optional[str] = None
    llm_source: str
    llm_origin: Optional[str] = None  # live | cached | mock (uploads); when and with which model it was answered below
    llm_answered_at: Optional[str] = None
    llm_model_id: Optional[str] = None
    route_bucket: str
    fused_score: Optional[float] = None
    fused_rank: Optional[int] = None
    u_rrf: Optional[float] = None
    views: List[ViewEvidence]
    why_flagged: List[str]
    neighbours: List[Neighbour]
    hygiene: List[Dict[str, Any]]
    history: List[Dict[str, Any]]
    decision_status: DecisionStatus
    final_label: Optional[int] = None
    final_label_name: Optional[str] = None
    true_label: Optional[int] = None
    true_label_name: Optional[str] = None
    is_noisy: Optional[bool] = None


class MapPoint(BaseModel):
    sample_id: int
    x: float
    y: float
    label: int
    label_name: str
    route_bucket: str
    fused_score: Optional[float] = None
    flagged: bool
    decision_status: DecisionStatus
    is_noisy: Optional[bool] = None


class EmbeddingMap(BaseModel):
    method: Optional[str] = None
    class_names: List[str]
    points: List[MapPoint]
    total: int
    returned: int
    sampled: bool


class DecisionIn(BaseModel):
    sample_id: int
    decision: Literal["confirm_original", "accept_suggestion", "custom_label", "dismiss", "skip"]
    final_label: Optional[int] = None
    final_label_name: Optional[str] = None
    reviewer: Optional[str] = None
    note: Optional[str] = None
    # Client-generated id for one click: repeating it (a retry, a double submit) logs one decision, not two.
    request_id: Optional[str] = Field(None, max_length=64)


class DecisionRecord(BaseModel):
    decision_id: int
    sample_id: int
    source_id: Optional[str] = None
    decision: str
    original_label: int
    original_label_name: Optional[str] = None
    suggested_label: Optional[int] = None
    suggestion_source: Optional[str] = None
    final_label: Optional[int] = None
    final_label_name: Optional[str] = None
    reviewer: Optional[str] = None
    note: Optional[str] = None
    created_at: str


class DecisionPage(Page[DecisionRecord]):
    summary: Dict[str, Any]


# --- export / budget -------------------------------------------------------------------------


class ExportIn(BaseModel):
    policy: Literal["reviewed_only", "reviewed_plus_llm_accepted", "reviewed_plus_auto_flag"] = "reviewed_only"
    drop_exact_duplicates: bool = False
    drop_test_leakage: bool = False


class FileInfo(BaseModel):
    name: str
    url: str
    size: int


class ExportPreview(BaseModel):
    policy: str
    rows_in_run: int
    rows_exported: int
    rows_dropped: int
    rows_changed: int
    changed_by_source: Dict[str, int]
    label_distribution: List[Dict[str, Any]]
    mock_llm_suggestions_applied: bool


class ExportOut(BaseModel):
    summary: Dict[str, Any]
    warnings: List[str]
    files: List[FileInfo]


class ReportOut(BaseModel):
    html_url: str
    md_url: str
    real_use_view: bool


class BudgetPoint(BaseModel):
    fraction: float
    k: int
    accuracy_accept_suggestions: Optional[float] = None
    accuracy_oracle_fix: Optional[float] = None


class Budget(BaseModel):
    fraction: float
    n_scored: int
    k: int
    estimated_errors_found: float
    estimate_note: str
    errors_found: Optional[int] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    curve_available: bool
    curve_reason: Optional[str] = None
    evaluation: Optional[str] = None
    wording: Optional[str] = None
    points: List[BudgetPoint]
    baseline_accuracy: Optional[float] = None
    accuracy_at_fraction: Optional[float] = None


# --- research results ------------------------------------------------------------------------


class TablePage(Page[Dict[str, Any]]):
    available: bool
    reason: Optional[str] = None
    columns: List[str] = []
    source: Optional[str] = None


class BenchmarkOverview(BaseModel):
    available: bool
    reason: Optional[str] = None
    datasets: List[str] = []
    noise_types: List[str] = []
    noise_rates: List[float] = []
    methods: List[str] = []
    seeds: List[int] = []
    n_cells: int = 0
    figures: List[str] = []
    tables: Dict[str, bool] = {}
