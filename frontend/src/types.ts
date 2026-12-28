export type ViewTab = 'monitor' | 'cases' | 'ledger' | 'rules' | 'benchmarks'

export interface OverviewData {
  total_transfers: number
  total_volume_minor: number
  decision_counts: {
    APPROVE: number
    HOLD: number
    BLOCK: number
  }
  open_cases: number
  suspense_hold_balance_minor: number
  is_balanced: boolean
  journal_entry_count: number
  simulator_running: boolean
  ml_model: MlModelInfo
  infra?: RuntimeInfraStatus
}

export interface MlModelInfo {
  algorithm: string
  features: string[]
  n_estimators: number
  contamination: number
  sample_count: number
  trained_at: string | null
}

export interface AccountItem {
  id: string
  owner_name: string
  account_type: 'SYSTEM_FUNDING' | 'SUSPENSE_HOLD' | 'USER'
  balance_minor: number
  version: number
  status: 'ACTIVE' | 'FROZEN'
  is_blacklisted: boolean
  created_at: string
}

export interface MlExplanationContributor {
  feature: string
  label: string
  value: number
  contribution: number
}

export interface MlExplanation {
  method: string
  model_file: string
  raw_prob: number
  calibrated_prob: number
  threshold_cost?: number
  calibrator_method: string
  score: number
  iso_score?: number
  blended_ml_score?: number
  runtime?: string
  latency_ms: number
  top_contributors: MlExplanationContributor[]
}

export interface RiskAssessmentItem {
  id: string
  final_score: number
  rule_score: number
  ml_score: number
  decision: 'APPROVE' | 'HOLD' | 'BLOCK'
  reason_codes: string[]
  reason_labels: string[]
  feature_snapshot: Record<string, unknown>
  ml_explanation?: MlExplanation | null
  created_at: string
}

export interface TransferItem {
  id: string
  idempotency_key: string
  sender_account_id: string
  sender_name: string
  receiver_account_id: string
  receiver_name: string
  amount_minor: number
  memo: string
  simulated_hour: number | null
  decision: 'APPROVE' | 'HOLD' | 'BLOCK'
  status: string
  journal_entry_id: string | null
  fraud_case_id: string | null
  idempotent_replay: boolean
  assessment: RiskAssessmentItem | null
  created_at: string
}

export interface FraudCaseItem {
  id: string
  transfer_request_id: string
  hold_entry_id: string
  resolution_entry_id: string | null
  status: 'OPEN' | 'APPROVED' | 'REJECTED'
  reviewer: string | null
  resolution_note: string | null
  sender_account_id: string
  sender_name: string
  sender_status: 'ACTIVE' | 'FROZEN'
  receiver_account_id: string
  receiver_name: string
  amount_minor: number
  memo: string
  simulated_hour: number | null
  assessment: RiskAssessmentItem
  created_at: string
  resolved_at: string | null
}

export interface PostingItem {
  id: number
  account_id: string
  owner_name: string
  direction: 'DEBIT' | 'CREDIT'
  amount_minor: number
}

export interface JournalEntryItem {
  id: string
  idempotency_key: string | null
  entry_type: string
  reference_id: string
  description: string
  debit_total: number
  credit_total: number
  is_balanced: boolean
  postings: PostingItem[]
  created_at: string
}

export interface ReconciliationCheck {
  name: string
  label: string
  passed: boolean
  detail: string
}

export interface ReconciliationReport {
  is_balanced: boolean
  checked_at: string
  journal_entry_count: number
  posting_count: number
  account_count: number
  open_case_count: number
  total_debits_minor: number
  total_credits_minor: number
  global_balance_sum_minor: number
  suspense_hold_balance_minor: number
  open_cases_amount_sum_minor: number
  checks: ReconciliationCheck[]
  discrepancies: string[]
}

export interface FdsConfigData {
  hold_threshold: number
  block_threshold: number
  high_amount_threshold: number
  very_high_amount_threshold: number
  velocity_1m_limit: number
  cumulative_10m_limit: number
  structuring_ratio_min: number
  new_beneficiary_high_amount: number
  night_high_amount: number
  zscore_threshold: number
  updated_at: string
  ml_model: MlModelInfo
}

export interface AuditLogItem {
  id: number
  event_type: string
  actor: string
  target_type: string
  target_id: string
  detail: Record<string, unknown>
  created_at: string
}

export interface ScenarioResult {
  scenario: string
  title: string
  summary: string
  metrics: Record<string, unknown>
  highlights: string[]
  created_transfers: Array<Record<string, unknown>>
}

export interface RuntimeInfraStatus {
  db_dialect: string
  redis_enabled: boolean
  kafka_enabled: boolean
  onnx_enabled: boolean
  ieee_onnx_enabled?: boolean
  onnx_metadata?: {
    runtime: string
    model_file: string
    last_latency_ms: number
  } | null
}

export interface ModelBenchmarkRow {
  model: string
  family: string
  val_pr_auc: number
  pr_auc: number
  roc_auc: number
  recall_at_fpr_1pct: number
  f1_at_val_threshold: number
  expected_cost_per_10k_tx: number
  train_time_sec: number
  latency_ms: {
    p50_ms: number
    p95_ms: number
    p99_ms: number
    mean_ms: number
  }
}

export interface ModelTrackResult {
  track: string
  feature_count: number
  train_rows: number
  val_rows: number
  test_rows: number
  test_fraud_count: number
  best_model: string
  best_gbdt_model: string
  models: ModelBenchmarkRow[]
}

export interface ServingBenchmarkRow {
  track: string
  model_name: string
  onnx_file: string
  onnx_size_kb: number
  max_abs_diff_vs_native: number
  parity_passed: boolean
  single_row_native: { p50_ms: number; p95_ms: number; p99_ms: number }
  single_row_onnx: { p50_ms: number; p95_ms: number; p99_ms: number }
  single_p99_speedup: number
  batch512_native_rows_per_sec: number
  batch512_onnx_rows_per_sec: number
  batch512_speedup: number
}

export interface ExplainTrackResult {
  track: string
  model_name: string
  shap_sample_rows: number
  global_top_10_shap: Array<{ feature: string; mean_abs_shap: number }>
  drift_audit: {
    feature_count: number
    alert_feature_count: number
    warning_feature_count: number
    prediction_score_psi: { psi: number; status: string }
    top_drifted_features: Array<{ feature: string; psi: number; status: string }>
  }
}

export interface DbConcurrencyLevel {
  concurrency: number
  total_requests: number
  succeeded: number
  failed: number
  elapsed_sec: number
  tps: number
  latency_ms: { mean: number; p50: number; p95: number; p99: number; max: number }
  is_balanced: boolean
}

export interface DoubleSpendSummary {
  processes: number
  attempts: number
  outcomes: Record<string, number>
  elapsed_sec: number
  hot_account_balance_minor: number
  dst_account_balance_minor: number
  negative_balance_occurred: boolean
  is_balanced: boolean
}

export interface Phase3InfraBenchmark {
  generated_at_utc: string
  total_benchmark_sec: number
  db_concurrency: {
    workload: { accounts: number; transfers_per_level: number; concurrency_levels: number[]; fds_mode: string }
    sqlite_wal_process_lock: DbConcurrencyLevel[]
    postgres16_row_lock: DbConcurrencyLevel[]
    multiprocess_double_spend: {
      sqlite_wal_no_process_lock: DoubleSpendSummary
      postgres16_select_for_update: DoubleSpendSummary
    }
    notes?: string
  }
  feature_lookup: {
    workload: { accounts: number; seeded_transfers: number; recent_10m_transfers: number; lookups: number }
    postgres_sql_window: { elapsed_sec: number; lookups_per_sec: number; latency_ms: { p50: number; p95: number; p99: number; max: number } }
    redis7_pipeline: { elapsed_sec: number; lookups_per_sec: number; latency_ms: { p50: number; p95: number; p99: number; max: number } }
    speedup_p50: number
    speedup_p99: number
    parity_exact_matches: number
    parity_mismatches: number
  }
  event_processing: {
    workload: { events: number; downstream_enrichment_ms: number; partitions: number }
    sync_inline: { elapsed_sec: number; tps: number; caller_latency_ms: { p50: number; p95: number; p99: number } }
    redpanda_async: {
      caller_elapsed_sec: number
      caller_tps: number
      flush_ms: number
      unflushed_count: number
      caller_latency_ms: { p50: number; p95: number; p99: number }
      produced: number
      consumed: number
      consumer_total_elapsed_sec: number
      consumer_lag_ms: { p50: number; p95: number; p99: number; max: number }
    }
    caller_speedup_p50: number
    caller_speedup_p99: number
  }
}

export interface CalibrationMethodRow {
  val_pr_auc: number
  val_brier_score: number
  val_ece: number
  val_cost_per_10k: number
  test_pr_auc: number
  test_roc_auc: number
  test_brier_score: number
  test_ece: number
  test_f1: number
  test_recall_at_fpr_1pct: number
  test_cost_per_10k: number
}

export interface CalibrationBlendRow {
  weights: Record<string, number>
  val_pr_auc: number
  val_brier_score: number
  val_ece: number
  val_cost_per_10k: number
  test_pr_auc: number
  test_roc_auc: number
  test_brier_score: number
  test_ece: number
  test_f1: number
  test_recall_at_fpr_1pct: number
  test_cost_per_10k: number
}

export interface CalibrationTrackReport {
  track: string
  feature_count: number
  best_calibrated_gbdt: string
  models: Record<string, { selected_method: string; methods: Record<string, CalibrationMethodRow> }>
  calibrated_gbdt_blend: CalibrationBlendRow
  calibrated_gbdt_pt_blend?: CalibrationBlendRow
}

export interface IeeeSampleItem {
  sample_id: string
  group_tag: string
  true_fraud: number
  amount_usd: number
  product_cd: string
  card_network: string
  email_domain: string
  device_type: string
  cached_cal_prob: number
}

export interface IeeeScoreResult {
  sample_id: string
  group_tag: string
  true_fraud: number
  amount_usd: number
  product_cd: string
  card_network: string
  email_domain: string
  device_type: string
  model_name: string
  calibrator_method: string
  raw_prob: number
  calibrated_prob: number
  threshold_cost: number
  threshold_f1: number
  decision: 'APPROVE' | 'HOLD' | 'BLOCK'
  runtime: string
  latency_ms: number
  top_contributors: Array<{ feature: string; value: number; contribution: number }>
}

export interface IeeeCisReport {
  experiment: string
  dataset: {
    source: string
    total_rows: number
    total_fraud: number
    identity_join_pct: number
    temporal_span_days: number
    feature_count: number
    splits: Record<string, { rows: number; fraud_count: number; fraud_rate_pct: number }>
  }
  cost_matrix: { fn_cost: number; fp_cost: number }
  best_overall_model: string
  best_gbdt_model: string
  models: Array<{
    model: string
    calibrator_method: string
    blend_weights?: Record<string, number>
    val_pr_auc: number
    test_pr_auc: number
    test_roc_auc: number
    test_recall_at_fpr_1pct: number
    test_f1: number
    raw_brier: number
    cal_brier: number
    raw_ece: number
    cal_ece: number
    raw_cost_per_10k: number
    cal_cost_per_10k: number
    train_time_sec: number
  }>
  calibration_details: Array<{
    model: string
    selected_method: string
    methods: Record<string, CalibrationMethodRow>
  }>
  global_top_10_shap: Array<{ feature: string; mean_abs_shap: number }>
  drift_audit: {
    prediction_score_psi_val_to_test: number
    status: string
    top_feature_psis: Array<{ feature: string; psi_train_vs_test: number }>
  }
  onnx_serving: {
    model_name: string
    onnx_file: string
    onnx_size_kb: number
    max_abs_diff_vs_native: number
    parity_passed: boolean
    single_p50_ms: number
    single_p99_ms: number
  }
  total_time_sec: number
}

export interface BenchmarkBundle {
  phase1_eda: Record<string, unknown> | null
  phase2_models: {
    selection_metric: string
    tracks: Record<string, ModelTrackResult>
  } | null
  phase2_serving: Record<string, ServingBenchmarkRow> | null
  phase2_explain_drift: Record<string, ExplainTrackResult> | null
  phase3_infra: Phase3InfraBenchmark | null
  phase5_calibration?: {
    method: string
    tracks: Record<string, CalibrationTrackReport>
  } | null
  phase6_ieee_cis?: IeeeCisReport | null
  runtime_infra: RuntimeInfraStatus
}

