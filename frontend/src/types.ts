export type ViewTab = 'monitor' | 'cases' | 'ledger' | 'rules'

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

export interface RiskAssessmentItem {
  id: string
  final_score: number
  rule_score: number
  ml_score: number
  decision: 'APPROVE' | 'HOLD' | 'BLOCK'
  reason_codes: string[]
  reason_labels: string[]
  feature_snapshot: Record<string, number>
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
