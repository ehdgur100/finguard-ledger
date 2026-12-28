import type {
  AccountItem,
  AuditLogItem,
  FdsConfigData,
  FraudCaseItem,
  JournalEntryItem,
  OverviewData,
  ReconciliationReport,
  ScenarioResult,
  TransferItem,
} from './types'

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
    ...init,
  })
  if (!res.ok) {
    let msg = `요청 실패 (${res.status})`
    try {
      const data = await res.json()
      if (data?.detail) msg = String(data.detail)
    } catch {
      // ignore parse errors
    }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}

export const api = {
  getOverview: () => requestJson<OverviewData>('/api/overview'),
  getAccounts: () => requestJson<AccountItem[]>('/api/accounts'),
  getTransfers: (limit = 60) => requestJson<TransferItem[]>(`/api/transfers?limit=${limit}`),
  createTransfer: (
    payload: {
      sender_account_id: string
      receiver_account_id: string
      amount_minor: number
      memo: string
      simulated_hour: number | null
    },
    idempotencyKey: string,
  ) =>
    requestJson<TransferItem>('/api/transfers', {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      body: JSON.stringify(payload),
    }),
  getCases: (status?: string) =>
    requestJson<FraudCaseItem[]>(status ? `/api/cases?status=${status}` : '/api/cases'),
  resolveCase: (
    caseId: string,
    payload: { action: 'APPROVE' | 'REJECT'; reviewer: string; note: string; freeze_sender: boolean },
  ) =>
    requestJson<{ status: string; transfer_status: string; resolution_entry_id: string }>(
      `/api/cases/${caseId}/resolve`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),
  getJournalEntries: (limit = 60) =>
    requestJson<JournalEntryItem[]>(`/api/ledger/entries?limit=${limit}`),
  reconcileLedger: () =>
    requestJson<ReconciliationReport>('/api/ledger/reconcile', { method: 'POST' }),
  freezeAccount: (accountId: string, reason = '운영 콘솔에서 수동 동결') =>
    requestJson<AccountItem>(`/api/accounts/${accountId}/freeze`, {
      method: 'POST',
      body: JSON.stringify({ actor: 'RISK_OFFICER', reason }),
    }),
  unfreezeAccount: (accountId: string, reason = '운영 콘솔에서 동결 해제') =>
    requestJson<AccountItem>(`/api/accounts/${accountId}/unfreeze`, {
      method: 'POST',
      body: JSON.stringify({ actor: 'RISK_OFFICER', reason }),
    }),
  getFdsConfig: () => requestJson<FdsConfigData>('/api/fds/config'),
  patchFdsConfig: (patch: Partial<FdsConfigData>) =>
    requestJson<FdsConfigData>('/api/fds/config', {
      method: 'PATCH',
      body: JSON.stringify(patch),
    }),
  retrainFds: () =>
    requestJson<{ status: string; ml_model: FdsConfigData['ml_model'] }>('/api/fds/retrain', {
      method: 'POST',
    }),
  getAuditLogs: (limit = 80) => requestJson<AuditLogItem[]>(`/api/audit-logs?limit=${limit}`),
  startSimulator: () =>
    requestJson<{ running: boolean }>('/api/simulator/start', { method: 'POST' }),
  stopSimulator: () =>
    requestJson<{ running: boolean }>('/api/simulator/stop', { method: 'POST' }),
  runScenario: (name: string) =>
    requestJson<ScenarioResult>(`/api/simulator/scenario/${name}`, { method: 'POST' }),
  getIeeeSamples: () => requestJson<import('./types').IeeeSampleItem[]>('/api/fds/ieee-samples'),
  scoreIeeeSample: (sample_id: string) =>
    requestJson<import('./types').IeeeScoreResult>('/api/fds/score-ieee-sample', {
      method: 'POST',
      body: JSON.stringify({ sample_id }),
    }),
  getBenchmarks: () => requestJson<import('./types').BenchmarkBundle>('/api/analytics/benchmarks'),
}

export function formatKrw(minor: number): string {
  return `${minor.toLocaleString('ko-KR')}원`
}

export function formatDateTime(iso: string): string {
  // Backend stores naive UTC ISO timestamps; append Z if no offset exists
  const normalized = /Z$|[+-]\d{2}:\d{2}$/.test(iso) ? iso : `${iso}Z`
  const date = new Date(normalized)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString('ko-KR', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  })
}

export function decisionBadgeClass(decision: string): string {
  if (decision === 'APPROVE') return 'badge badge-ok'
  if (decision === 'HOLD') return 'badge badge-hold'
  if (decision === 'BLOCK') return 'badge badge-block'
  return 'badge badge-neutral'
}

export function decisionLabel(decision: string): string {
  if (decision === 'APPROVE') return '승인'
  if (decision === 'HOLD') return '보류'
  if (decision === 'BLOCK') return '차단'
  return decision
}

export function statusLabel(status: string): string {
  const map: Record<string, string> = {
    POSTED: '기표 완료',
    HELD: '보류 격리',
    RELEASED: '정산 완료',
    REVERSED: '역분개 환원',
    BLOCKED: '차단됨',
    OPEN: '심사 대기',
    APPROVED: '승인 완료',
    REJECTED: '거절 완료',
    ACTIVE: '정상',
    FROZEN: '동결',
  }
  return map[status] ?? status
}

export function entryTypeLabel(entryType: string): string {
  const map: Record<string, string> = {
    DEPOSIT: '입금',
    TRANSFER: '일반 송금',
    TRANSFER_HOLD: '보류 격리',
    HOLD_RELEASE: '심사 승인 정산',
    HOLD_REVERSAL: '심사 거절 역분개',
  }
  return map[entryType] ?? entryType
}

export function accountTypeLabel(accountType: string): string {
  const map: Record<string, string> = {
    SYSTEM_FUNDING: '시스템 발행',
    SUSPENSE_HOLD: '보류 에스크로',
    USER: '고객 계좌',
  }
  return map[accountType] ?? accountType
}
