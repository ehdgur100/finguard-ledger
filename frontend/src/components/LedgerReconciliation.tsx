import { Fragment, useState } from 'react'
import { CheckCircle2, ChevronDown, ChevronRight, Lock, RefreshCw, Unlock, XCircle } from 'lucide-react'
import {
  accountTypeLabel,
  api,
  entryTypeLabel,
  formatDateTime,
  formatKrw,
  statusLabel,
} from '../api'
import type { AccountItem, JournalEntryItem, ReconciliationReport } from '../types'

interface Props {
  accounts: AccountItem[]
  entries: JournalEntryItem[]
  reconciliation: ReconciliationReport | null
  onReconcile: () => Promise<void>
  onRefresh: () => Promise<void>
}

export function LedgerReconciliation({
  accounts,
  entries,
  reconciliation,
  onReconcile,
  onRefresh,
}: Props) {
  const [expandedId, setExpandedId] = useState<string | null>(entries[0]?.id ?? null)
  const [busyRecon, setBusyRecon] = useState(false)
  const [busyAccount, setBusyAccount] = useState<string | null>(null)

  const handleRunRecon = async () => {
    setBusyRecon(true)
    try {
      await onReconcile()
    } finally {
      setBusyRecon(false)
    }
  }

  const handleToggleFreeze = async (acc: AccountItem) => {
    setBusyAccount(acc.id)
    try {
      if (acc.status === 'FROZEN') {
        await api.unfreezeAccount(acc.id)
      } else {
        await api.freezeAccount(acc.id)
      }
      await onRefresh()
    } finally {
      setBusyAccount(null)
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      {/* Reconciliation Report Panel */}
      <section className="panel" aria-label="원장 정산 대사 검증">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">복식부기 5대 불변조건 정산 대사</h2>
            <p className="panel-subtitle">
              {reconciliation
                ? `최근 검사: ${formatDateTime(reconciliation.checked_at)} · 전표 ${reconciliation.journal_entry_count}건 · 분개 ${reconciliation.posting_count}건`
                : '정산 대사를 실행해 원장 무결성을 검증하세요.'}
            </p>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            {reconciliation && (
              <span className={`badge ${reconciliation.is_balanced ? 'badge-ok' : 'badge-block'}`}>
                {reconciliation.is_balanced ? '100% 일치' : '불일치 감지'}
              </span>
            )}
            <button
              id="btn-run-reconcile"
              type="button"
              className="btn btn-primary"
              onClick={handleRunRecon}
              disabled={busyRecon}
            >
              <RefreshCw size={14} />
              {busyRecon ? '검사 중...' : '원장 정산 대사 실행'}
            </button>
          </div>
        </div>
        {reconciliation && (
          <div className="check-list" id="reconciliation-checklist">
            {reconciliation.checks.map((chk) => (
              <div key={chk.name} className="check-row">
                <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                  {chk.passed ? (
                    <CheckCircle2 size={17} color="var(--status-ok)" />
                  ) : (
                    <XCircle size={17} color="var(--status-block)" />
                  )}
                  <div>
                    <div style={{ fontWeight: 600, fontSize: '13px' }}>{chk.label}</div>
                    <div style={{ fontSize: '12px', color: 'var(--ink-muted)' }}>{chk.detail}</div>
                  </div>
                </div>
                <span className={`badge ${chk.passed ? 'badge-ok' : 'badge-block'}`}>
                  {chk.passed ? '통과' : '위배'}
                </span>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Accounts Table */}
      <section className="panel" aria-label="계좌 잔액 목록">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">전체 계좌 잔액 현황 (시스템 계정 포함)</h2>
            <p className="panel-subtitle">
              모든 계좌의 잔액 합계는 항상 0원(Zero-Sum)입니다. 현재 합계:{' '}
              <strong className="mono">
                {formatKrw(accounts.reduce((acc, row) => acc + row.balance_minor, 0))}
              </strong>
            </p>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>계좌 ID</th>
                <th>소유자 / 계정명</th>
                <th>유형</th>
                <th>상태</th>
                <th className="text-right">낙관적 락 Ver.</th>
                <th className="text-right">잔액</th>
                <th className="text-right">제어</th>
              </tr>
            </thead>
            <tbody>
              {accounts.map((acc) => (
                <tr key={acc.id}>
                  <td className="mono" style={{ fontWeight: 500 }}>
                    {acc.id}
                  </td>
                  <td>
                    {acc.owner_name}
                    {acc.is_blacklisted && (
                      <span className="badge badge-block" style={{ marginLeft: '8px' }}>
                        제재대상
                      </span>
                    )}
                  </td>
                  <td>
                    <span className={`badge ${acc.account_type === 'USER' ? 'badge-neutral' : 'badge-info'}`}>
                      {accountTypeLabel(acc.account_type)}
                    </span>
                  </td>
                  <td>
                    <span className={`badge ${acc.status === 'ACTIVE' ? 'badge-ok' : 'badge-block'}`}>
                      {statusLabel(acc.status)}
                    </span>
                  </td>
                  <td className="text-right mono">v{acc.version}</td>
                  <td
                    className="text-right mono"
                    style={{
                      fontWeight: 600,
                      color: acc.balance_minor < 0 ? 'var(--ink-secondary)' : 'var(--ink-primary)',
                    }}
                  >
                    {formatKrw(acc.balance_minor)}
                  </td>
                  <td className="text-right">
                    {acc.account_type === 'USER' ? (
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={busyAccount === acc.id}
                        onClick={() => handleToggleFreeze(acc)}
                      >
                        {acc.status === 'FROZEN' ? <Unlock size={12} /> : <Lock size={12} />}
                        {acc.status === 'FROZEN' ? '해제' : '동결'}
                      </button>
                    ) : (
                      <span style={{ fontSize: '11px', color: 'var(--ink-muted)' }}>시스템</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Journal Entries */}
      <section className="panel" aria-label="복식부기 전표 목록">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">복식부기 전표(Journal Entry) 내역</h2>
            <p className="panel-subtitle">행을 클릭하면 차변(DEBIT)과 대변(CREDIT) 분개 쌍을 확인할 수 있습니다.</p>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th style={{ width: '32px' }}></th>
                <th>생성 시각</th>
                <th>전표 유형</th>
                <th>설명</th>
                <th className="text-right">차변 합계</th>
                <th className="text-right">대변 합계</th>
                <th>정합성</th>
              </tr>
            </thead>
            <tbody>
              {entries.map((entry) => {
                const open = expandedId === entry.id
                return (
                  <Fragment key={entry.id}>
                    <tr
                      className="clickable"
                      onClick={() => setExpandedId(open ? null : entry.id)}
                    >
                      <td>{open ? <ChevronDown size={15} /> : <ChevronRight size={15} />}</td>
                      <td className="mono" style={{ fontSize: '12px' }}>
                        {formatDateTime(entry.created_at)}
                      </td>
                      <td>
                        <span className="badge badge-neutral">{entryTypeLabel(entry.entry_type)}</span>
                      </td>
                      <td>
                        {entry.description}
                        <span className="sub-text mono">{entry.idempotency_key ?? entry.id}</span>
                      </td>
                      <td className="text-right mono">{formatKrw(entry.debit_total)}</td>
                      <td className="text-right mono">{formatKrw(entry.credit_total)}</td>
                      <td>
                        <span className={`badge ${entry.is_balanced ? 'badge-ok' : 'badge-block'}`}>
                          {entry.is_balanced ? '일치' : '불일치'}
                        </span>
                      </td>
                    </tr>
                    {open && (
                      <tr>
                        <td colSpan={7} style={{ padding: 0 }}>
                          <div className="posting-detail">
                            {entry.postings.map((p) => (
                              <div key={p.id} className="posting-line">
                                <div>
                                  <span
                                    className={`badge ${
                                      p.direction === 'DEBIT' ? 'badge-hold' : 'badge-ok'
                                    }`}
                                    style={{ marginRight: '8px' }}
                                  >
                                    {p.direction === 'DEBIT' ? '차변 DEBIT (-)' : '대변 CREDIT (+)'}
                                  </span>
                                  <strong>{p.owner_name}</strong>{' '}
                                  <span className="mono" style={{ color: 'var(--ink-muted)' }}>
                                    ({p.account_id})
                                  </span>
                                </div>
                                <span className="mono" style={{ fontWeight: 600 }}>
                                  {formatKrw(p.amount_minor)}
                                </span>
                              </div>
                            ))}
                          </div>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
