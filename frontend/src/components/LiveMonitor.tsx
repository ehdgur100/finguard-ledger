import { useMemo, useState } from 'react'
import { Play, RefreshCw, ShieldAlert, Square, Zap } from 'lucide-react'
import {
  api,
  decisionBadgeClass,
  decisionLabel,
  formatDateTime,
  formatKrw,
  statusLabel,
} from '../api'
import type { AccountItem, OverviewData, ScenarioResult, TransferItem } from '../types'

interface Props {
  overview: OverviewData | null
  accounts: AccountItem[]
  transfers: TransferItem[]
  onRefresh: () => Promise<void>
}

const SCENARIOS = [
  { id: 'account_takeover', label: '계정 탈취 연쇄송금' },
  { id: 'structuring', label: '쪼개기 송금' },
  { id: 'blacklist_hit', label: '블랙리스트 송금' },
  { id: 'double_spend_race', label: '동시 중복송금 방어' },
  { id: 'idempotency_replay', label: '멱등성 중복요청 검증' },
]

function generateKey() {
  return `manual-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`
}

export function LiveMonitor({ overview, accounts, transfers, onRefresh }: Props) {
  const userAccounts = useMemo(
    () => accounts.filter((a) => a.account_type === 'USER'),
    [accounts],
  )
  const [senderId, setSenderId] = useState('ACC-1001')
  const [receiverId, setReceiverId] = useState('ACC-1002')
  const [amount, setAmount] = useState('250000')
  const [memo, setMemo] = useState('수동 송금 테스트')
  const [idemKey, setIdemKey] = useState(() => generateKey())
  const [pinKey, setPinKey] = useState(false)
  const [simNight, setSimNight] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [feedback, setFeedback] = useState<{ kind: 'ok' | 'warn' | 'error'; text: string } | null>(
    null,
  )

  const [scenarioLoading, setScenarioLoading] = useState<string | null>(null)
  const [scenarioResult, setScenarioResult] = useState<ScenarioResult | null>(null)
  const [simBusy, setSimBusy] = useState(false)

  const handleToggleSimulator = async () => {
    setSimBusy(true)
    try {
      if (overview?.simulator_running) {
        await api.stopSimulator()
      } else {
        await api.startSimulator()
      }
      await onRefresh()
    } catch (err) {
      setFeedback({ kind: 'error', text: err instanceof Error ? err.message : '시뮬레이터 오류' })
    } finally {
      setSimBusy(false)
    }
  }

  const handleRunScenario = async (scenarioId: string) => {
    setScenarioLoading(scenarioId)
    setFeedback(null)
    try {
      const result = await api.runScenario(scenarioId)
      setScenarioResult(result)
      await onRefresh()
    } catch (err) {
      setFeedback({ kind: 'error', text: err instanceof Error ? err.message : '시나리오 실행 오류' })
    } finally {
      setScenarioLoading(null)
    }
  }

  const handleTransferSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    const amountMinor = Number.parseInt(amount, 10)
    if (!Number.isFinite(amountMinor) || amountMinor <= 0) {
      setFeedback({ kind: 'error', text: '송금액은 0보다 큰 정수(원 단위)로 입력해 주세요.' })
      return
    }
    setSubmitting(true)
    setFeedback(null)
    try {
      const tx = await api.createTransfer(
        {
          sender_account_id: senderId,
          receiver_account_id: receiverId,
          amount_minor: amountMinor,
          memo: memo.trim(),
          simulated_hour: simNight ? 2 : 14,
        },
        idemKey.trim(),
      )
      if (tx.idempotent_replay) {
        setFeedback({
          kind: 'warn',
          text: `중복 요청 감지(Idempotency Replay): 동일 번호표(${idemKey})로 이미 처리된 거래를 반환했습니다. 이중 출금되지 않았습니다.`,
        })
      } else {
        const score = tx.assessment?.final_score ?? 0
        setFeedback({
          kind: tx.decision === 'APPROVE' ? 'ok' : tx.decision === 'HOLD' ? 'warn' : 'error',
          text: `처리 완료 · 판정: ${decisionLabel(tx.decision)} (리스크 ${score}점) · 상태: ${statusLabel(tx.status)}`,
        })
      }
      if (!pinKey) setIdemKey(generateKey())
      await onRefresh()
    } catch (err) {
      setFeedback({
        kind: 'error',
        text: err instanceof Error ? err.message : '송금 요청 처리 중 오류가 발생했습니다.',
      })
    } finally {
      setSubmitting(false)
    }
  }

  const holdCount = overview?.decision_counts.HOLD ?? 0
  const blockCount = overview?.decision_counts.BLOCK ?? 0

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      {/* Top KPI Row */}
      <section className="kpi-grid" aria-label="핵심 운영 지표">
        <div className="kpi-card">
          <div className="kpi-label">총 처리 거래액</div>
          <div className="kpi-value mono">{formatKrw(overview?.total_volume_minor ?? 0)}</div>
          <div className="kpi-meta">누적 요청 {overview?.total_transfers ?? 0}건 (기표·보류 기준)</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">보류 · 차단 탐지</div>
          <div className="kpi-value warn">
            {holdCount + blockCount}건
          </div>
          <div className="kpi-meta">
            보류 {holdCount}건 · 차단 {blockCount}건 · 미처리 케이스 {overview?.open_cases ?? 0}건
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">에스크로 보류 잔액</div>
          <div className="kpi-value mono">
            {formatKrw(overview?.suspense_hold_balance_minor ?? 0)}
          </div>
          <div className="kpi-meta">SYS-SUSPENSE-HOLD 계정 격리 금액</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">원장 대차 정합성</div>
          <div className={`kpi-value ${overview?.is_balanced ? 'ok' : 'danger'}`}>
            {overview?.is_balanced ? '100% 일치' : '불일치 감지'}
          </div>
          <div className="kpi-meta">검증 전표 {overview?.journal_entry_count ?? 0}건 · 합계 0원 유지</div>
        </div>
      </section>

      {/* Scenario Simulator Panel */}
      <section className="panel" aria-label="시나리오 시뮬레이터">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">실시간 트래픽 & 공격·동시성 시나리오 시뮬레이터</h2>
            <p className="panel-subtitle">
              외부 API 없이 로컬에서 정상 송금 스트림과 이상거래·중복송금 경합을 즉시 재현합니다.
            </p>
          </div>
          <button
            id="btn-toggle-simulator"
            type="button"
            className={`btn ${overview?.simulator_running ? 'btn-danger' : 'btn-primary'}`}
            onClick={handleToggleSimulator}
            disabled={simBusy}
          >
            {overview?.simulator_running ? <Square size={14} /> : <Play size={14} />}
            {overview?.simulator_running ? '실시간 트래픽 중지' : '실시간 트래픽 시작'}
          </button>
        </div>
        <div className="panel-body">
          <div className="scenario-bar">
            {SCENARIOS.map((scn) => (
              <button
                key={scn.id}
                id={`btn-scenario-${scn.id}`}
                type="button"
                className="btn btn-sm"
                onClick={() => handleRunScenario(scn.id)}
                disabled={scenarioLoading !== null}
              >
                {scenarioLoading === scn.id ? (
                  <RefreshCw size={13} />
                ) : scn.id === 'double_spend_race' || scn.id === 'idempotency_replay' ? (
                  <Zap size={13} />
                ) : (
                  <ShieldAlert size={13} />
                )}
                {scenarioLoading === scn.id ? '실행 중...' : scn.label}
              </button>
            ))}
          </div>

          {scenarioResult && (
            <div className="scenario-result" id="scenario-result-box">
              <p className="scenario-result-title">{scenarioResult.title}</p>
              <p className="scenario-result-summary">{scenarioResult.summary}</p>
              <ul className="scenario-highlights">
                {scenarioResult.highlights.map((h, i) => (
                  <li key={i}>{h}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </section>

      {/* Main Split: Feed + Manual Transfer */}
      <div className="split-grid">
        <section className="panel" aria-label="실시간 거래 피드">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">실시간 거래 & FDS 판정 피드</h2>
              <p className="panel-subtitle">최근 {transfers.length}건 · SSE로 신규 거래 즉시 반영</p>
            </div>
            <button id="btn-refresh-feed" type="button" className="btn btn-sm" onClick={onRefresh}>
              <RefreshCw size={13} />
              새로고침
            </button>
          </div>
          <div className="table-wrap">
            {transfers.length === 0 ? (
              <div className="empty-state">표시할 거래 내역이 없습니다.</div>
            ) : (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>시각</th>
                    <th>송금인 → 수취인</th>
                    <th className="text-right">금액</th>
                    <th className="text-right">리스크</th>
                    <th>판정 / 상태</th>
                    <th>탐지 사유</th>
                  </tr>
                </thead>
                <tbody>
                  {transfers.map((tx) => (
                    <tr key={tx.id}>
                      <td className="mono nowrap" style={{ fontSize: '12px', color: 'var(--ink-secondary)' }}>
                        {formatDateTime(tx.created_at)}
                        {tx.simulated_hour !== null && (
                          <span className="sub-text">{String(tx.simulated_hour).padStart(2, '0')}시 기준</span>
                        )}
                      </td>
                      <td>
                        <strong>{tx.sender_name}</strong> → <strong>{tx.receiver_name}</strong>
                        <span className="sub-text mono">
                          {tx.sender_account_id} → {tx.receiver_account_id}
                          {tx.memo ? ` · ${tx.memo}` : ''}
                        </span>
                      </td>
                      <td className="text-right mono nowrap" style={{ fontWeight: 600 }}>
                        {formatKrw(tx.amount_minor)}
                      </td>
                      <td className="text-right mono nowrap">
                        <strong
                          style={{
                            color:
                              (tx.assessment?.final_score ?? 0) >= 80
                                ? 'var(--status-block)'
                                : (tx.assessment?.final_score ?? 0) >= 50
                                  ? 'var(--status-hold)'
                                  : 'var(--status-ok)',
                          }}
                        >
                          {tx.assessment?.final_score ?? 0}점
                        </strong>
                        <span className="sub-text">
                          룰 {tx.assessment?.rule_score ?? 0} / ML {tx.assessment?.ml_score ?? 0}
                        </span>
                      </td>
                      <td>
                        <span className={decisionBadgeClass(tx.decision)}>
                          {decisionLabel(tx.decision)}
                        </span>
                        <span className="sub-text">{statusLabel(tx.status)}</span>
                      </td>
                      <td>
                        {tx.assessment && tx.assessment.reason_labels.length > 0 ? (
                          <div className="reason-list">
                            {tx.assessment.reason_labels.slice(0, 2).map((lbl) => (
                              <span key={lbl} className="reason-chip">
                                {lbl}
                              </span>
                            ))}
                            {tx.assessment.reason_labels.length > 2 && (
                              <span className="reason-chip">
                                +{tx.assessment.reason_labels.length - 2}
                              </span>
                            )}
                          </div>
                        ) : (
                          <span style={{ color: 'var(--ink-muted)', fontSize: '12px' }}>정상 패턴</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </section>

        {/* Manual Transfer Form */}
        <section className="panel" aria-label="수동 송금 및 멱등성 테스트">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">수동 송금 테스트</h2>
              <p className="panel-subtitle">동일 Idempotency-Key 재전송 및 심야 위험도 확인</p>
            </div>
          </div>
          <div className="panel-body">
            <form className="form-stack" onSubmit={handleTransferSubmit}>
              <div className="field">
                <label htmlFor="tx-sender">송금 계좌</label>
                <select
                  id="tx-sender"
                  className="select"
                  value={senderId}
                  onChange={(e) => setSenderId(e.target.value)}
                >
                  {userAccounts.map((acc) => (
                    <option key={acc.id} value={acc.id}>
                      {acc.owner_name} ({acc.id}) · {formatKrw(acc.balance_minor)}
                      {acc.status === 'FROZEN' ? ' [동결]' : ''}
                    </option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label htmlFor="tx-receiver">수취 계좌</label>
                <select
                  id="tx-receiver"
                  className="select"
                  value={receiverId}
                  onChange={(e) => setReceiverId(e.target.value)}
                >
                  {userAccounts.map((acc) => (
                    <option key={acc.id} value={acc.id}>
                      {acc.owner_name} ({acc.id})
                      {acc.is_blacklisted ? ' [제재대상]' : ''}
                    </option>
                  ))}
                </select>
              </div>
              <div className="form-grid">
                <div className="field">
                  <label htmlFor="tx-amount">송금액 (원, 정수)</label>
                  <input
                    id="tx-amount"
                    className="input mono"
                    type="number"
                    min={1000}
                    step={1000}
                    value={amount}
                    onChange={(e) => setAmount(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="tx-memo">적요 / 메모</label>
                  <input
                    id="tx-memo"
                    className="input"
                    type="text"
                    value={memo}
                    onChange={(e) => setMemo(e.target.value)}
                  />
                </div>
              </div>
              <div className="field">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <label htmlFor="tx-idem-key">Idempotency-Key (중복 방지 번호표)</label>
                  <button
                    type="button"
                    className="btn btn-sm"
                    style={{ padding: '2px 7px', fontSize: '11px' }}
                    onClick={() => setIdemKey(generateKey())}
                  >
                    새 키 생성
                  </button>
                </div>
                <input
                  id="tx-idem-key"
                  className="input mono"
                  type="text"
                  value={idemKey}
                  onChange={(e) => setIdemKey(e.target.value)}
                />
              </div>
              <label className="checkbox-row">
                <input
                  id="tx-pin-key"
                  type="checkbox"
                  checked={pinKey}
                  onChange={(e) => setPinKey(e.target.checked)}
                />
                전송 후 번호표 유지 (따닥 중복 요청 테스트)
              </label>
              <label className="checkbox-row">
                <input
                  id="tx-sim-night"
                  type="checkbox"
                  checked={simNight}
                  onChange={(e) => setSimNight(e.target.checked)}
                />
                새벽 02시 시뮬레이션으로 평가
              </label>

              <button
                id="btn-submit-transfer"
                type="submit"
                className="btn btn-primary"
                disabled={submitting}
              >
                {submitting ? '처리 중...' : '송금 요청 실행'}
              </button>

              {feedback && (
                <div className={`inline-feedback ${feedback.kind}`} id="transfer-feedback">
                  {feedback.text}
                </div>
              )}
            </form>
          </div>
        </section>
      </div>
    </div>
  )
}
