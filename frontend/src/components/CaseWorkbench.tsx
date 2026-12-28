import { useEffect, useState } from 'react'
import { CheckCircle2, XCircle } from 'lucide-react'
import { api, formatDateTime, formatKrw, statusLabel } from '../api'
import type { FraudCaseItem } from '../types'

interface Props {
  cases: FraudCaseItem[]
  onRefresh: () => Promise<void>
}

export function CaseWorkbench({ cases, onRefresh }: Props) {
  const [filter, setFilter] = useState<'OPEN' | 'APPROVED' | 'REJECTED'>('OPEN')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [reviewer, setReviewer] = useState('김심사(FDS)')
  const [note, setNote] = useState('')
  const [freezeSender, setFreezeSender] = useState(true)
  const [busy, setBusy] = useState(false)
  const [feedback, setFeedback] = useState<{ kind: 'ok' | 'error'; text: string } | null>(null)

  const filtered = cases.filter((c) => c.status === filter)

  useEffect(() => {
    if (filtered.length === 0) {
      setSelectedId(null)
    } else if (!selectedId || !filtered.some((c) => c.id === selectedId)) {
      setSelectedId(filtered[0].id)
    }
  }, [filter, cases, selectedId, filtered])

  const active = filtered.find((c) => c.id === selectedId) ?? null

  const handleResolve = async (action: 'APPROVE' | 'REJECT') => {
    if (!active) return
    setBusy(true)
    setFeedback(null)
    try {
      await api.resolveCase(active.id, {
        action,
        reviewer: reviewer.trim() || '김심사(FDS)',
        note: note.trim(),
        freeze_sender: action === 'REJECT' ? freezeSender : false,
      })
      setNote('')
      setFeedback({
        kind: 'ok',
        text:
          action === 'APPROVE'
            ? '승인 정산(HOLD_RELEASE) 완료: 에스크로 보류 금액이 수취인에게 기표되었습니다.'
            : '거절 역분개(HOLD_REVERSAL) 완료: 에스크로 보류 금액이 송금인에게 환원되었습니다.',
      })
      await onRefresh()
    } catch (err) {
      setFeedback({ kind: 'error', text: err instanceof Error ? err.message : '심사 처리 실패' })
    } finally {
      setBusy(false)
    }
  }

  const countByStatus = (s: string) => cases.filter((c) => c.status === s).length

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '12px' }}>
        <div className="tab-group" role="tablist" aria-label="심사 상태 필터">
          {(['OPEN', 'APPROVED', 'REJECTED'] as const).map((s) => (
            <button
              key={s}
              id={`tab-case-${s.toLowerCase()}`}
              type="button"
              role="tab"
              aria-selected={filter === s}
              className={`tab-btn ${filter === s ? 'active' : ''}`}
              onClick={() => {
                setFilter(s)
                setFeedback(null)
              }}
            >
              {statusLabel(s)} ({countByStatus(s)})
            </button>
          ))}
        </div>
        {feedback && <div className={`inline-feedback ${feedback.kind}`}>{feedback.text}</div>}
      </div>

      <div className="case-grid">
        <section className="panel" aria-label="심사 케이스 목록">
          <div className="panel-header">
            <h2 className="panel-title">보류 케이스 목록</h2>
            <span style={{ fontSize: '12px', color: 'var(--ink-muted)' }}>{filtered.length}건</span>
          </div>
          {filtered.length === 0 ? (
            <div className="empty-state">현재 상태의 심사 케이스가 없습니다.</div>
          ) : (
            <div className="case-list">
              {filtered.map((item) => (
                <button
                  key={item.id}
                  id={`case-item-${item.id.slice(0, 8)}`}
                  type="button"
                  className={`case-item ${item.id === active?.id ? 'selected' : ''}`}
                  onClick={() => setSelectedId(item.id)}
                >
                  <div className="case-item-top">
                    <span style={{ fontWeight: 600, color: 'var(--ink-primary)' }}>
                      {item.sender_name} → {item.receiver_name}
                    </span>
                    <span
                      className={`badge ${
                        item.status === 'OPEN'
                          ? 'badge-hold'
                          : item.status === 'APPROVED'
                            ? 'badge-ok'
                            : 'badge-block'
                      }`}
                    >
                      {item.assessment.final_score}점
                    </span>
                  </div>
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      fontSize: '12px',
                      color: 'var(--ink-secondary)',
                    }}
                  >
                    <span className="mono">{formatKrw(item.amount_minor)}</span>
                    <span>{formatDateTime(item.created_at)}</span>
                  </div>
                  <span className="sub-text" style={{ marginTop: '4px' }}>
                    {item.assessment.reason_labels.slice(0, 2).join(' · ') || '이상 패턴 감지'}
                  </span>
                </button>
              ))}
            </div>
          )}
        </section>

        <section className="panel" aria-label="케이스 상세 심사">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">케이스 상세 & 정산/역분개 처리</h2>
              <p className="panel-subtitle">
                보류(HOLD) 자금은 SYS-SUSPENSE-HOLD 에스크로 계정에 안전하게 격리되어 있습니다.
              </p>
            </div>
          </div>
          {!active ? (
            <div className="empty-state">왼쪽 목록에서 심사할 케이스를 선택해 주세요.</div>
          ) : (
            <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '12px', flexWrap: 'wrap' }}>
                <div>
                  <div style={{ fontSize: '16px', fontWeight: 700 }}>
                    {active.sender_name} ({active.sender_account_id}) → {active.receiver_name} ({active.receiver_account_id})
                  </div>
                  <div className="sub-text mono" style={{ marginTop: '3px' }}>
                    케이스 ID: {active.id} · 적요: {active.memo || '-'}
                  </div>
                </div>
                <div className="mono" style={{ fontSize: '20px', fontWeight: 700 }}>
                  {formatKrw(active.amount_minor)}
                </div>
              </div>

              {/* Risk Score Breakdown */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                {[
                  { label: '최종 리스크 점수 (룰 70% + ML 30%)', score: active.assessment.final_score },
                  { label: '룰 엔진 점수 (규칙 기반)', score: active.assessment.rule_score },
                  {
                    label: active.assessment.ml_explanation?.runtime === 'ONNX GBDT + IsolationForest'
                      ? `ML 점수 (ONNX 보정 ${active.assessment.ml_explanation.calibrator_method} + IsolationForest)`
                      : 'IsolationForest 이상치 점수 (비지도 ML)',
                    score: active.assessment.ml_score,
                  },
                ].map((bar) => (
                  <div key={bar.label} className="score-row">
                    <div className="score-label-row">
                      <span>{bar.label}</span>
                      <span className="mono" style={{ fontWeight: 600 }}>
                        {bar.score} / 100
                      </span>
                    </div>
                    <div className="score-track">
                      <div
                        className={`score-fill ${
                          bar.score >= 80 ? 'block' : bar.score >= 50 ? 'hold' : 'ok'
                        }`}
                        style={{ width: `${Math.min(100, Math.max(0, bar.score))}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>

              {/* Reason codes */}
              <div>
                <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--ink-secondary)', marginBottom: '6px' }}>
                  탐지 사유 해설
                </div>
                <div className="reason-list">
                  {active.assessment.reason_labels.length > 0 ? (
                    active.assessment.reason_labels.map((lbl, idx) => (
                      <span key={lbl} className="reason-chip">
                        {lbl} <span className="mono" style={{ color: 'var(--ink-muted)' }}>({active.assessment.reason_codes[idx]})</span>
                      </span>
                    ))
                  ) : (
                    <span className="reason-chip">사유 없음</span>
                  )}
                </div>
              </div>

              {/* Real-time per-transaction SHAP explanation */}
              {active.assessment.ml_explanation && active.assessment.ml_explanation.top_contributors.length > 0 && (() => {
                const exp = active.assessment.ml_explanation!
                const maxAbs = Math.max(...exp.top_contributors.map((c) => Math.abs(c.contribution)), 0.01)
                return (
                  <div
                    style={{
                      border: '1px solid var(--border-hairline)',
                      borderRadius: '8px',
                      padding: '12px 14px',
                      background: 'var(--bg-muted)',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: '8px',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px' }}>
                      <span style={{ fontSize: '12px', fontWeight: 600, color: 'var(--ink-primary)' }}>
                        실시간 거래별 SHAP 기여도 (Top 5)
                      </span>
                      <span className="mono" style={{ fontSize: '11px', color: 'var(--ink-secondary)' }}>
                        {exp.method === 'tree_shap' ? 'TreeSHAP' : exp.method} · {exp.calibrator_method} · 점수 {exp.score} (보정 {(exp.calibrated_prob * 100).toFixed(2)}% / 기준 {((exp.threshold_cost ?? 0.015) * 100).toFixed(2)}%) · {exp.latency_ms.toFixed(3)}ms
                      </span>
                    </div>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                      {exp.top_contributors.map((c) => {
                        const pos = c.contribution >= 0
                        const pct = Math.max(4, (Math.abs(c.contribution) / maxAbs) * 100)
                        return (
                          <div
                            key={c.feature}
                            style={{
                              display: 'grid',
                              gridTemplateColumns: 'minmax(130px, 1.3fr) minmax(80px, 1fr) 76px',
                              alignItems: 'center',
                              gap: '10px',
                              fontSize: '12px',
                            }}
                          >
                            <span style={{ color: 'var(--ink-primary)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                              {c.label} <span className="mono" style={{ color: 'var(--ink-muted)', fontSize: '11px' }}>({c.value})</span>
                            </span>
                            <div style={{ height: '7px', borderRadius: '4px', background: 'rgba(148,163,184,0.22)', overflow: 'hidden' }}>
                              <div
                                style={{
                                  height: '100%',
                                  width: `${pct}%`,
                                  borderRadius: '4px',
                                  background: pos ? 'var(--status-block)' : 'var(--status-ok)',
                                }}
                              />
                            </div>
                            <span
                              className="mono"
                              style={{
                                textAlign: 'right',
                                fontWeight: 600,
                                color: pos ? 'var(--status-block)' : 'var(--status-ok)',
                              }}
                            >
                              {pos ? '+' : ''}{c.contribution.toFixed(4)}
                            </span>
                          </div>
                        )
                      })}
                    </div>
                  </div>
                )
              })()}

              {/* Feature Snapshot */}
              <div>
                <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--ink-secondary)', marginBottom: '6px' }}>
                  판정 시점 추출 피처 스냅샷
                </div>
                <div className="kv-grid">
                  <div className="kv-box">
                    <div className="kv-label">1분 내 이전 송금</div>
                    <div className="kv-value">{Number(active.assessment.feature_snapshot.tx_count_1m ?? 0)}회</div>
                  </div>
                  <div className="kv-box">
                    <div className="kv-label">10분 누적 송금액</div>
                    <div className="kv-value mono">
                      {formatKrw(Number(active.assessment.feature_snapshot.amount_sum_10m ?? 0))}
                    </div>
                  </div>
                  <div className="kv-box">
                    <div className="kv-label">금액 Z-score 이탈</div>
                    <div className="kv-value mono">
                      {Number(active.assessment.feature_snapshot.amount_zscore ?? 0)}σ
                    </div>
                  </div>
                  <div className="kv-box">
                    <div className="kv-label">신규 수취인 여부</div>
                    <div className="kv-value">
                      {active.assessment.feature_snapshot.is_new_beneficiary === 1 ? '신규 수취인' : '기존 거래처'}
                    </div>
                  </div>
                  <div className="kv-box">
                    <div className="kv-label">거래 시각(KST)</div>
                    <div className="kv-value mono">
                      {String(active.assessment.feature_snapshot.hour_kst ?? 0).padStart(2, '0')}시
                      {active.assessment.feature_snapshot.is_night_hour === 1 ? ' (심야)' : ''}
                    </div>
                  </div>
                  <div className="kv-box">
                    <div className="kv-label">평소 평균 송금액</div>
                    <div className="kv-value mono">
                      {formatKrw(Number(active.assessment.feature_snapshot.prior_mean_amount ?? 0))}
                    </div>
                  </div>
                </div>
              </div>

              {/* Action Controls or Resolution Summary */}
              {active.status === 'OPEN' ? (
                <div
                  style={{
                    borderTop: '1px solid var(--border-hairline)',
                    paddingTop: '16px',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '12px',
                  }}
                >
                  <div className="form-grid">
                    <div className="field">
                      <label htmlFor="case-reviewer">심사 담당자</label>
                      <input
                        id="case-reviewer"
                        className="input"
                        type="text"
                        value={reviewer}
                        onChange={(e) => setReviewer(e.target.value)}
                      />
                    </div>
                    <div className="field">
                      <label htmlFor="case-note">심사 메모</label>
                      <input
                        id="case-note"
                        className="input"
                        type="text"
                        placeholder="예: 고객 유선 본인 확인 완료"
                        value={note}
                        onChange={(e) => setNote(e.target.value)}
                      />
                    </div>
                  </div>
                  <label className="checkbox-row">
                    <input
                      id="case-freeze-sender"
                      type="checkbox"
                      checked={freezeSender}
                      onChange={(e) => setFreezeSender(e.target.checked)}
                    />
                    거절 시 송금 계좌({active.sender_account_id}) 추가 사고 방지를 위해 자동 동결
                  </label>
                  <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
                    <button
                      id="btn-case-approve"
                      type="button"
                      className="btn btn-ok"
                      onClick={() => handleResolve('APPROVE')}
                      disabled={busy}
                    >
                      <CheckCircle2 size={15} />
                      승인 정산 (수취인 지급)
                    </button>
                    <button
                      id="btn-case-reject"
                      type="button"
                      className="btn btn-danger"
                      onClick={() => handleResolve('REJECT')}
                      disabled={busy}
                    >
                      <XCircle size={15} />
                      거절 역분개 (송금인 환원)
                    </button>
                  </div>
                </div>
              ) : (
                <div className="scenario-result">
                  <p className="scenario-result-title">
                    처리 완료 · {statusLabel(active.status)} ({active.reviewer ?? '-'})
                  </p>
                  <p className="scenario-result-summary">
                    메모: {active.resolution_note || '없음'} · 처리 시각:{' '}
                    {active.resolved_at ? formatDateTime(active.resolved_at) : '-'}
                  </p>
                </div>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  )
}
