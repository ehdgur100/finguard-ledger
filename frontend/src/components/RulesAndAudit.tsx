import { useState } from 'react'
import { RefreshCw, Save } from 'lucide-react'
import { api, formatDateTime } from '../api'
import type { AuditLogItem, FdsConfigData } from '../types'

interface Props {
  config: FdsConfigData | null
  auditLogs: AuditLogItem[]
  onRefresh: () => Promise<void>
}

export function RulesAndAudit({ config, auditLogs, onRefresh }: Props) {
  const [syncedAt, setSyncedAt] = useState<string | null>(config?.updated_at ?? null)
  const [holdThreshold, setHoldThreshold] = useState(() => String(config?.hold_threshold ?? 50))
  const [blockThreshold, setBlockThreshold] = useState(() => String(config?.block_threshold ?? 80))
  const [highAmount, setHighAmount] = useState(() => String(config?.high_amount_threshold ?? 3000000))
  const [velocityLimit, setVelocityLimit] = useState(() => String(config?.velocity_1m_limit ?? 3))
  const [cumulativeLimit, setCumulativeLimit] = useState(() => String(config?.cumulative_10m_limit ?? 5000000))
  const [saving, setSaving] = useState(false)
  const [retraining, setRetraining] = useState(false)
  const [feedback, setFeedback] = useState<{ kind: 'ok' | 'error'; text: string } | null>(null)

  if (config && config.updated_at !== syncedAt) {
    setSyncedAt(config.updated_at)
    setHoldThreshold(String(config.hold_threshold))
    setBlockThreshold(String(config.block_threshold))
    setHighAmount(String(config.high_amount_threshold))
    setVelocityLimit(String(config.velocity_1m_limit))
    setCumulativeLimit(String(config.cumulative_10m_limit))
  }

  const handleSaveConfig = async (e: React.FormEvent) => {
    e.preventDefault()
    setSaving(true)
    setFeedback(null)
    try {
      await api.patchFdsConfig({
        hold_threshold: Number.parseInt(holdThreshold, 10),
        block_threshold: Number.parseInt(blockThreshold, 10),
        high_amount_threshold: Number.parseInt(highAmount, 10),
        velocity_1m_limit: Number.parseInt(velocityLimit, 10),
        cumulative_10m_limit: Number.parseInt(cumulativeLimit, 10),
      })
      setFeedback({ kind: 'ok', text: 'FDS 임계치 설정이 저장되어 다음 송금부터 즉시 반영됩니다.' })
      await onRefresh()
    } catch (err) {
      setFeedback({ kind: 'error', text: err instanceof Error ? err.message : '설정 저장 실패' })
    } finally {
      setSaving(false)
    }
  }

  const handleRetrain = async () => {
    setRetraining(true)
    setFeedback(null)
    try {
      const res = await api.retrainFds()
      setFeedback({
        kind: 'ok',
        text: `IsolationForest 재학습 완료 (학습 샘플 ${res.ml_model.sample_count}건).`,
      })
      await onRefresh()
    } catch (err) {
      setFeedback({ kind: 'error', text: err instanceof Error ? err.message : '재학습 실패' })
    } finally {
      setRetraining(false)
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
      <div className="two-col-grid">
        <section className="panel" aria-label="FDS 룰 임계치 설정">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">FDS 동적 룰 임계치 튜닝</h2>
              <p className="panel-subtitle">서비스 재시작 없이 실시간 탐지 민감도를 조정합니다.</p>
            </div>
          </div>
          <div className="panel-body">
            <form className="form-stack" onSubmit={handleSaveConfig}>
              <div className="form-grid">
                <div className="field">
                  <label htmlFor="cfg-hold">보류(HOLD) 시작 점수</label>
                  <input
                    id="cfg-hold"
                    className="input mono"
                    type="number"
                    min={10}
                    max={95}
                    value={holdThreshold}
                    onChange={(e) => setHoldThreshold(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="cfg-block">차단(BLOCK) 시작 점수</label>
                  <input
                    id="cfg-block"
                    className="input mono"
                    type="number"
                    min={20}
                    max={100}
                    value={blockThreshold}
                    onChange={(e) => setBlockThreshold(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="cfg-high-amount">단일 고액 기준 (원)</label>
                  <input
                    id="cfg-high-amount"
                    className="input mono"
                    type="number"
                    step={100000}
                    value={highAmount}
                    onChange={(e) => setHighAmount(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="cfg-velocity">1분 연속 송금 횟수 기준</label>
                  <input
                    id="cfg-velocity"
                    className="input mono"
                    type="number"
                    min={1}
                    max={50}
                    value={velocityLimit}
                    onChange={(e) => setVelocityLimit(e.target.value)}
                  />
                </div>
              </div>
              <div className="field">
                <label htmlFor="cfg-cumulative">10분 누적 송금 한도 (원)</label>
                <input
                  id="cfg-cumulative"
                  className="input mono"
                  type="number"
                  step={500000}
                  value={cumulativeLimit}
                  onChange={(e) => setCumulativeLimit(e.target.value)}
                />
              </div>

              <button id="btn-save-fds-config" type="submit" className="btn btn-primary" disabled={saving}>
                <Save size={14} />
                {saving ? '저장 중...' : '임계치 설정 저장'}
              </button>
              {feedback && <div className={`inline-feedback ${feedback.kind}`}>{feedback.text}</div>}
            </form>
          </div>
        </section>

        <section className="panel" aria-label="IsolationForest ML 모델 정보">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">비지도 ML 모델 (IsolationForest)</h2>
              <p className="panel-subtitle">외부 API 없이 scikit-learn으로 로컬 학습·추론합니다.</p>
            </div>
            <button
              id="btn-retrain-ml"
              type="button"
              className="btn"
              onClick={handleRetrain}
              disabled={retraining}
            >
              <RefreshCw size={14} />
              {retraining ? '재학습 중...' : '모델 재학습'}
            </button>
          </div>
          <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
            <div className="kv-grid" style={{ gridTemplateColumns: 'repeat(2, minmax(0, 1fr))' }}>
              <div className="kv-box">
                <div className="kv-label">알고리즘</div>
                <div className="kv-value">{config?.ml_model.algorithm ?? '-'}</div>
              </div>
              <div className="kv-box">
                <div className="kv-label">트리 개수 (n_estimators)</div>
                <div className="kv-value mono">{config?.ml_model.n_estimators ?? 120}</div>
              </div>
              <div className="kv-box">
                <div className="kv-label">학습 샘플 수</div>
                <div className="kv-value mono">{config?.ml_model.sample_count ?? 0}건</div>
              </div>
              <div className="kv-box">
                <div className="kv-label">최근 학습 시각</div>
                <div className="kv-value mono" style={{ fontSize: '12px' }}>
                  {config?.ml_model.trained_at ? formatDateTime(config.ml_model.trained_at) : '-'}
                </div>
              </div>
            </div>
            <div>
              <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--ink-secondary)', marginBottom: '6px' }}>
                입력 피처 (7차원 벡터)
              </div>
              <div className="reason-list">
                {(config?.ml_model.features ?? []).map((f) => (
                  <span key={f} className="reason-chip mono">
                    {f}
                  </span>
                ))}
              </div>
            </div>
          </div>
        </section>
      </div>

      {/* Audit Trail */}
      <section className="panel" aria-label="불변 감사 로그">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">불변 감사 로그 (Audit Trail)</h2>
            <p className="panel-subtitle">송금 판정, 심사 승인/거절, 계좌 동결, 설정 변경, 대사 이력</p>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>시각</th>
                <th>이벤트</th>
                <th>수행자</th>
                <th>대상</th>
                <th>상세 요약</th>
              </tr>
            </thead>
            <tbody>
              {auditLogs.map((log) => (
                <tr key={log.id}>
                  <td className="mono">#{log.id}</td>
                  <td className="mono" style={{ fontSize: '12px' }}>
                    {formatDateTime(log.created_at)}
                  </td>
                  <td>
                    <span className="badge badge-neutral mono">{log.event_type}</span>
                  </td>
                  <td>{log.actor}</td>
                  <td className="mono" style={{ fontSize: '12px' }}>
                    {log.target_type} · {log.target_id.slice(0, 12)}
                  </td>
                  <td
                    className="mono"
                    style={{
                      fontSize: '11px',
                      color: 'var(--ink-secondary)',
                      maxWidth: '380px',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                    title={JSON.stringify(log.detail)}
                  >
                    {JSON.stringify(log.detail)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
