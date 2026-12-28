import { useEffect, useState } from 'react'
import { Cpu, Database, Gauge, Layers, Radio, ShieldCheck } from 'lucide-react'
import { api, decisionBadgeClass, decisionLabel } from '../api'
import type { BenchmarkBundle, IeeeSampleItem, IeeeScoreResult } from '../types'

interface BenchmarksViewProps {
  data: BenchmarkBundle | null
  loading: boolean
}

const TRACK_LABELS: Record<string, { title: string; desc: string }> = {
  ulb_real_world: {
    title: 'ULB 실제 카드 사기',
    desc: '실제 신용카드 28.4만 건 (사기 0.1727%, 시간순 분할)',
  },
  paysim_strict_pre_tx: {
    title: 'PaySim 사전 잔액 포함',
    desc: 'TRANSFER+CASH_OUT 277만 건 (사후 누수 제외, 사전 잔액 포함)',
  },
  paysim_behavior_only: {
    title: 'PaySim 행동 피처만',
    desc: '전액 인출·day_of_month를 뺀 12개 행동 피처 Ablation',
  },
}

const TRACK_ORDER = ['ulb_real_world', 'paysim_strict_pre_tx', 'paysim_behavior_only']

function psiBadgeClass(status: string): string {
  if (status === '안정') return 'badge badge-ok'
  if (status === '주의') return 'badge badge-hold'
  return 'badge badge-block'
}

export function BenchmarksView({ data, loading }: BenchmarksViewProps) {
  const [selectedTrack, setSelectedTrack] = useState<string>('ulb_real_world')
  const [ieeeSamples, setIeeeSamples] = useState<IeeeSampleItem[]>([])
  const [selectedIeeeId, setSelectedIeeeId] = useState<string>('')
  const [ieeeResult, setIeeeResult] = useState<IeeeScoreResult | null>(null)
  const [ieeeBusy, setIeeeBusy] = useState<boolean>(false)
  const [ieeeErr, setIeeeErr] = useState<string | null>(null)

  useEffect(() => {
    let alive = true
    api
      .getIeeeSamples()
      .then((rows) => {
        if (!alive) return
        setIeeeSamples(rows)
        if (rows.length > 0) setSelectedIeeeId(rows[0].sample_id)
      })
      .catch(() => {
        if (alive) setIeeeSamples([])
      })
    return () => {
      alive = false
    }
  }, [])

  const handleScoreIeee = async () => {
    if (!selectedIeeeId) return
    setIeeeBusy(true)
    setIeeeErr(null)
    try {
      const res = await api.scoreIeeeSample(selectedIeeeId)
      setIeeeResult(res)
    } catch (e) {
      setIeeeErr(e instanceof Error ? e.message : 'IEEE-CIS 추론 실패')
    } finally {
      setIeeeBusy(false)
    }
  }

  if (loading && !data) {
    return (
      <div className="panel">
        <div className="panel-body">벤치마크 데이터를 불러오는 중입니다...</div>
      </div>
    )
  }

  if (!data) {
    return (
      <div className="panel">
        <div className="panel-body">저장된 벤치마크 결과를 찾지 못했습니다.</div>
      </div>
    )
  }

  const runtime = data.runtime_infra
  const trackMap = data.phase2_models?.tracks ?? {}
  const activeTrackKey = trackMap[selectedTrack] ? selectedTrack : TRACK_ORDER.find((k) => trackMap[k]) ?? ''
  const activeTrack = activeTrackKey ? trackMap[activeTrackKey] : null
  const sortedModels = activeTrack
    ? [...activeTrack.models].sort((a, b) => b.pr_auc - a.pr_auc)
    : []
  const maxPrAuc = sortedModels.length ? Math.max(...sortedModels.map((m) => m.pr_auc), 0.01) : 1

  const explainTrack = activeTrackKey ? data.phase2_explain_drift?.[activeTrackKey] ?? null : null
  const topShap = explainTrack?.global_top_10_shap.slice(0, 8) ?? []
  const maxShap = topShap.length ? Math.max(...topShap.map((s) => s.mean_abs_shap), 0.001) : 1

  const servingRows = data.phase2_serving ? Object.values(data.phase2_serving) : []
  const infra = data.phase3_infra

  return (
    <div className="bench-stack">
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              <Layers size={15} />
              현재 실행 중인 런타임 인프라
            </h2>
            <p className="panel-sub">환경변수가 비어 있으면 로컬 SQLite 모드로 동작합니다.</p>
          </div>
        </div>
        <div className="panel-body">
          <div className="infra-strip">
            <div className="infra-pill">
              <Database size={14} />
              <span>원장 DB</span>
              <span className="badge badge-info mono">{runtime.db_dialect.toUpperCase()}</span>
            </div>
            <div className="infra-pill">
              <Gauge size={14} />
              <span>Redis 피처 스토어</span>
              <span className={`badge ${runtime.redis_enabled ? 'badge-ok' : 'badge-neutral'}`}>
                {runtime.redis_enabled ? '연결됨' : 'SQL 폴백'}
              </span>
            </div>
            <div className="infra-pill">
              <Radio size={14} />
              <span>Redpanda 이벤트</span>
              <span className={`badge ${runtime.kafka_enabled ? 'badge-ok' : 'badge-neutral'}`}>
                {runtime.kafka_enabled ? '연결됨' : 'SSE 전용'}
              </span>
            </div>
            <div className="infra-pill">
              <Cpu size={14} />
              <span>ONNX Runtime</span>
              <span className={`badge ${runtime.onnx_enabled ? 'badge-ok' : 'badge-neutral'}`}>
                {runtime.onnx_enabled ? '활성' : 'IsolationForest'}
              </span>
            </div>
            <div className="infra-pill">
              <ShieldCheck size={14} />
              <span>IEEE-CIS ONNX</span>
              <span className={`badge ${runtime.ieee_onnx_enabled ? 'badge-ok' : 'badge-neutral'}`}>
                {runtime.ieee_onnx_enabled ? '활성' : '캐시 폴백'}
              </span>
            </div>
          </div>
        </div>
      </section>

      {activeTrack && (
        <section className="panel">
          <div className="panel-header wrap-header">
            <div>
              <h2 className="panel-title">Phase 2: 트랙별 최대 8종 모델 정량 비교</h2>
              <p className="panel-sub">
                {TRACK_LABELS[activeTrackKey]?.desc ?? activeTrackKey} · 선정 기준: VAL PR-AUC (테스트 {activeTrack.test_rows.toLocaleString('ko-KR')}건, 사기 {activeTrack.test_fraud_count.toLocaleString('ko-KR')}건)
              </p>
            </div>
            <div className="seg-group" role="tablist" aria-label="벤치마크 데이터 트랙 선택">
              {TRACK_ORDER.filter((key) => trackMap[key]).map((key) => (
                <button
                  key={key}
                  id={`btn-track-${key}`}
                  type="button"
                  className={`seg-btn ${activeTrackKey === key ? 'active' : ''}`}
                  onClick={() => setSelectedTrack(key)}
                >
                  {TRACK_LABELS[key]?.title ?? key}
                </button>
              ))}
            </div>
          </div>

          <div className="table-wrap">
            <table className="data-table bench-model-table">
              <thead>
                <tr>
                  <th>모델</th>
                  <th>계열</th>
                  <th>VAL PR-AUC</th>
                  <th>TEST PR-AUC</th>
                  <th>ROC-AUC</th>
                  <th>Rec@1%FPR</th>
                  <th>F1</th>
                  <th>비용/1만건</th>
                  <th>p99(ms)</th>
                </tr>
              </thead>
              <tbody>
                {sortedModels.map((row) => {
                  const isWinner = row.model === activeTrack.best_model
                  const barPct = Math.max(2, (row.pr_auc / maxPrAuc) * 100)
                  return (
                    <tr key={row.model} className={isWinner ? 'row-winner' : ''}>
                      <td className="nowrap">
                        <span className="mono">{row.model}</span>
                        {isWinner && (
                          <span className="badge badge-ok" style={{ marginLeft: 6 }}>
                            선정
                          </span>
                        )}
                      </td>
                      <td className="nowrap">{row.family}</td>
                      <td className="mono tabular">{row.val_pr_auc.toFixed(5)}</td>
                      <td style={{ minWidth: 112 }}>
                        <div className="bar-cell">
                          <span className="mono tabular">{row.pr_auc.toFixed(5)}</span>
                          <div className="mini-bar-track">
                            <div
                              className={`mini-bar-fill ${isWinner ? 'ok' : ''}`}
                              style={{ width: `${barPct}%` }}
                            />
                          </div>
                        </div>
                      </td>
                      <td className="mono tabular">{row.roc_auc.toFixed(5)}</td>
                      <td className="mono tabular">{(row.recall_at_fpr_1pct * 100).toFixed(2)}%</td>
                      <td className="mono tabular">{row.f1_at_val_threshold.toFixed(4)}</td>
                      <td className="mono tabular">{row.expected_cost_per_10k_tx.toFixed(1)}</td>
                      <td className="mono tabular">{row.latency_ms.p99_ms.toFixed(3)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <div className="two-col-grid">
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">SHAP 전역 피처 기여도 (상위 8개)</h2>
              <p className="panel-sub">
                {explainTrack
                  ? `${explainTrack.model_name} · 샘플 ${explainTrack.shap_sample_rows.toLocaleString('ko-KR')}건 평균 |SHAP|`
                  : '선택 트랙 SHAP 결과 없음'}
              </p>
            </div>
          </div>
          <div className="panel-body">
            {topShap.length === 0 ? (
              <p className="muted-text">표시할 SHAP 항목이 없습니다.</p>
            ) : (
              <div className="hbar-list">
                {topShap.map((item) => (
                  <div key={item.feature} className="hbar-row">
                    <span className="hbar-label mono">{item.feature}</span>
                    <div className="hbar-track">
                      <div
                        className="hbar-fill"
                        style={{ width: `${Math.max(2, (item.mean_abs_shap / maxShap) * 100)}%` }}
                      />
                    </div>
                    <span className="hbar-value mono">{item.mean_abs_shap.toFixed(4)}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Train vs Test PSI 드리프트 점검</h2>
              <p className="panel-sub">
                {explainTrack
                  ? `전체 ${explainTrack.drift_audit.feature_count}개 피처 · 경보 ${explainTrack.drift_audit.alert_feature_count}개 / 주의 ${explainTrack.drift_audit.warning_feature_count}개`
                  : '드리프트 데이터 없음'}
              </p>
            </div>
            {explainTrack && (
              <span className={psiBadgeClass(explainTrack.drift_audit.prediction_score_psi.status)}>
                점수 PSI {explainTrack.drift_audit.prediction_score_psi.psi.toFixed(4)} ({explainTrack.drift_audit.prediction_score_psi.status})
              </span>
            )}
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>피처</th>
                  <th>PSI</th>
                  <th>상태</th>
                </tr>
              </thead>
              <tbody>
                {(explainTrack?.drift_audit.top_drifted_features ?? []).slice(0, 6).map((f) => (
                  <tr key={f.feature}>
                    <td className="mono">{f.feature}</td>
                    <td className="mono tabular">{f.psi.toFixed(5)}</td>
                    <td>
                      <span className={psiBadgeClass(f.status)}>{f.status}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {data.phase5_calibration?.tracks?.[activeTrackKey] && (() => {
        const calTrack = data.phase5_calibration!.tracks[activeTrackKey]
        const blend = calTrack.calibrated_gbdt_blend
        const blendAll = calTrack.calibrated_gbdt_pt_blend
        return (
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Phase 5: 확률 캘리브레이션 및 보정 앙상블 (Raw vs Platt vs Beta vs Isotonic)</h2>
                <p className="panel-sub">
                  VAL 내부 5-fold OOF에서 순위(PR-AUC)·비용 보존 조건을 통과한 후보 중 Brier 최소 보정기 선정 · 연속형(Platt/Beta) 보정 블렌드
                </p>
              </div>
              <span className="badge badge-ok mono">단일 보정 선정: {calTrack.best_calibrated_gbdt}</span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>모델 / 조합</th>
                    <th>선정 보정</th>
                    <th>TEST PR-AUC</th>
                    <th>Brier (원본 → 보정)</th>
                    <th>ECE (원본 → 보정)</th>
                    <th>F1 (원본 → 보정)</th>
                    <th>비용/1만건 (원본 → 보정)</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(calTrack.models).map(([mname, info]) => {
                    const raw = info.methods.raw
                    const sel = info.methods[info.selected_method]
                    return (
                      <tr key={mname}>
                        <td className="mono nowrap">{mname}</td>
                        <td><span className="badge badge-info mono">{info.selected_method}</span></td>
                        <td className="mono tabular">{sel.test_pr_auc.toFixed(5)}</td>
                        <td className="mono tabular">{raw.test_brier_score.toFixed(5)} → {sel.test_brier_score.toFixed(5)}</td>
                        <td className="mono tabular">{raw.test_ece.toFixed(5)} → {sel.test_ece.toFixed(5)}</td>
                        <td className="mono tabular">{raw.test_f1.toFixed(4)} → {sel.test_f1.toFixed(4)}</td>
                        <td className="mono tabular">{raw.test_cost_per_10k.toFixed(1)} → {sel.test_cost_per_10k.toFixed(1)}</td>
                      </tr>
                    )
                  })}
                  <tr className="row-winner">
                    <td className="mono nowrap">
                      calibrated_gbdt_blend
                      <span className="badge badge-ok" style={{ marginLeft: 6 }}>앙상블</span>
                    </td>
                    <td className="mono" style={{ fontSize: 11 }}>
                      {Object.entries(blend.weights).filter(([, w]) => w > 0).map(([k, w]) => `${k}:${w}`).join(' ')}
                    </td>
                    <td className="mono tabular">{blend.test_pr_auc.toFixed(5)}</td>
                    <td className="mono tabular">{blend.test_brier_score.toFixed(5)}</td>
                    <td className="mono tabular">{blend.test_ece.toFixed(5)}</td>
                    <td className="mono tabular">{blend.test_f1.toFixed(4)}</td>
                    <td className="mono tabular">{blend.test_cost_per_10k.toFixed(1)}</td>
                  </tr>
                  {blendAll && (
                    <tr>
                      <td className="mono nowrap">calibrated_gbdt_pt_blend</td>
                      <td className="mono" style={{ fontSize: 11 }}>
                        {Object.entries(blendAll.weights).filter(([, w]) => w > 0).map(([k, w]) => `${k}:${w}`).join(' ')}
                      </td>
                      <td className="mono tabular">{blendAll.test_pr_auc.toFixed(5)}</td>
                      <td className="mono tabular">{blendAll.test_brier_score.toFixed(5)}</td>
                      <td className="mono tabular">{blendAll.test_ece.toFixed(5)}</td>
                      <td className="mono tabular">{blendAll.test_f1.toFixed(4)}</td>
                      <td className="mono tabular">{blendAll.test_cost_per_10k.toFixed(1)}</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>
        )
      })()}

      {servingRows.length > 0 && (
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">ONNX Runtime 서빙 지연시간 비교 (batch=1)</h2>
              <p className="panel-sub">단일 스레드 CPU 기준 Python Native 대비 p99 지연시간과 수치 오차입니다.</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>트랙</th>
                  <th>모델</th>
                  <th>크기(KB)</th>
                  <th>Native p99(ms)</th>
                  <th>ONNX p99(ms)</th>
                  <th>가속 배수</th>
                  <th>최대 오차</th>
                </tr>
              </thead>
              <tbody>
                {servingRows.map((row) => (
                  <tr key={`${row.track}-${row.model_name}`}>
                    <td className="mono nowrap">{row.track}</td>
                    <td className="mono nowrap">{row.model_name}</td>
                    <td className="mono tabular">{row.onnx_size_kb.toFixed(2)}</td>
                    <td className="mono tabular">{row.single_row_native.p99_ms.toFixed(4)}</td>
                    <td className="mono tabular">{row.single_row_onnx.p99_ms.toFixed(4)}</td>
                    <td>
                      <span className="badge badge-ok mono">{row.single_p99_speedup.toFixed(2)}x</span>
                    </td>
                    <td className="mono tabular">{row.max_abs_diff_vs_native.toExponential(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {infra && (
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Phase 3: 분산 인프라 비교 벤치마크</h2>
              <p className="panel-sub">
                Docker Compose 실측 (총 {infra.total_benchmark_sec}초) · {infra.db_concurrency.notes ?? ''}
              </p>
            </div>
          </div>
          <div className="panel-body">
            <div className="infra-bench-grid">
              <div className="subcard">
                <div className="subcard-title">1. 원장 DB 동시성 (계좌 20개, 160건/수준)</div>
                <table className="data-table compact-table">
                  <thead>
                    <tr>
                      <th>동시성</th>
                      <th>SQLite TPS</th>
                      <th>PG16 TPS</th>
                      <th>PG16 p99(ms)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {infra.db_concurrency.sqlite_wal_process_lock.map((sq, idx) => {
                      const pg = infra.db_concurrency.postgres16_row_lock[idx]
                      return (
                        <tr key={sq.concurrency}>
                          <td className="mono">c={sq.concurrency}</td>
                          <td className="mono tabular">{sq.tps.toFixed(2)}</td>
                          <td className="mono tabular">{pg?.tps.toFixed(2) ?? '-'}</td>
                          <td className="mono tabular">{pg?.latency_ms.p99.toFixed(2) ?? '-'}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
                <div className="subcard-foot">
                  4프로세스 이중 출금(12건): PG16 성공 {infra.db_concurrency.multiprocess_double_spend.postgres16_select_for_update.outcomes.SUCCEEDED ?? 0}건 / 음수 잔액 {infra.db_concurrency.multiprocess_double_spend.postgres16_select_for_update.negative_balance_occurred ? '발생' : '0건'} / {infra.db_concurrency.multiprocess_double_spend.postgres16_select_for_update.elapsed_sec}초
                </div>
              </div>

              <div className="subcard">
                <div className="subcard-title">2. 피처 조회 (15,000건, 1,000회 조회)</div>
                <div className="kv-grid two-col-kv">
                  <div className="kv-box">
                    <div className="kv-label">SQL 집계 p50 / p99</div>
                    <div className="kv-value mono">
                      {infra.feature_lookup.postgres_sql_window.latency_ms.p50.toFixed(3)} / {infra.feature_lookup.postgres_sql_window.latency_ms.p99.toFixed(3)}ms
                    </div>
                  </div>
                  <div className="kv-box">
                    <div className="kv-label">Redis 7 파이프라인 p50 / p99</div>
                    <div className="kv-value mono">
                      {infra.feature_lookup.redis7_pipeline.latency_ms.p50.toFixed(3)} / {infra.feature_lookup.redis7_pipeline.latency_ms.p99.toFixed(3)}ms
                    </div>
                  </div>
                  <div className="kv-box">
                    <div className="kv-label">p50 / p99 가속 배수</div>
                    <div className="kv-value mono">
                      {infra.feature_lookup.speedup_p50}x / {infra.feature_lookup.speedup_p99}x
                    </div>
                  </div>
                  <div className="kv-box">
                    <div className="kv-label">SQL vs Redis 정합성</div>
                    <div className="kv-value mono">
                      {infra.feature_lookup.parity_exact_matches} / {infra.feature_lookup.workload.lookups}
                    </div>
                  </div>
                </div>
              </div>

              <div className="subcard">
                <div className="subcard-title">3. 이벤트 처리 (300건, 후속 12ms 가정)</div>
                <div className="kv-grid two-col-kv">
                  <div className="kv-box">
                    <div className="kv-label">동기 인라인 호출자 p50 / p99</div>
                    <div className="kv-value mono">
                      {infra.event_processing.sync_inline.caller_latency_ms.p50.toFixed(3)} / {infra.event_processing.sync_inline.caller_latency_ms.p99.toFixed(3)}ms
                    </div>
                  </div>
                  <div className="kv-box">
                    <div className="kv-label">Redpanda 발행 p50 / p99</div>
                    <div className="kv-value mono">
                      {infra.event_processing.redpanda_async.caller_latency_ms.p50.toFixed(3)} / {infra.event_processing.redpanda_async.caller_latency_ms.p99.toFixed(3)}ms
                    </div>
                  </div>
                  <div className="kv-box">
                    <div className="kv-label">발행 / 소비 건수</div>
                    <div className="kv-value mono">
                      {infra.event_processing.redpanda_async.produced} / {infra.event_processing.redpanda_async.consumed}
                    </div>
                  </div>
                  <div className="kv-box">
                    <div className="kv-label">단일 워커 lag p50 / p99</div>
                    <div className="kv-value mono">
                      {infra.event_processing.redpanda_async.consumer_lag_ms.p50.toFixed(0)} / {infra.event_processing.redpanda_async.consumer_lag_ms.p99.toFixed(0)}ms
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>
      )}

      {data.phase6_ieee_cis && (() => {
        const ic = data.phase6_ieee_cis!
        const maxShapIeee = ic.global_top_10_shap[0]?.mean_abs_shap ?? 1
        return (
          <section className="panel">
            <div className="panel-header wrap-header">
              <div>
                <h2 className="panel-title">
                  <ShieldCheck size={15} />
                  Phase 7: IEEE-CIS 실제 전자상거래 결제 사기 (59만 건, 시간순 분할)
                </h2>
                <p className="panel-sub">
                  Vesta Corp 실거래 {ic.dataset.total_rows.toLocaleString('ko-KR')}건 (사기 {ic.dataset.total_fraud.toLocaleString('ko-KR')}건) · Identity 조인 {ic.dataset.identity_join_pct}% · 피처 {ic.dataset.feature_count}개 · ONNX p99 {ic.onnx_serving.single_p99_ms.toFixed(3)}ms
                </p>
              </div>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                <span className={psiBadgeClass(ic.drift_audit.status)}>
                  점수 PSI {ic.drift_audit.prediction_score_psi_val_to_test.toFixed(4)} ({ic.drift_audit.status})
                </span>
                <span className="badge badge-ok mono">선정: {ic.best_overall_model}</span>
              </div>
            </div>

            <div className="table-wrap">
              <table className="data-table bench-model-table">
                <thead>
                  <tr>
                    <th>모델</th>
                    <th>보정</th>
                    <th>VAL PR-AUC</th>
                    <th>TEST PR-AUC</th>
                    <th>ROC-AUC</th>
                    <th>Rec@1%FPR</th>
                    <th>F1</th>
                    <th>Brier (원본→보정)</th>
                    <th>비용/1만건 (원본→보정)</th>
                  </tr>
                </thead>
                <tbody>
                  {ic.models.map((row) => {
                    const isWin = row.model === ic.best_overall_model
                    return (
                      <tr key={row.model} className={isWin ? 'row-winner' : ''}>
                        <td className="mono nowrap">
                          {row.model}
                          {isWin && <span className="badge badge-ok" style={{ marginLeft: 6 }}>선정</span>}
                        </td>
                        <td><span className="badge badge-info mono">{row.calibrator_method}</span></td>
                        <td className="mono tabular">{row.val_pr_auc.toFixed(5)}</td>
                        <td className="mono tabular">{row.test_pr_auc.toFixed(5)}</td>
                        <td className="mono tabular">{row.test_roc_auc.toFixed(5)}</td>
                        <td className="mono tabular">{(row.test_recall_at_fpr_1pct * 100).toFixed(2)}%</td>
                        <td className="mono tabular">{row.test_f1.toFixed(4)}</td>
                        <td className="mono tabular">{row.raw_brier.toFixed(5)} → {row.cal_brier.toFixed(5)}</td>
                        <td className="mono tabular">{row.raw_cost_per_10k.toFixed(1)} → {row.cal_cost_per_10k.toFixed(1)}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>

            <div className="two-col-grid" style={{ padding: 14, borderTop: '1px solid var(--border-hairline)' }}>
              <div>
                <div className="kv-label" style={{ marginBottom: 8 }}>
                  IEEE-CIS 전역 TreeSHAP 상위 8개 피처 ({ic.best_gbdt_model})
                </div>
                <div className="hbar-list">
                  {ic.global_top_10_shap.slice(0, 8).map((item) => (
                    <div key={item.feature} className="hbar-row">
                      <span className="hbar-label mono">{item.feature}</span>
                      <div className="hbar-track">
                        <div
                          className="hbar-fill"
                          style={{ width: `${Math.max(2, (item.mean_abs_shap / maxShapIeee) * 100)}%` }}
                        />
                      </div>
                      <span className="hbar-value mono">{item.mean_abs_shap.toFixed(4)}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="subcard">
                <div className="subcard-title">실거래 테스트 샘플 ONNX 추론 (12건)</div>
                {ieeeErr && <div className="inline-feedback">{ieeeErr}</div>}
                {ieeeSamples.length === 0 ? (
                  <p className="muted-text">샘플 데이터가 로드되지 않았습니다.</p>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                    <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                      <select
                        id="select-ieee-sample"
                        aria-label="IEEE-CIS 테스트 거래 선택"
                        value={selectedIeeeId}
                        onChange={(e) => setSelectedIeeeId(e.target.value)}
                        style={{ flex: 1, minWidth: 200 }}
                      >
                        {ieeeSamples.map((s) => (
                          <option key={s.sample_id} value={s.sample_id}>
                            [{s.group_tag}] {s.sample_id} · ${s.amount_usd.toFixed(2)} · {s.card_network}/{s.product_cd} (실제 {s.true_fraud === 1 ? '사기' : '정상'})
                          </option>
                        ))}
                      </select>
                      <button
                        id="btn-score-ieee"
                        type="button"
                        className="btn btn-primary"
                        disabled={ieeeBusy}
                        onClick={handleScoreIeee}
                      >
                        {ieeeBusy ? '추론 중...' : 'ONNX 추론'}
                      </button>
                    </div>

                    {ieeeResult && (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                        <div className="kv-grid two-col-kv">
                          <div className="kv-box">
                            <div className="kv-label">판정 / 실제 라벨</div>
                            <div className="kv-value" style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                              <span className={decisionBadgeClass(ieeeResult.decision)}>
                                {decisionLabel(ieeeResult.decision)}
                              </span>
                              <span className="mono">{ieeeResult.true_fraud === 1 ? '사기' : '정상'}</span>
                            </div>
                          </div>
                          <div className="kv-box">
                            <div className="kv-label">보정 확률 / 지연시간</div>
                            <div className="kv-value mono">
                              {(ieeeResult.calibrated_prob * 100).toFixed(2)}% / {ieeeResult.latency_ms.toFixed(3)}ms
                            </div>
                          </div>
                        </div>
                        <div className="hbar-list">
                          {ieeeResult.top_contributors.slice(0, 5).map((c) => {
                            const maxAbs = Math.max(...ieeeResult.top_contributors.map((x) => Math.abs(x.contribution)), 0.001)
                            return (
                              <div key={c.feature} className="hbar-row">
                                <span className="hbar-label mono">{c.feature}</span>
                                <div className="hbar-track">
                                  <div
                                    className={`hbar-fill ${c.contribution >= 0 ? 'danger' : 'ok'}`}
                                    style={{ width: `${Math.max(3, (Math.abs(c.contribution) / maxAbs) * 100)}%` }}
                                  />
                                </div>
                                <span className="hbar-value mono">
                                  {c.contribution >= 0 ? `+${c.contribution.toFixed(3)}` : c.contribution.toFixed(3)}
                                </span>
                              </div>
                            )
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          </section>
        )
      })()}
    </div>
  )
}
