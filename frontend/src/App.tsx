import { useCallback, useEffect, useState } from 'react'
import { Activity, BarChart3, BookOpen, ShieldCheck, SlidersHorizontal, Shield } from 'lucide-react'
import { api } from './api'
import { BenchmarksView } from './components/BenchmarksView'
import { CaseWorkbench } from './components/CaseWorkbench'
import { LedgerReconciliation } from './components/LedgerReconciliation'
import { LiveMonitor } from './components/LiveMonitor'
import { RulesAndAudit } from './components/RulesAndAudit'
import type {
  AccountItem,
  AuditLogItem,
  BenchmarkBundle,
  FdsConfigData,
  FraudCaseItem,
  JournalEntryItem,
  OverviewData,
  ReconciliationReport,
  TransferItem,
  ViewTab,
} from './types'

const VIEW_META: Record<ViewTab, { title: string; desc: string }> = {
  monitor: {
    title: '실시간 관제 & 시뮬레이션',
    desc: '송금 요청을 멱등성·계좌 잠금·하이브리드 FDS로 평가하고 원장에 즉시 기표합니다.',
  },
  cases: {
    title: 'FDS 심사 콘솔',
    desc: '보류 에스크로(SYS-SUSPENSE-HOLD)에 격리된 거래를 검토해 승인 정산 또는 역분개합니다.',
  },
  ledger: {
    title: '복식부기 원장 & 정산 대사',
    desc: '차변/대변 일치, Zero-Sum 불변성, 음수 잔액 0건 등 5대 회계 원칙을 실시간 검증합니다.',
  },
  rules: {
    title: 'FDS 룰 & ML 모델 설정',
    desc: '동적 룰 임계치 조정, IsolationForest 재학습, 불변 감사 로그(Audit Trail)를 관리합니다.',
  },
  benchmarks: {
    title: '모델 · 인프라 벤치마크',
    desc: 'Phase 2(ULB·PaySim), Phase 3(인프라), Phase 5(확률 보정), Phase 7(IEEE-CIS 59만 건 실거래) 실측 지표를 조회합니다.',
  },
}

export function App() {
  const [tab, setTab] = useState<ViewTab>('monitor')
  const [overview, setOverview] = useState<OverviewData | null>(null)
  const [accounts, setAccounts] = useState<AccountItem[]>([])
  const [transfers, setTransfers] = useState<TransferItem[]>([])
  const [cases, setCases] = useState<FraudCaseItem[]>([])
  const [entries, setEntries] = useState<JournalEntryItem[]>([])
  const [reconciliation, setReconciliation] = useState<ReconciliationReport | null>(null)
  const [fdsConfig, setFdsConfig] = useState<FdsConfigData | null>(null)
  const [auditLogs, setAuditLogs] = useState<AuditLogItem[]>([])
  const [benchmarks, setBenchmarks] = useState<BenchmarkBundle | null>(null)
  const [benchmarksLoading, setBenchmarksLoading] = useState(true)
  const [sseConnected, setSseConnected] = useState(false)
  const [errorBanner, setErrorBanner] = useState<string | null>(null)

  const refreshCore = useCallback(async () => {
    try {
      const [ov, accs, txs, cs, ent, cfg, logs] = await Promise.all([
        api.getOverview(),
        api.getAccounts(),
        api.getTransfers(60),
        api.getCases(),
        api.getJournalEntries(60),
        api.getFdsConfig(),
        api.getAuditLogs(80),
      ])
      setOverview(ov)
      setAccounts(accs)
      setTransfers(txs)
      setCases(cs)
      setEntries(ent)
      setFdsConfig(cfg)
      setAuditLogs(logs)
      setErrorBanner(null)
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : '데이터를 불러오는 중 오류가 발생했습니다.')
    }
  }, [])

  const runReconcile = useCallback(async () => {
    try {
      const report = await api.reconcileLedger()
      setReconciliation(report)
      await refreshCore()
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : '원장 정산 대사 실행 오류')
    }
  }, [refreshCore])

  useEffect(() => {
    let cancelled = false
    void Promise.all([
      api.getOverview(),
      api.getAccounts(),
      api.getTransfers(60),
      api.getCases(),
      api.getJournalEntries(60),
      api.getFdsConfig(),
      api.getAuditLogs(80),
    ])
      .then(([ov, accs, txs, cs, ent, cfg, logs]) => {
        if (cancelled) return
        setOverview(ov)
        setAccounts(accs)
        setTransfers(txs)
        setCases(cs)
        setEntries(ent)
        setFdsConfig(cfg)
        setAuditLogs(logs)
        setErrorBanner(null)
      })
      .catch((err: unknown) => {
        if (cancelled) return
        setErrorBanner(err instanceof Error ? err.message : '데이터를 불러오는 중 오류가 발생했습니다.')
      })
    void api
      .reconcileLedger()
      .then((report) => {
        if (!cancelled) setReconciliation(report)
      })
      .catch(() => {})
    void api
      .getBenchmarks()
      .then((bundle) => {
        if (!cancelled) setBenchmarks(bundle)
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) setBenchmarksLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [])

  // Real-time Server-Sent Events subscription
  useEffect(() => {
    const source = new EventSource('/api/stream')

    const handleRefreshEvent = () => {
      void refreshCore()
    }

    source.addEventListener('connected', () => setSseConnected(true))
    source.addEventListener('transfer', handleRefreshEvent)
    source.addEventListener('case_resolved', handleRefreshEvent)
    source.addEventListener('account_updated', handleRefreshEvent)
    source.addEventListener('simulator_status', handleRefreshEvent)
    source.addEventListener('reconciled', handleRefreshEvent)
    source.onerror = () => {
      setSseConnected(false)
    }

    return () => {
      source.close()
    }
  }, [refreshCore])

  const openCaseCount = cases.filter((c) => c.status === 'OPEN').length

  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="주 탐색 메뉴">
        <div className="brand">
          <div className="brand-mark">
            <span className="brand-icon" aria-hidden="true">
              <Shield size={16} />
            </span>
            FinGuard Ledger
          </div>
          <p className="brand-sub">복식부기 원장 · 실시간 FDS</p>
        </div>

        <nav className="nav-list">
          <button
            id="nav-monitor"
            type="button"
            className={`nav-btn ${tab === 'monitor' ? 'active' : ''}`}
            onClick={() => setTab('monitor')}
          >
            <span className="nav-btn-left">
              <Activity size={16} />
              실시간 관제
            </span>
          </button>

          <button
            id="nav-cases"
            type="button"
            className={`nav-btn ${tab === 'cases' ? 'active' : ''}`}
            onClick={() => setTab('cases')}
          >
            <span className="nav-btn-left">
              <ShieldCheck size={16} />
              FDS 심사 콘솔
            </span>
            {openCaseCount > 0 && <span className="nav-badge">{openCaseCount}</span>}
          </button>

          <button
            id="nav-ledger"
            type="button"
            className={`nav-btn ${tab === 'ledger' ? 'active' : ''}`}
            onClick={() => setTab('ledger')}
          >
            <span className="nav-btn-left">
              <BookOpen size={16} />
              복식부기 원장 & 대사
            </span>
          </button>

          <button
            id="nav-rules"
            type="button"
            className={`nav-btn ${tab === 'rules' ? 'active' : ''}`}
            onClick={() => setTab('rules')}
          >
            <span className="nav-btn-left">
              <SlidersHorizontal size={16} />
              FDS 룰 & ML 설정
            </span>
          </button>

          <button
            id="nav-benchmarks"
            type="button"
            className={`nav-btn ${tab === 'benchmarks' ? 'active' : ''}`}
            onClick={() => setTab('benchmarks')}
          >
            <span className="nav-btn-left">
              <BarChart3 size={16} />
              모델 · 인프라 벤치마크
            </span>
          </button>
        </nav>

        <div className="sidebar-footer">
          <div className="conn-row">
            <span>
              <span className={`status-dot ${sseConnected ? 'online' : 'offline'}`} />
              실시간 스트림
            </span>
            <span className="mono">{sseConnected ? '연결됨' : '재연결 중'}</span>
          </div>
          <div className="conn-row">
            <span>원장 DB</span>
            <span className="mono">{(overview?.infra?.db_dialect ?? 'sqlite').toUpperCase()}</span>
          </div>
          <div className="conn-row">
            <span>원장 대차 대사</span>
            <span
              className={`badge ${overview?.is_balanced ? 'badge-ok' : 'badge-block'}`}
              style={{ padding: '1px 6px' }}
            >
              {overview?.is_balanced ? '100% 일치' : '점검 필요'}
            </span>
          </div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div>
            <h1 className="page-title">{VIEW_META[tab].title}</h1>
            <p className="page-desc">{VIEW_META[tab].desc}</p>
          </div>
          <div className="topbar-actions">
            <span className={`badge ${overview?.simulator_running ? 'badge-info' : 'badge-neutral'}`}>
              {overview?.simulator_running ? '자동 트래픽 실행 중' : '자동 트래픽 대기'}
            </span>
            <button id="btn-header-reconcile" type="button" className="btn btn-sm" onClick={runReconcile}>
              즉시 정산 대사
            </button>
          </div>
        </header>

        <main className="content">
          {errorBanner && (
            <div className="inline-feedback error" role="alert">
              {errorBanner}
            </div>
          )}

          {tab === 'monitor' && (
            <LiveMonitor
              overview={overview}
              accounts={accounts}
              transfers={transfers}
              onRefresh={refreshCore}
            />
          )}
          {tab === 'cases' && <CaseWorkbench cases={cases} onRefresh={refreshCore} />}
          {tab === 'ledger' && (
            <LedgerReconciliation
              accounts={accounts}
              entries={entries}
              reconciliation={reconciliation}
              onReconcile={runReconcile}
              onRefresh={refreshCore}
            />
          )}
          {tab === 'rules' && (
            <RulesAndAudit config={fdsConfig} auditLogs={auditLogs} onRefresh={refreshCore} />
          )}
          {tab === 'benchmarks' && (
            <BenchmarksView data={benchmarks} loading={benchmarksLoading} />
          )}
        </main>
      </div>
    </div>
  )
}

export default App
