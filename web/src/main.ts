import { exportGroomAlembic, exportScalpObj, triggerDownload } from './alembicExport';
import { initRuntimeDiagnostics, recordLog } from './diagnostics';
import { exportXGenBundleZip } from './xgenExport';
import { initFeedbackModal, type FeedbackCategory } from './feedbackModal';
import { applyDomTranslations, formatAppError, formatTriCount, getLang, onLangChange, setLang, t, type AppErrorKind, type AppErrorOptions, type I18nKey, type Lang } from './i18n';
import { LiquidLandingStage, type SampleItem } from './landingStage';
import { loadMeshFromArrayBuffer, loadMeshFromUrl, prefetchMeshUrl, prepareColliders, prepareHeadMeshForSolver, prepareMeshForSolver, rotateMeshUpAxis, selectMeshPart } from './meshLoader';
import { initReleaseModal } from './releaseNotes';
import type { FinishParams, GroomBuffers, GroomWithPreview, HeadHairStyle, HeadHairStyleId, LoadedMesh, MeshWarningKind, ShaderParams, SolveParams, ThreadMode, XpbdParams } from './types';
import { WebGPUGroomRenderer } from './webgpuRenderer';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

function hexToLinearRgb(hex: string): [number, number, number] {
  const n = parseInt(hex.replace('#', ''), 16);
  const toLin = (c: number) => {
    const s = c / 255;
    return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  };
  return [toLin((n >> 16) & 255), toLin((n >> 8) & 255), toLin(n & 255)];
}

const FRONT_LABELS: Record<number, string> = { 1: '+X', 2: '-X', 3: '+Y', 4: '-Y', 5: '+Z', 6: '-Z' };

const HEAD_STYLES: Record<HeadHairStyleId, HeadHairStyle> = {
  default: {
    rootRadiusMm: 0.108, tipRadiusMm: 0.028, gnChildren: 2, gnClump: 0.35, gnFlyaways: 0.25,
    roughness: 0.28, radialRoughness: 0.32, coat: 0,
    hairTipTaper: 0.50, hairFrizzWave: 0, hairRootShadow: 0.50,
    hairColorContrast: 0.50, hairSaturation: 1, hairLockVariation: 0.25,
  },
  'realistic-fine': {
    rootRadiusMm: 0.055, tipRadiusMm: 0.012, gnChildren: 3, gnClump: 0.28, gnFlyaways: 0.36,
    roughness: 0.26, radialRoughness: 0.28, coat: 0.14,
    hairTipTaper: 0.60, hairFrizzWave: 0.12, hairRootShadow: 0.58,
    hairColorContrast: 0.56, hairSaturation: 1.06, hairLockVariation: 0.35,
  },
  tousled: {
    rootRadiusMm: 0.060, tipRadiusMm: 0.013, gnChildren: 3, gnClump: 0.24, gnFlyaways: 0.48,
    roughness: 0.26, radialRoughness: 0.30, coat: 0.12,
    hairTipTaper: 0.68, hairFrizzWave: 0.38, hairRootShadow: 0.68,
    hairColorContrast: 0.68, hairSaturation: 1.12, hairLockVariation: 0.55,
  },
};

const HEAD_LOOK_KEYS = [
  'hairTipTaper', 'hairFrizzWave', 'hairRootShadow', 'hairColorContrast', 'hairSaturation', 'hairLockVariation',
] as const;

async function bootstrap() {
  initRuntimeDiagnostics();
  applyDomTranslations();
  document.querySelectorAll<HTMLButtonElement>('[data-lang-btn]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const next = btn.dataset.langBtn as Lang | undefined;
      if (next === 'zh' || next === 'en') setLang(next);
    });
  });
  initReleaseModal();

  const app = $('app');
  const canvas = $<HTMLCanvasElement>('gpu-canvas');
  const viewportHit = $('viewport-hit');
  const statsBar = $('stats-bar');
  const statusPill = $('status-pill');
  const statusText = $('status-text');
  const statusPct = $('status-pct');
  const statusTime = $('status-time');
  const statusProgressWrap = $('status-progress-wrap');
  const statusProgressBar = $('status-progress-bar');
  const meshMeta = $('mesh-meta');
  const btnRotateUp = document.getElementById('btn-rotate-up') as HTMLButtonElement | null;
  const btnSolve = $<HTMLButtonElement>('btn-solve');
  const btnDockSolve = document.getElementById('btn-dock-solve') as HTMLButtonElement | null;
  const groomMode = $<HTMLSelectElement>('sel-groom-mode');
  const isFacial = () => groomMode.value === 'facial';
  const bottomSolverModule = document.getElementById('bottom-solver-module');
  const solverBottomLabel = document.getElementById('solver-bottom-label');
  const btnExportAbc = $<HTMLButtonElement>('btn-export-abc');
  const btnExportGuides = $<HTMLButtonElement>('btn-export-guides');
  const btnExportScalp = $<HTMLButtonElement>('btn-export-scalp');
  const btnExportXgenGuides = $<HTMLButtonElement>('btn-export-xgen-guides');
  const btnExportXgenInteractive = $<HTMLButtonElement>('btn-export-xgen-interactive');
  const btnHeadShake = $<HTMLButtonElement>('btn-head-shake');
  const btnDockShake = document.getElementById('btn-dock-shake') as HTMLButtonElement | null;
  const btnXpbdReset = $<HTMLButtonElement>('btn-xpbd-reset');
  const btnModeRadial = document.getElementById('btn-mode-radial') as HTMLButtonElement | null;
  const btnModeDrawer = document.getElementById('btn-mode-drawer') as HTMLButtonElement | null;
  const btnDockCollapse = document.getElementById('btn-dock-collapse') as HTMLButtonElement | null;
  const btnDockResetCam = document.getElementById('btn-dock-reset-cam') as HTMLButtonElement | null;
  const btnDrawerToRadial = document.getElementById('btn-drawer-to-radial') as HTMLButtonElement | null;
  const btnDrawerClose = document.getElementById('btn-drawer-close') as HTMLButtonElement | null;

  const bentoModules = Array.from(document.querySelectorAll<HTMLElement>('.bento-module'));

  const setModuleExpanded = (mod: HTMLElement, expanded: boolean) => {
    mod.classList.toggle('expanded', expanded);
    mod.classList.toggle('collapsed', !expanded);
    const trigger = mod.querySelector<HTMLButtonElement>('.bento-trigger');
    if (trigger) trigger.setAttribute('aria-expanded', String(expanded));
  };

  const collapseAllModules = () => {
    bentoModules.forEach((m) => setModuleExpanded(m, false));
  };

  const setSpatialLayout = (layout: 'radial' | 'drawer', openDrawer = true) => {
    app.dataset.layout = layout;
    app.dataset.drawerOpen = String(openDrawer);
    btnModeRadial?.classList.toggle('active', layout === 'radial');
    btnModeDrawer?.classList.toggle('active', layout === 'drawer' && openDrawer);
  };

  bentoModules.forEach((mod) => {
    if (mod.classList.contains('bento-action-card')) return;
    const trigger = mod.querySelector<HTMLButtonElement>('.bento-trigger');
    if (!trigger) return;
    trigger.addEventListener('click', () => {
      if (mod.classList.contains('is-solving')) return;
      const willExpand = !mod.classList.contains('expanded');
      if (willExpand && app.dataset.layout === 'radial') {
        const side = mod.dataset.side;
        bentoModules.forEach((other) => {
          if (other !== mod && other.dataset.side === side) {
            setModuleExpanded(other, false);
          }
        });
      }
      setModuleExpanded(mod, willExpand);
    });
  });

  btnModeRadial?.addEventListener('click', () => setSpatialLayout('radial', true));
  btnModeDrawer?.addEventListener('click', () => {
    if (app.dataset.layout === 'drawer') {
      const nextOpen = app.dataset.drawerOpen !== 'true';
      setSpatialLayout('drawer', nextOpen);
    } else {
      setSpatialLayout('drawer', true);
    }
  });
  btnDrawerToRadial?.addEventListener('click', () => setSpatialLayout('radial', true));
  btnDrawerClose?.addEventListener('click', () => setSpatialLayout('drawer', false));
  btnDockCollapse?.addEventListener('click', collapseAllModules);
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') collapseAllModules();
  });

  let solveStartMs = 0;
  let solveProgressTimer: number | null = null;
  let solveDoneHideTimer: number | null = null;
  let solveEstSec = 9.0;
  let solveCurrentPct = 0;
  let solveStageIdx = 1;

  // Bottom Bento Box morphs directly into an elongated frosted progress bar while solving
  const bottomSolveFill = document.getElementById('bottom-solve-fill');
  const bottomStageBadge = document.getElementById('bottom-stage-badge');
  const bottomStageName = document.getElementById('bottom-stage-name');
  const bottomStagePct = document.getElementById('bottom-stage-pct');
  const bottomStageTime = document.getElementById('bottom-stage-time');

  const updateBottomProgress = (visible: boolean, stageIdx: number, stageLabel: string, pct: number, elapsedSec: number) => {
    if (!bottomSolverModule) return;
    if (!visible) {
      bottomSolverModule.classList.remove('is-solving');
      if (bottomSolveFill) bottomSolveFill.style.width = '0%';
      return;
    }
    setModuleExpanded(bottomSolverModule, false);
    bottomSolverModule.classList.add('is-solving');
    const clamped = Math.max(0, Math.min(100, Math.round(pct)));
    if (bottomSolveFill) bottomSolveFill.style.width = `${clamped}%`;
    if (bottomStageBadge) bottomStageBadge.textContent = clamped >= 100 ? t('solver.doneBadge') : `${stageIdx}/5`;
    if (bottomStageName) bottomStageName.textContent = stageLabel;
    if (bottomStagePct) bottomStagePct.textContent = `${clamped}%`;
    if (bottomStageTime) bottomStageTime.textContent = `${elapsedSec.toFixed(1)}s`;
  };

  const stopProgressTimers = () => {
    if (solveProgressTimer !== null) {
      window.clearInterval(solveProgressTimer);
      solveProgressTimer = null;
    }
    if (solveDoneHideTimer !== null) {
      window.clearTimeout(solveDoneHideTimer);
      solveDoneHideTimer = null;
    }
  };

  let solverSettingsPending = false;
  const setDockSolveLabel = (busyText: string | null) => {
    const isBusy = busyText !== null;
    const triggerText = t(isFacial() ? 'facial.trigger' : 'solver.trigger');
    const settings = bottomSolverModule?.querySelector<HTMLElement>('.bento-body');
    if (settings) settings.inert = isBusy;
    const stylePending = currentGroom && !currentGroom.facial && !isFacial() && committedStyle !== headStyle();
    const idleBtn = solverSettingsPending || stylePending ? t('solver.regen') : t('solver.confirm');
    if (btnDockSolve) {
      const span = btnDockSolve.querySelector('span');
      const dockText = isBusy ? busyText : triggerText;
      if (span) span.textContent = dockText;
      else btnDockSolve.textContent = dockText;
    }
    btnSolve.textContent = isBusy ? busyText : idleBtn;
    if (solverBottomLabel) {
      solverBottomLabel.textContent = isBusy ? busyText : triggerText;
    }
  };

  let activeWarnKind: MeshWarningKind = null;
  const meshWarnKey = (kind: MeshWarningKind): I18nKey | null => {
    switch (kind) {
      case 'hair_cards': return 'meshWarn.hairCards';
      case 'open_sheets': return 'meshWarn.openSheets';
      case 'low_poly': return 'meshWarn.lowPoly';
      case 'full_body': return 'meshWarn.fullBody';
      default: return null;
    }
  };

  const setStatus = (
    msg: string | null,
    isError: boolean | 'warn' | 'info' = false,
    progressPct: number | null = null,
    stageIdx?: number,
  ) => {
    const isWarn = isError === 'warn';
    const isInfo = isError === 'info';
    const isErr = isError === true;
    if (!isWarn) activeWarnKind = null;
    if (!msg) {
      statusPill.classList.add('hidden');
      statusPill.classList.remove('error', 'warn');
      statusPct.classList.add('hidden');
      statusTime.classList.add('hidden');
      statusProgressWrap.classList.add('hidden');
      statusProgressBar.style.width = '0%';
      updateBottomProgress(false, 1, '', 0, 0);
      renderer?.setSolveVisual(false);
      return;
    }

    if (progressPct !== null && !isErr && !isWarn && !isInfo) {
      const clamped = Math.max(0, Math.min(100, Math.round(progressPct)));
      solveCurrentPct = Math.max(solveCurrentPct, clamped);
      const displayPct = clamped === 100 ? 100 : solveCurrentPct;
      const elapsedSec = solveStartMs > 0 ? (performance.now() - solveStartMs) / 1000 : 0;
      const activeStage = stageIdx ?? solveStageIdx;
      solveStageIdx = activeStage;
      // Strip leading "N/5 " prefix for clean bottom progress bar badge + label display
      const cleanLabel = msg.replace(/^\d\/5\s*/, '');
      statusPill.classList.add('hidden');
      statusPill.classList.remove('error', 'warn');
      updateBottomProgress(true, activeStage, cleanLabel, displayPct, elapsedSec);
      if (solving && displayPct < 100) {
        renderer?.setSolveVisual(true, activeStage, displayPct / 100);
      } else if (displayPct >= 100) {
        renderer?.setSolveVisual(false);
      }
      return;
    }

    // Errors, advisories, or brief non-solve status messages use compact top pill
    updateBottomProgress(false, 1, '', 0, 0);
    if (isErr || isWarn || isInfo) renderer?.setSolveVisual(false);
    statusText.textContent = msg;
    statusPill.classList.remove('hidden');
    statusPill.classList.toggle('error', isErr);
    statusPill.classList.toggle('warn', isWarn);
    const spinner = statusPill.querySelector('.spinner') as HTMLElement | null;
    if (spinner) spinner.style.display = (isErr || isWarn || isInfo) ? 'none' : 'inline-block';
    statusPct.classList.add('hidden');
    statusTime.classList.add('hidden');
    statusProgressWrap.classList.add('hidden');
  };

  const startSolveStageTicker = (strandCount: number, triCount: number, threadCount: number) => {
    stopProgressTimers();
    // Estimate expected solve duration from strand budget, mesh density, and core count
    const baseSec = 3.2 + (strandCount / 20000) * 4.4 + (triCount / 50000) * 2.4;
    const threadScale = 24 / Math.max(4, Math.min(24, threadCount || 16));
    solveEstSec = Math.max(3.5, baseSec * Math.pow(threadScale, 0.55));
    const solveBegin = performance.now();
    const phases: Array<[number, number, I18nKey]> = [
      [0.18, 1, 'solver.stage1'],
      [0.40, 2, 'solver.stage2'],
      [0.68, 3, 'solver.stage3'],
      [0.86, 4, 'solver.stage4'],
      [1.0,  5, 'solver.stage5'],
    ];
    solveProgressTimer = window.setInterval(() => {
      if (!solving) {
        stopProgressTimers();
        return;
      }
      const elapsedSec = (performance.now() - solveBegin) / 1000;
      const ratio = elapsedSec / solveEstSec;
      // Smooth asymptotic curve in [14%, 88%]: never stalls at 99% and never exceeds 88% before C++ finishes
      const eased = 1 - Math.exp(-1.85 * ratio);
      const pct = 14 + 74 * eased;
      let phaseIdx = 5;
      let phaseKey: I18nKey = phases[phases.length - 1][2];
      for (const [lim, idx, key] of phases) {
        if (eased <= lim) {
          phaseIdx = idx;
          phaseKey = key;
          break;
        }
      }
      setStatus(`${t(isFacial() ? 'facial.solving' : phaseKey)} (${threadCount}T)`, false, pct, phaseIdx);
    }, 90);
  };

  let lastActiveError: { kind: AppErrorKind; raw: unknown; opts?: AppErrorOptions } | null = null;
  const showAppError = (kind: AppErrorKind, raw: unknown, opts?: AppErrorOptions, sticky = false) => {
    console.error(`[AnyHair:${kind}]`, raw);
    lastActiveError = { kind, raw, opts };
    if (sticky) {
      statusPill.dataset.stickyError = '1';
    } else {
      delete statusPill.dataset.stickyError;
    }
    setStatus(formatAppError(kind, raw, opts), true);
  };

  statusPill.addEventListener('click', () => {
    if ((statusPill.classList.contains('error') || statusPill.classList.contains('warn')) && !statusPill.dataset.stickyError) {
      lastActiveError = null;
      setStatus(null);
    }
  });

  const sourcePart = $<HTMLSelectElement>('sel-source-part');
  const basePart = $<HTMLSelectElement>('sel-base-part');
  const collisionOptions = $('collision-options');
  const checkedParts = () => Array.from(collisionOptions.querySelectorAll<HTMLInputElement>('input:checked'),
    (input) => Number(input.value));
  let sourceAsset: LoadedMesh | null = null;
  let sourceMesh: LoadedMesh | null = null;
  let loadRevision = 0;
  let lastLocalModelFile: File | null = null;
  let headMesh: LoadedMesh | null = null;
  let currentGroom: GroomBuffers | null = null;
  let activeSampleIdRef = '';
  let gpuInitialized = false;

  const renderer = new WebGPUGroomRenderer(canvas, viewportHit);
  renderer.onGpuError = (msg) => showAppError('gpu', msg);
  btnDockResetCam?.addEventListener('click', () => renderer.resetView());

  const suggestFeedbackCategory = (): FeedbackCategory => {
    if (lastActiveError?.kind === 'gpu') return 'gpu_compat';
    if (lastActiveError?.kind === 'export') return 'export_issue';
    if (lastActiveError?.kind === 'solve' || lastActiveError?.kind === 'load' || lastActiveError?.kind === 'head') return 'solve_error';
    return 'solve_error';
  };

  initFeedbackModal(() => ({
    stage: app.dataset.stage === 'studio' ? 'studio' : 'landing',
    suggestedCategory: suggestFeedbackCategory(),
    sourceMesh,
    lastLocalFile: lastLocalModelFile,
    hasSolvedGroom: Boolean(currentGroom),
    activeSampleId: activeSampleIdRef || null,
    lastErrorKind: lastActiveError?.kind ?? null,
    lastErrorRaw: lastActiveError ? (lastActiveError.raw instanceof Error ? lastActiveError.raw.message : String(lastActiveError.raw ?? '')) : null,
    gpuInfo: gpuInitialized ? renderer.getDeviceInfo() : null,
    solveParams: sourceMesh
      ? { ...readSolveParams(), hasHeadMesh: Boolean(headMesh || checkedParts().length) }
      : null,
    captureRenderCanvas: () => (gpuInitialized ? renderer.captureRenderCanvas(512) : Promise.resolve(null)),
  }));

  try {
    await renderer.init();
    gpuInitialized = true;
    const gInfo = renderer.getDeviceInfo();
    recordLog('webgpu', `Ready: ${gInfo.vendor || 'unknown'} ${gInfo.description || gInfo.architecture || ''} (maxStorage=${Math.round(gInfo.maxStorageBufferBindingSize / 1048576)}MB)`);
  } catch (err) {
    document.getElementById('landing-stage')?.classList.add('webgpu-unavailable');
    showAppError('gpu', err, undefined, true);
    onLangChange(() => {
      if (lastActiveError) {
        setStatus(formatAppError(lastActiveError.kind, lastActiveError.raw, lastActiveError.opts), true);
      }
    });
    return;
  }

  const styleSelect = $<HTMLSelectElement>('hair-style');
  const headStyle = () => HEAD_STYLES[styleSelect.value as HeadHairStyleId];
  let solvingStyle = HEAD_STYLES.default;
  let committedStyle = HEAD_STYLES.default;
  // Split the shared slider only once a head preset overrides it. The preview may
  // still be facial while the user is configuring the next head solve.
  const roughnessInput = $<HTMLInputElement>('inp-roughness');
  let styleRoughness: { head: string; facial: string } | undefined;
  const previewMode = () => (currentGroom?.facial ?? isFacial()) ? 'facial' : 'head';
  let pendingPresetChildren: number | null = null;
  let solving = false;
  let autoFrontRetried = false;
  let lastSolveFrontAxis = 0;
  let lastSolveTargetStrands = 20000;
  let autoFrontNoticeAxis: number | null = null;
  let reqId = 0;
  let workerAckTimer: number | null = null;
  let workerReclaimTimer: number | null = null;
  let workerBooted = false;
  let workerBootError: string | null = null;
  let worker: Worker | null = null;

  const clearWorkerAckTimer = () => {
    if (workerAckTimer !== null) {
      window.clearTimeout(workerAckTimer);
      workerAckTimer = null;
    }
  };

  const clearWorkerReclaimTimer = () => {
    if (workerReclaimTimer !== null) {
      window.clearTimeout(workerReclaimTimer);
      workerReclaimTimer = null;
    }
  };

  const releaseSolverWorker = () => {
    clearWorkerReclaimTimer();
    if (!worker || solving) return;
    try {
      worker.terminate();
    } catch {
      // ignore
    }
    worker = null;
    workerBooted = false;
    workerBootError = null;
  };

  const scheduleWorkerReclaim = (delayMs = 15000) => {
    clearWorkerReclaimTimer();
    workerReclaimTimer = window.setTimeout(() => {
      workerReclaimTimer = null;
      releaseSolverWorker();
    }, delayMs);
  };

  const failSolve = (rawError: unknown, recreateWorker = false) => {
    clearWorkerAckTimer();
    stopProgressTimers();
    solving = false;
    btnSolve.disabled = !sourceMesh;
    if (btnDockSolve) btnDockSolve.disabled = !sourceMesh;
    setDockSolveLabel(null);
    showAppError('solve', rawError, { hasHeadMesh: Boolean(headMesh), frontAxis: lastSolveFrontAxis });
    if (recreateWorker) {
      releaseSolverWorker();
    } else {
      scheduleWorkerReclaim(12000);
    }
  };

  const localizeWorkerStage = (data: { stage?: string; message?: string; strandCount?: number; threadCount?: number; is64?: boolean }): string => {
    if (getLang() === 'zh') return data.message ?? t('solver.solving');
    switch (data.stage) {
      case 'init':
      case 'wasm_load':
        return 'Loading multi-threaded WASM engine...';
      case 'wasm_init':
        return data.is64 ? 'Initializing 64-bit worker pool & memory (16GB)...' : 'Initializing worker pool & memory...';
      case 'solving':
        return `Solving ${(data.strandCount ?? 20000).toLocaleString()} strands (${data.threadCount ?? 16}T)...`;
      case 'pack_gpu':
        return 'Packing WebGPU buffers & clump guides...';
      case 'transfer':
        return 'Uploading groom to WebGPU...';
      default:
        return data.message ?? 'Solving...';
    }
  };

  const syncExportSummary = () => {
    if (currentGroom) {
      $('sum-export').textContent = getLang() === 'en'
        ? `${currentGroom.renderCount.toLocaleString()} strands ready`
        : `${currentGroom.renderCount.toLocaleString()} 发丝就绪`;
    } else if (sourceMesh) {
      $('sum-export').textContent = t('export.pending');
    } else {
      $('sum-export').textContent = 'UE / Maya XGen';
    }
  };

  const handleWorkerMessage = async (ev: MessageEvent) => {
    const data = ev.data;
    if (!data) return;
    if (data.type === 'boot' || data.type === 'pong') {
      workerBooted = true;
      workerBootError = null;
      return;
    }
    if (data.id !== reqId) return;
    clearWorkerAckTimer();
    if (data.type === 'progress') {
      const pct = typeof data.percent === 'number' ? data.percent : null;
      const msg = localizeWorkerStage(data);
      if (data.stage === 'solving') {
        setStatus(msg, false, pct ?? 14, 1);
        startSolveStageTicker(
          data.strandCount ?? 20000,
          data.triangleCount ?? 40000,
          data.threadCount ?? 16,
        );
      } else {
        if (data.stage === 'pack_gpu' || data.stage === 'transfer') {
          stopProgressTimers();
          setStatus(msg, false, pct, 5);
        } else {
          setStatus(msg, false, pct, 1);
        }
      }
    } else if (data.type === 'done') {
      stopProgressTimers();
      const next = data.groom as GroomWithPreview;
      if (typeof next.stats?.wasm_mode === 'string') {
        document.documentElement.dataset.wasmMode = next.stats.wasm_mode;
      }
      try {
        if (!await renderer.setGroom(next, () => solving && data.id === reqId)) return;
      } catch (error) {
        if (data.id !== reqId || !solving) return;
        solving = false;
        btnSolve.disabled = !sourceMesh;
        if (btnDockSolve) btnDockSolve.disabled = !sourceMesh;
        setDockSolveLabel(null);
        showAppError('gpu', error);
        scheduleWorkerReclaim(12000);
        return;
      }
      // Exporters retain the lossless arrays. The staging payload can now be collected.
      const { gpu: _uploadedPreview, ...exportGroom } = next;
      currentGroom = exportGroom;
      committedStyle = solvingStyle;
      solving = false;
      solverSettingsPending = false;
      btnSolve.disabled = false;
      if (btnDockSolve) btnDockSolve.disabled = false;
      setDockSolveLabel(null);
      if (!next.facial && pendingPresetChildren !== null) {
        $<HTMLInputElement>('inp-children').value = String(pendingPresetChildren);
        pendingPresetChildren = null;
        $('val-children').textContent = $<HTMLInputElement>('inp-children').value;
      }
      syncPreviewMode();
      btnExportAbc.disabled = false;
      btnExportGuides.disabled = false;
      btnExportScalp.disabled = false;
      btnExportXgenGuides.disabled = false;
      btnExportXgenInteractive.disabled = false;
      btnHeadShake.disabled = next.facial;
      if (btnDockShake) btnDockShake.disabled = next.facial;
      btnXpbdReset.disabled = next.facial;
      syncExportSummary();
      const fallbackAxisLabel = autoFrontNoticeAxis !== null ? (FRONT_LABELS[autoFrontNoticeAxis] ?? '+X') : null;
      const sparseThreshold = Math.max(200, Math.round(lastSolveTargetStrands * 0.15));
      const isSeverelySparse = !next.facial && currentGroom.renderCount < sparseThreshold;
      const doneMsg = isSeverelySparse
        ? (getLang() === 'en'
          ? `Only ${currentGroom.renderCount.toLocaleString()} strands generated (target ${lastSolveTargetStrands.toLocaleString()}).\nTry switching Front Axis (+X / -X / +Y / -Y) in bottom "Solve Hair", or click ↻90° if sideways. (Click to dismiss)`
          : `仅生成 ${currentGroom.renderCount.toLocaleString()} 根发丝（远低于目标 ${lastSolveTargetStrands.toLocaleString()} 根）。\n请在底部「发丝解算」→「正脸朝向」手动切换 +X / -X / +Y / -Y 重试，若模型躺倒请先点 ↻90°。（点击关闭）`)
        : fallbackAxisLabel
          ? (getLang() === 'en'
            ? `Done · ${currentGroom.renderCount.toLocaleString()} strands (view front ${fallbackAxisLabel})`
            : `解算完成 · ${currentGroom.renderCount.toLocaleString()} 根发丝（已按视角正脸 ${fallbackAxisLabel}）`)
          : (getLang() === 'en'
            ? `Done · ${currentGroom.renderCount.toLocaleString()} strands`
            : `解算完成 · ${currentGroom.renderCount.toLocaleString()} 根发丝`);
      const doneHideDelay = fallbackAxisLabel ? 2600 : 650;
      const elapsedSec = solveStartMs > 0 ? (performance.now() - solveStartMs) / 1000 : 0;
      recordLog(
        'solve_done',
        `${sourceMesh?.name ?? 'unknown'}: ${currentGroom.renderCount} strands (${currentGroom.guideCount} guides) in ${elapsedSec.toFixed(2)}s${fallbackAxisLabel ? ` [fallbackFront=${fallbackAxisLabel}]` : ''}${isSeverelySparse ? ' [sparse]' : ''}`,
        isSeverelySparse ? 'warn' : 'info',
      );
      autoFrontNoticeAxis = null;
      if (isSeverelySparse) {
        activeWarnKind = null;
        setStatus(doneMsg, 'warn');
      } else {
        setStatus(doneMsg, false, 100);
        solveDoneHideTimer = window.setTimeout(() => {
          if (!solving) setStatus(null);
        }, doneHideDelay);
      }
      updateHud();
      // Reclaim multi-GB WASM heap + 24 pthreads after 15s idle (GPU rendering & export keep working!)
      scheduleWorkerReclaim(15000);
    } else if (data.type === 'error') {
      const errText = String(data.error ?? '');
      if (
        !isFacial() && !autoFrontRetried &&
        lastSolveFrontAxis === 0 &&
        /Facial aperture is ambiguous|select the world front axis/i.test(errText)
      ) {
        autoFrontRetried = true;
        const fallbackAxis = renderer.getCameraFrontAxis();
        autoFrontNoticeAxis = fallbackAxis;
        recordLog('solve_retry', `Ambiguous front axis, retrying with camera front ${FRONT_LABELS[fallbackAxis] ?? fallbackAxis}`, 'warn');
        $<HTMLSelectElement>('sel-front').value = String(fallbackAxis);
        stopProgressTimers();
        solving = false;
        runSolve(true);
        return;
      }
      failSolve(errText, false);
    }
  };

  const createSolverWorker = (): Worker => {
    workerBooted = false;
    workerBootError = null;
    const w = new Worker(new URL('./solver.worker.ts', import.meta.url), { type: 'module' });
    w.onmessage = handleWorkerMessage;
    w.onerror = (ev: ErrorEvent) => {
      const loc = ev.filename ? ` (${ev.filename.split('/').pop()}:${ev.lineno})` : '';
      const detail = `${ev.message || 'Worker script error'}${loc}`;
      workerBootError = detail;
      console.error('[SolverWorker error]', ev);
      if (solving) {
        failSolve(detail, true);
      }
    };
    w.onmessageerror = (ev: MessageEvent) => {
      workerBootError = 'Worker message deserialization failed';
      console.error('[SolverWorker messageerror]', ev);
      if (solving) {
        failSolve('Solver message transfer failed', true);
      }
    };
    return w;
  };

  const ensureSolverWorker = (): Worker => {
    clearWorkerReclaimTimer();
    if (!worker) {
      worker = createSolverWorker();
    }
    return worker;
  };

  // Reclaim idle WASM memory immediately when the user switches away to another browser tab
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && !solving) {
      releaseSolverWorker();
    }
  });

  // Label dynamic CPU thread options with actual host core counts
  const hwCores = navigator.hardwareConcurrency || 4;
  const selThreads = $<HTMLSelectElement>('sel-threads');
  const autoT = self.crossOriginIsolated ? Math.max(1, Math.min(hwCores, 24)) : 1;
  const maxT = self.crossOriginIsolated ? Math.max(1, Math.min(hwCores, 32)) : 1;
  const halfT = self.crossOriginIsolated ? Math.max(1, Math.min(16, Math.floor(hwCores / 2))) : 1;
  const syncThreadOptions = () => {
    selThreads.options[0].text = `${t('solver.threadAuto')} (${autoT}T)`;
    selThreads.options[1].text = `${t('solver.threadMax')} (${maxT}T)`;
    selThreads.options[2].text = `${t('solver.threadHalf')} (${halfT}T)`;
    selThreads.options[3].text = t('solver.threadSingle');
  };
  syncThreadOptions();

  const facialValue = (field: string) => Number($<HTMLInputElement | HTMLSelectElement>(`facial-${field}`).value);
  const readSolveParams = (): SolveParams => ({
    frontAxis: isFacial() ? facialValue('forward') : Number($<HTMLSelectElement>('sel-front').value),
    partingMode: Number($<HTMLSelectElement>('sel-parting').value),
    seed: 519201,
    strandCount: isFacial() ? facialValue('count') : Number($<HTMLInputElement>('inp-strands').value),
    pointsPerCurve: isFacial() ? facialValue('points') : Number($<HTMLInputElement>('inp-points').value),
    flowPrecision: Number($<HTMLSelectElement>('sel-flow').value),
    threadMode: selThreads.value as ThreadMode,
    rootRadiusMm: isFacial() ? HEAD_STYLES.default.rootRadiusMm : headStyle().rootRadiusMm,
    tipRadiusMm: isFacial() ? HEAD_STYLES.default.tipRadiusMm : headStyle().tipRadiusMm,
    volumeLoft: Number($<HTMLInputElement>('inp-loft').value),
    headClearanceMm: 1.5,
    facial: isFacial() ? {
      preset: facialValue('preset') === 5 ? 2 : facialValue('preset'), flags: facialValue('topology'), guideCount: facialValue('guides'),
      upAxis: facialValue('up'), autoScaleNormalize: $<HTMLInputElement>('facial-autoScale').checked,
      manualScaleMult: facialValue('scale'),
      lengthScale: facialValue('length') * (facialValue('preset') === 5 ? 0.78 : 1),
      densityScale: facialValue('density') * (facialValue('preset') === 5 ? 0.88 : 1),
      widthScale: facialValue('width') * (facialValue('preset') === 5 ? 1.14 : 1),
      launchAngleDeg: facialValue('launch'), clumpStrength: facialValue('clump'),
      frizzStrength: facialValue('frizz'), curlStrength: facialValue('curl'),
      edgeFeather: facialValue('feather'), mouthSetback: facialValue('mouth'),
    } : undefined,
  });

  const readFinishParams = (): FinishParams => ({
    hairTipTaper: $<HTMLInputElement>('hairTipTaper').valueAsNumber,
    hairFrizzWave: $<HTMLInputElement>('hairFrizzWave').valueAsNumber,
    // Preview a different style on already-solved hair without baking the change twice.
    rootRadiusRatio: headStyle().rootRadiusMm / committedStyle.rootRadiusMm,
    tipRadiusRatio: headStyle().tipRadiusMm / committedStyle.tipRadiusMm,
    children: Number($<HTMLInputElement>('inp-children').value),
    density: Number($<HTMLInputElement>('inp-density').value),
    radiusScale: Number($<HTMLInputElement>('inp-radius').value),
    clump: Number($<HTMLInputElement>('inp-clump').value),
    flyaways: Number($<HTMLInputElement>('inp-flyaways').value),
  });

  const readXpbdParams = (): XpbdParams => ({
    enabled: $<HTMLInputElement>('chk-xpbd').checked,
    inertia: Number($<HTMLInputElement>('inp-inertia').value),
    stiffness: Number($<HTMLInputElement>('inp-stiffness').value),
    damping: Number($<HTMLInputElement>('inp-damping').value),
    wind: Number($<HTMLInputElement>('inp-wind').value),
  });

  const readShaderParams = (): ShaderParams => ({
    mode: Number($<HTMLSelectElement>('sel-shader').value),
    rootColor: hexToLinearRgb($<HTMLInputElement>('col-root').value),
    midColor: hexToLinearRgb($<HTMLInputElement>('col-mid').value),
    tipColor: hexToLinearRgb($<HTMLInputElement>('col-tip').value),
    lightAngleDeg: Number($<HTMLInputElement>('inp-light').value),
    roughness: roughnessInput.valueAsNumber,
    radialRoughness: headStyle().radialRoughness,
    coat: headStyle().coat,
    hairRootShadow: $<HTMLInputElement>('hairRootShadow').valueAsNumber,
    hairColorContrast: $<HTMLInputElement>('hairColorContrast').valueAsNumber,
    hairSaturation: $<HTMLInputElement>('hairSaturation').valueAsNumber,
    hairLockVariation: $<HTMLInputElement>('hairLockVariation').valueAsNumber,
    shadowStrength: Number($<HTMLInputElement>('inp-shadow').value),
    selfAoStrength: Number($<HTMLInputElement>('inp-self-ao').value),
    enableAo: $<HTMLInputElement>('chk-ao').checked,
    enableCavity: $<HTMLInputElement>('chk-cavity').checked,
    showHair: $<HTMLInputElement>('chk-show-hair').checked,
    showScalp: $<HTMLInputElement>('chk-show-scalp').checked,
    showSource: $<HTMLInputElement>('chk-show-source').checked,
    showGuides: $<HTMLInputElement>('chk-show-guides').checked,
    facialLookDev: {
      tipTaper: Number($<HTMLInputElement>('facial-look-tip').value),
      strayAmount: Number($<HTMLInputElement>('facial-look-stray').value),
      creviceShadow: Number($<HTMLInputElement>('facial-look-shadow').value),
      colorContrast: Number($<HTMLInputElement>('facial-look-contrast').value),
      lockVariation: Number($<HTMLInputElement>('facial-look-lock').value),
    },
  });

  const statusModule = document.querySelector<HTMLElement>('.bento-module[data-module="status"]');
  const statusTrigger = statusModule?.querySelector<HTMLButtonElement>('.bento-trigger');
  let lastIdle = false;
  const sumStatsMain = document.getElementById('sum-stats-main');
  const sumStatsFps = document.getElementById('sum-stats-fps');
  const updateHud = (fps = renderer.currentFps, idle = lastIdle, forceDetails = false) => {
    lastIdle = idle;
    const fpsNum = fps || 60;
    const isEn = getLang() === 'en';
    const fpsText = idle ? (isEn ? `Idle · ${fpsNum} FPS` : `待机 · ${fpsNum} FPS`) : `${fpsNum} FPS`;
    if (sumStatsFps) sumStatsFps.textContent = `${fpsNum} FPS`;
    const detailsOpen = forceDetails || Boolean(statusModule?.classList.contains('expanded'));
    if (!currentGroom) {
      if (!sourceMesh) {
        if (sumStatsMain) sumStatsMain.textContent = t('status.ready');
        if (detailsOpen) {
          statsBar.innerHTML =
            `<span class="stats-kv"><em>${t('status.engineLabel')}</em><strong>${t('status.ready')}</strong></span>` +
            `<span class="stats-kv"><em>${t('status.fpsLabel')}</em><strong>${fpsText}</strong></span>`;
        }
      } else {
        const triLabel = formatTriCount(sourceMesh.triangleCount, 1);
        if (sumStatsMain) sumStatsMain.textContent = isEn ? `Source ${triLabel}` : `源网格 ${triLabel}`;
        if (detailsOpen) {
          statsBar.innerHTML =
            `<span class="stats-kv"><em>${t('status.trisLabel')}</em><strong>${sourceMesh.triangleCount.toLocaleString()}</strong></span>` +
            `<span class="stats-kv"><em>${t('status.fpsLabel')}</em><strong>${fpsText}</strong></span>` +
            `<span class="stats-kv"><em>${t('status.vertsLabel')}</em><strong>${sourceMesh.vertexCount.toLocaleString()}</strong></span>` +
            `<span class="stats-kv"><em>${t('status.solveStateLabel')}</em><strong>${t('status.pendingSolve')}</strong></span>`;
        }
      }
      return;
    }
    const visibleFibers = renderer.getVisibleFiberCount();
    if (sumStatsMain) {
      sumStatsMain.textContent = isEn
        ? `${visibleFibers.toLocaleString()} strands · ${(currentGroom.elapsedMs / 1000).toFixed(1)}s`
        : `${visibleFibers.toLocaleString()} 发丝 · ${(currentGroom.elapsedMs / 1000).toFixed(1)}s`;
    }
    if (detailsOpen) {
      statsBar.innerHTML =
        `<span class="stats-kv"><em>${t('status.renderedLabel')}</em><strong>${visibleFibers.toLocaleString()}</strong></span>` +
        `<span class="stats-kv"><em>${t('status.guidesLabel')}</em><strong>${currentGroom.guideCount.toLocaleString()}</strong></span>` +
        `<span class="stats-kv"><em>${t('status.timeLabel')}</em><strong>${(currentGroom.elapsedMs / 1000).toFixed(2)}s (${currentGroom.threadsUsed}T${currentGroom.stats?.wasm_mode === 'wasm64' ? ' · 64b' : ''})</strong></span>` +
        `<span class="stats-kv"><em>${t('status.frontFpsLabel')}</em><strong>${FRONT_LABELS[currentGroom.frontAxis] ?? '?'} · ${fpsText}</strong></span>`;
    }
  };
  statusTrigger?.addEventListener('click', () => {
    window.setTimeout(() => updateHud(renderer.currentFps, lastIdle, true), 0);
  });
  renderer.onFps = (fps, idle) => updateHud(fps, idle);

  const updateMeshMeta = () => {
    if (!sourceMesh) {
      meshMeta.textContent = t('import.waiting');
      $('sum-input').textContent = t('import.waitingShort');
      return;
    }
    const isEn = getLang() === 'en';
    const texNote = sourceMesh.baseColorTex
      ? (isEn ? ` · Tex ${sourceMesh.baseColorTex.width}×${sourceMesh.baseColorTex.height}` : ` · 贴图 ${sourceMesh.baseColorTex.width}×${sourceMesh.baseColorTex.height}`)
      : '';
    const diag = sourceMesh.diagnostics;
    let repairNote = '';
    if (diag && (diag.repairedSeams > 0 || diag.repairedWindingTris > 0)) {
      const parts: string[] = [];
      if (diag.repairedSeams > 0) {
        parts.push(isEn ? `${diag.repairedSeams.toLocaleString()} seams` : `${diag.repairedSeams.toLocaleString()} 接缝`);
      }
      if (diag.repairedWindingTris > 0) {
        parts.push(isEn ? `${diag.repairedWindingTris.toLocaleString()} normals` : `${diag.repairedWindingTris.toLocaleString()} 法线`);
      }
      repairNote = isEn ? ` · Repaired ${parts.join(' / ')}` : ` · 已自动修复 ${parts.join(' / ')}`;
    }
    const headNote = headMesh ? (isEn ? ` | Head: ${headMesh.name}` : ` | 头模: ${headMesh.name}`) : '';
    meshMeta.textContent = isEn
      ? `${sourceMesh.name} (${sourceMesh.vertexCount.toLocaleString()} verts, ${sourceMesh.triangleCount.toLocaleString()} tris${texNote}${repairNote})${headNote}`
      : `${sourceMesh.name} (${sourceMesh.vertexCount.toLocaleString()} 顶点, ${sourceMesh.triangleCount.toLocaleString()} 面${texNote}${repairNote})${headNote}`;
    const shortName = sourceMesh.name.replace(/_No_Headband_P2|_P2|\.[^.]+$/g, '').replace(/_/g, ' ');
    const triBadge = formatTriCount(sourceMesh.triangleCount, 0);
    $('sum-input').textContent = `${shortName} · ${triBadge}`;
  };

  // Rebuild localized options by stable index, never by (possibly duplicate) node name.
  const syncPartPicker = (reset = false) => {
    const parts = sourceAsset?.parts ?? [];
    const selected = reset ? '-1' : sourcePart.value || '-1';
    const skin = reset ? '' : basePart.value;
    const checked = new Set(reset ? [] : checkedParts());
    sourcePart.replaceChildren(new Option(t('facial.all'), '-1'));
    basePart.replaceChildren(new Option(t('facial.none'), ''));
    if (headMesh) basePart.add(new Option(`${t('facial.external')} · ${headMesh.name}`, 'external'));
    collisionOptions.replaceChildren();
    parts.forEach((part, i) => {
      const text = `${part.name} · ${formatTriCount(part.triangleCount)}`;
      sourcePart.add(new Option(text, String(i)));
      if (selected === '-1' || selected === String(i)) return;
      basePart.add(new Option(text, String(i)));
      if (isFacial() && skin === String(i)) return;
      const label = document.createElement('label');
      label.className = 'chk';
      const box = document.createElement('input');
      box.type = 'checkbox';
      box.value = String(i);
      box.checked = checked.has(i);
      label.append(box, text);
      collisionOptions.append(label);
    });
    sourcePart.value = selected;
    basePart.value = skin;
    if (basePart.selectedIndex < 0) basePart.selectedIndex = 0;
    $('part-picker').classList.toggle('hidden', parts.length < 2);
    $('skin-picker').classList.toggle('hidden', basePart.options.length < 2);
    $('part-hint').classList.toggle('hidden', selected !== '-1');
    $('collision-parts').classList.toggle('hidden', !collisionOptions.childElementCount);
  };

  const runSolve = (isAutoFrontRetry = false) => {
    if (!sourceMesh || solving) return;
    if (workerBootError) {
      failSolve(workerBootError, true);
      return;
    }
    if (!isAutoFrontRetry) {
      autoFrontRetried = false;
      autoFrontNoticeAxis = null;
    }
    if (isFacial()) {
      const invalid = $('facial-settings').querySelector<HTMLInputElement>('input:invalid');
      if (invalid) {
        if (bottomSolverModule) setModuleExpanded(bottomSolverModule, true);
        invalid.reportValidity();
        return;
      }
    }
    const params = readSolveParams();
    solvingStyle = params.facial ? HEAD_STYLES.default : headStyle();
    lastSolveFrontAxis = params.frontAxis;
    lastSolveTargetStrands = params.strandCount;
    if (bottomSolverModule) setModuleExpanded(bottomSolverModule, false);
    solving = true;
    lastActiveError = null;
    solveStartMs = performance.now();
    solveCurrentPct = 0;
    solveStageIdx = 1;
    stopProgressTimers();
    btnSolve.disabled = true;
    if (btnDockSolve) btnDockSolve.disabled = true;
    setDockSolveLabel(getLang() === 'en' ? 'Solving 2%' : '解算中 2%');
    const retryAxisLabel = FRONT_LABELS[params.frontAxis] ?? '+X';
    const initialStageMsg = isAutoFrontRetry
      ? (getLang() === 'en'
        ? `Symmetric hair · retrying with view front (${retryAxisLabel})`
        : `模型轮廓对称 · 已按当前视角正脸 (${retryAxisLabel}) 自动求解`)
      : t(params.facial ? 'facial.solving' : 'solver.stage1');
    setStatus(initialStageMsg, false, 2, 1);
    const id = ++reqId;
    clearWorkerAckTimer();
    workerAckTimer = window.setTimeout(() => {
      if (solving && id === reqId) {
        const diag = workerBootError
          ? ` (${workerBootError})`
          : ` (booted=${workerBooted}, isolated=${self.crossOriginIsolated})`;
        failSolve(`Solver thread unresponsive${diag}`, true);
      }
    }, 10000);
    try {
      const solverMesh = prepareMeshForSolver(sourceMesh);
      const asset = sourceAsset ?? sourceMesh;
      const skin = params.facial ? basePart.value : '';
      const base = skin === 'external' ? headMesh : skin ? selectMeshPart(asset, Number(skin)) : null;
      const baseMesh = base ? { ...prepareHeadMeshForSolver(base), triangleUv: base.triangleUv } : undefined;
      const collisionIds = checkedParts();
      const solverHead = prepareColliders(asset, collisionIds, skin === 'external' ? null : headMesh);
      const compactNote =
        solverMesh.vertexCount < solverMesh.originalVertexCount
          ? `, compact=${solverMesh.originalVertexCount}v->${solverMesh.vertexCount}v`
          : '';
      recordLog(
        'solve_start',
        `#${id} ${sourceMesh.name} (${sourceMesh.triangleCount}t${compactNote}, strands=${params.strandCount}, pts=${params.pointsPerCurve}, loft=${params.volumeLoft.toFixed(2)}, front=${params.frontAxis}${solverHead ? ', collider=1' : ''}${params.facial ? ', facial=1' : ''}${isAutoFrontRetry ? ', retry=1' : ''})`,
      );
      // Only transfer freshly extracted geometry. Cached assets must stay usable
      // for retries, part switches, rotation and the next solve.
      const transfer: Transferable[] = [];
      if (solverHead && collisionIds.length) transfer.push(solverHead.positions.buffer, solverHead.indices.buffer);
      if (baseMesh && skin !== 'external') {
        transfer.push(baseMesh.positions.buffer, baseMesh.indices.buffer);
        if (baseMesh.triangleUv) transfer.push(baseMesh.triangleUv.buffer);
      }
      const w = ensureSolverWorker();
      w.postMessage({
        id,
        mesh: solverMesh,
        headMesh: solverHead,
        baseMesh,
        params,
        wasmBaseUrl: new URL(`${import.meta.env.BASE_URL}wasm/`, document.baseURI).href,
        previewBudget: renderer.getPreviewBudget(),
      }, transfer);
    } catch (err) {
      failSolve(err, true);
    }
  };

  const cancelActiveSolve = () => {
    if (!solving) return;
    ++reqId;
    clearWorkerAckTimer();
    stopProgressTimers();
    solving = false;
    setDockSolveLabel(null);
    releaseSolverWorker();
  };

  const loadSource = async (loader: Promise<LoadedMesh>, autoSolve = false, filename?: string, switchingPart = false) => {
    const revision = ++loadRevision;
    lastActiveError = null;
    try {
      cancelActiveSolve();
      const fromLanding = app.dataset.stage === 'landing';
      if (!fromLanding) {
        setStatus(getLang() === 'en' ? 'Parsing 3D hair mesh...' : '解析三维发模中...');
      }
      const loaded = await loader;
      if (revision !== loadRevision) return;
      // A new solve may have started while a dense file was decoding.
      cancelActiveSolve();
      if (!switchingPart) sourceAsset = loaded;
      sourceMesh = loaded;
      syncPartPicker(!switchingPart);
      currentGroom = null;
      syncPreviewMode();
      solverSettingsPending = false;
      autoFrontRetried = false;
      autoFrontNoticeAxis = null;
      lastActiveError = null;
      $<HTMLSelectElement>('sel-front').value = '0';
      setDockSolveLabel(null);
      btnExportAbc.disabled = true;
      btnExportGuides.disabled = true;
      btnExportScalp.disabled = true;
      btnExportXgenGuides.disabled = true;
      btnExportXgenInteractive.disabled = true;
      btnHeadShake.disabled = true;
      if (btnDockShake) btnDockShake.disabled = true;
      btnXpbdReset.disabled = true;
      syncExportSummary();
      // Default untextured clay meshes to Golden Champagne for rich preview; textured meshes use Source Color
      const hasColorData = Boolean(sourceMesh.baseColorTex || sourceMesh.vertexColors);
      $<HTMLSelectElement>('sel-shader').value = hasColorData ? '0' : '2';
      $('custom-colors').classList.add('hidden');
      syncShader();
      renderer.setSourceMesh(sourceMesh);
      if (!fromLanding) {
        canvas.classList.remove('canvas-pop-in');
        void canvas.offsetWidth;
        canvas.classList.add('canvas-pop-in');
      }
      btnSolve.disabled = false;
      if (btnDockSolve) btnDockSolve.disabled = false;
      if (btnRotateUp) btnRotateUp.disabled = false;
      updateMeshMeta();
      updateHud();
      const warnKind = isFacial() || sourceMesh.parts ? null : sourceMesh.diagnostics?.warningKind ?? null;
      const texTags: string[] = [];
      if (sourceMesh.baseColorTex) texTags.push(`baseColor(${sourceMesh.baseColorTex.width}x${sourceMesh.baseColorTex.height})`);
      if (sourceMesh.normalTex) texTags.push(`normal(${sourceMesh.normalTex.width}x${sourceMesh.normalTex.height})`);
      if (sourceMesh.vertexColors) texTags.push('vcol');
      const srcOrigin = activeSampleIdRef && !lastLocalModelFile
        ? `sample:${activeSampleIdRef}`
        : `local(${lastLocalModelFile ? `${(lastLocalModelFile.size / (1024 * 1024)).toFixed(2)}MB` : 'buf'})`;
      recordLog(
        'mesh_load',
        `${srcOrigin} ${sourceMesh.name} (${sourceMesh.vertexCount}v, ${sourceMesh.triangleCount}t${texTags.length ? `, tex=${texTags.join('+')}` : ''})`,
      );
      if (warnKind) {
        recordLog('mesh_warn', `${sourceMesh.name}: ${warnKind}`, 'warn');
      }
      const warnKey = meshWarnKey(warnKind);
      if (autoSolve) {
        runSolve();
      } else if (warnKey) {
        activeWarnKind = warnKind;
        setStatus(t(warnKey), 'warn');
      } else {
        setStatus(null);
      }
    } catch (err) {
      if (revision === loadRevision) {
        btnSolve.disabled = !sourceMesh;
        if (btnDockSolve) btnDockSolve.disabled = !sourceMesh;
        showAppError('load', err, { filename });
      }
    }
  };

  // File inputs (load preview only; user starts solve manually)
  const fileSourceInput = $<HTMLInputElement>('file-source');
  fileSourceInput.addEventListener('change', async (e) => {
    const f = (e.target as HTMLInputElement).files?.[0];
    if (!f) return;
    fileSourceInput.value = '';
    lastLocalModelFile = f;
    activeSampleIdRef = '';
    if (app.dataset.stage === 'landing') {
      await landing.triggerFileTransition(f);
    } else {
      await loadSource(f.arrayBuffer().then((b) => loadMeshFromArrayBuffer(b, f.name)), false, f.name);
    }
  });

  $<HTMLInputElement>('file-head').addEventListener('change', async (e) => {
    const input = e.target as HTMLInputElement;
    const f = input.files?.[0];
    if (!f) return;
    input.value = '';
    try {
      setStatus(getLang() === 'en' ? 'Parsing head collision mesh...' : '解析头模网格...');
      headMesh = await loadMeshFromArrayBuffer(await f.arrayBuffer(), f.name);
      syncPartPicker();
      markSolverSettingsPending();
      recordLog('head_load', `${headMesh.name} (${headMesh.vertexCount}v, ${headMesh.triangleCount}t)`);
      updateMeshMeta();
      lastActiveError = null;
      setStatus(null);
    } catch (err) {
      showAppError('head', err, { filename: f.name });
    }
  });

  $('btn-clear-head').addEventListener('click', () => {
    headMesh = null;
    syncPartPicker();
    markSolverSettingsPending();
    updateMeshMeta();
  });

  btnRotateUp?.addEventListener('click', () => {
    if (!sourceMesh || solving) return;
    try {
      // Keep every selectable node (including skin and barriers) in the same frame.
      sourceAsset = rotateMeshUpAxis(sourceAsset ?? sourceMesh);
      sourceMesh = selectMeshPart(sourceAsset, Number(sourcePart.value));
      currentGroom = null;
      syncPreviewMode();
      solverSettingsPending = false;
      autoFrontRetried = false;
      autoFrontNoticeAxis = null;
      lastActiveError = null;
      const selFront = $<HTMLSelectElement>('sel-front');
      const prevFront = selFront.value;
      // Rotation around X maps +-Y onto vertical -/+Z, so reset +-Y front to Auto; preserve +-X
      const frontReset = prevFront === '3' || prevFront === '4';
      if (frontReset) {
        selFront.value = '0';
      }
      recordLog('rotate_up', `Rotated up-axis for ${sourceMesh.name} (front=${prevFront}->${selFront.value})`);
      btnExportAbc.disabled = true;
      btnExportGuides.disabled = true;
      btnExportScalp.disabled = true;
      btnExportXgenGuides.disabled = true;
      btnExportXgenInteractive.disabled = true;
      btnHeadShake.disabled = true;
      if (btnDockShake) btnDockShake.disabled = true;
      btnXpbdReset.disabled = true;
      syncExportSummary();
      renderer.setSourceMesh(sourceMesh);
      updateHud();
      if (solveDoneHideTimer !== null) {
        window.clearTimeout(solveDoneHideTimer);
        solveDoneHideTimer = null;
      }
      const isEn = getLang() === 'en';
      const curFrontLabel = FRONT_LABELS[Number(selFront.value)];
      const rotateHint = frontReset
        ? (isEn
          ? 'Rotated mesh 90° · Front Axis reset to Auto (set +X/-X/+Y/-Y in Solve Hair if needed)'
          : '已旋转模型 90° · 正脸朝向已重置为 Auto（如解算异常请在底部「发丝解算」手动切换方向）')
        : curFrontLabel
          ? (isEn
            ? `Rotated mesh 90° · Kept Front Axis ${curFrontLabel} (switch in Solve Hair if needed)`
            : `已旋转模型 90° · 保持正脸朝向 ${curFrontLabel}（如解算异常请在底部「发丝解算」切换方向）`)
          : (isEn
            ? 'Rotated mesh 90° · If solving fails, try manually setting Front Axis (+X/-X/+Y/-Y) in Solve Hair'
            : '已旋转模型 90° · 若解算失败请在底部「发丝解算」→「正脸朝向」手动切换 +X/-X/+Y/-Y');
      setStatus(isFacial() ? (isEn ? 'Rotated mesh 90° · Check Forward and Up axes' : '已旋转模型 90° · 请检查正面轴和上方轴') : rotateHint, 'info');
      solveDoneHideTimer = window.setTimeout(() => {
        if (!solving && !lastActiveError) setStatus(null);
      }, 3600);
    } catch (err) {
      showAppError('gpu', err);
    }
  });

  // Dynamic P2.0 & H3.5 Sample Catalog + 3-Column Visual Thumbnail Grid (no names, top-left P2.0/H3.5 badge)
  const sampleGrid = $('sample-grid');
  const filterButtons = Array.from(document.querySelectorAll<HTMLButtonElement>('.sample-filter-btn'));
  let allSamples: SampleItem[] = [];
  let activeSampleId = '';
  let activeFilter: 'ALL' | 'P2.0' | 'H3.5' = 'ALL';

  const syncSampleGridActive = () => {
    sampleGrid.querySelectorAll<HTMLButtonElement>('.sample-tile').forEach((tile) => {
      tile.classList.toggle('active', tile.dataset.id === activeSampleId);
    });
    const cur = allSamples.find((s) => s.id === activeSampleId);
    if (cur) {
      $('sum-sample').textContent = cur.tag;
    }
  };

  const selectSample = async (sample: SampleItem) => {
    activeSampleId = sample.id;
    activeSampleIdRef = sample.id;
    lastLocalModelFile = null;
    syncSampleGridActive();
    const filename = sample.model.split('/').pop() || `${sample.id}.glb`;
    await loadSource(loadMeshFromUrl(sample.model, filename), false);
  };

  const renderSampleGrid = () => {
    sampleGrid.innerHTML = '';
    const list = activeFilter === 'ALL' ? allSamples : allSamples.filter((s) => s.tag === activeFilter);
    for (const sample of list) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sample-tile' + (sample.id === activeSampleId ? ' active' : '');
      btn.dataset.id = sample.id;
      btn.dataset.tag = sample.tag;
      btn.setAttribute('aria-label', getLang() === 'en' ? `${sample.tag} Sample` : `${sample.tag} 参考案例`);
      btn.innerHTML =
        `<span class="sample-badge ${sample.tag === 'H3.5' ? 'badge-h35' : 'badge-p2'}">${sample.tag}</span>` +
        `<img src="${sample.thumb}" alt="" loading="lazy" draggable="false" />`;
      btn.addEventListener('click', () => {
        if (sample.id === activeSampleId && sourceMesh) return;
        void selectSample(sample);
      });
      sampleGrid.appendChild(btn);
    }
  };

  filterButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      activeFilter = (btn.dataset.filter as 'ALL' | 'P2.0' | 'H3.5') || 'ALL';
      filterButtons.forEach((b) => b.classList.toggle('active', b === btn));
      renderSampleGrid();
    });
  });

  // Liquid-Glass Start Screen (Centered "+" Hub + Colliding Floating Sample Blocks)
  renderer.setPaused(true);
  const landing = new LiquidLandingStage(
    $('landing-stage'),
    $('landing-field'),
    $('landing-hub'),
    $('landing-liquid-layer'),
    {
      onSelectSample: (sample) => {
        lastLocalModelFile = null;
        activeSampleIdRef = sample.id;
        return selectSample(sample);
      },
      onPrefetchSample: (sample) => {
        void prefetchMeshUrl(sample.model);
      },
      onSelectLocalFile: (file) => {
        lastLocalModelFile = file;
        activeSampleIdRef = '';
        return loadSource(file.arrayBuffer().then((b) => loadMeshFromArrayBuffer(b, file.name)), false, file.name);
      },
      onRequestFileDialog: () => fileSourceInput.click(),
      onStageChange: (stage) => renderer.setPaused(stage === 'landing'),
    },
  );

  // Clicking the Left Radial "返回主页" card or brand title gathers ALL Studio controls to center, then scatters back to Start Screen!
  const goHomeLanding = () => {
    collapseAllModules();
    if (!solving) releaseSolverWorker();
    void landing.show();
  };
  document.getElementById('btn-home-landing')?.addEventListener('click', goHomeLanding);
  document.getElementById('btn-back-home')?.addEventListener('click', goHomeLanding);

  // Drag & Drop (supports dropping onto both Start Screen and Studio!)
  const dropOverlay = $('drop-overlay');
  let dragDepth = 0;
  window.addEventListener('dragenter', (e) => {
    e.preventDefault();
    dragDepth++;
    dropOverlay.classList.remove('hidden');
  });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('dragleave', () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dropOverlay.classList.add('hidden');
  });
  window.addEventListener('drop', async (e) => {
    e.preventDefault();
    dragDepth = 0;
    dropOverlay.classList.add('hidden');
    const f = e.dataTransfer?.files?.[0];
    if (!f) return;
    lastLocalModelFile = f;
    activeSampleIdRef = '';
    if (app.dataset.stage === 'landing') {
      await landing.triggerFileTransition(f);
    } else {
      await loadSource(f.arrayBuffer().then((b) => loadMeshFromArrayBuffer(b, f.name)), false, f.name);
    }
  });

  // Presets & solver settings: stage changes only — never mutate already-solved hair until user re-solves!
  const presetButtons = document.querySelectorAll<HTMLButtonElement>('.btn-preset');
  const markSolverSettingsPending = () => {
    if (currentGroom && !solving) {
      solverSettingsPending = true;
      btnSolve.textContent = t('solver.regen');
    }
  };
  const syncAxes = () => {
    const forward = $<HTMLSelectElement>('facial-forward');
    const up = Math.ceil(facialValue('up') / 2);
    for (const option of Array.from(forward.options)) {
      option.disabled = Math.ceil(Number(option.value) / 2) === up;
    }
    if (forward.selectedOptions[0]?.disabled) forward.value = '0';
  };
  syncAxes();
  bottomSolverModule?.classList.toggle('facial-mode', isFacial());
  $('facial-up').addEventListener('change', syncAxes);
  $('facial-preset').addEventListener('change', () => {
    // Preset budgets, launch and clearance mirror facial_hair.cpp; keep styling overrides.
    const defaults = [
      [600, 38000, 5, 47, 0.72], [850, 32000, 9, 28, 1],
      [950, 34000, 11, 32, 1.25], [1050, 34000, 15, 37, 1.55],
    ][facialValue('preset') === 5 ? 0 : facialValue('preset') - 1];
    ['guides', 'count', 'points', 'launch', 'mouth'].forEach((key, i) => {
      $<HTMLInputElement>(`facial-${key}`).value = String(defaults[i]);
    });
    if (facialValue('preset') === 5) {
      $<HTMLInputElement>('facial-clump').value = '0.74';
      $<HTMLInputElement>('facial-frizz').value = '0.35';
      $<HTMLInputElement>('facial-curl').value = '0.35';
      $<HTMLInputElement>('facial-feather').value = '0.90';
    }
  });
  $('facial-lookdev').addEventListener('input', () => renderer.updateShader(readShaderParams()));
  $('facial-settings').addEventListener('input', markSolverSettingsPending);
  $('facial-settings').addEventListener('change', markSolverSettingsPending);
  collisionOptions.addEventListener('change', markSolverSettingsPending);
  basePart.addEventListener('change', () => syncPartPicker());
  groomMode.addEventListener('change', () => {
    bottomSolverModule?.classList.toggle('facial-mode', isFacial());
    if (!currentGroom && styleRoughness) {
      roughnessInput.value = styleRoughness[previewMode()];
      syncShader();
    }
    syncPartPicker();
    if (isFacial() && activeWarnKind) setStatus(null);
    markSolverSettingsPending();
    setDockSolveLabel(null);
  });
  sourcePart.addEventListener('change', () => {
    if (!sourceAsset || solving) return;
    const asset = sourceAsset;
    const id = Number(sourcePart.value);
    void loadSource(Promise.resolve().then(() => selectMeshPart(asset, id)), false, asset.name, true);
  });
  const syncSolverLabels = () => {
    const strands = Number($<HTMLInputElement>('inp-strands').value);
    const pts = $<HTMLInputElement>('inp-points').value;
    const loft = Number($<HTMLInputElement>('inp-loft').value).toFixed(2);
    $('val-strands').textContent = String(strands);
    $('val-points').textContent = pts;
    $('val-loft').textContent = loft;
    const sumSolver = document.getElementById('sum-solver');
    if (sumSolver) sumSolver.textContent = `${Math.round(strands / 1000)}k · ${pts}pt · Loft ${loft}`;
    markSolverSettingsPending();
  };
  presetButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      presetButtons.forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const p = btn.dataset.preset;
      if (p === 'light') {
        $<HTMLInputElement>('inp-strands').value = '20000';
        $<HTMLInputElement>('inp-points').value = '24';
        pendingPresetChildren = 2;
      } else if (p === 'standard') {
        $<HTMLInputElement>('inp-strands').value = '42000';
        $<HTMLInputElement>('inp-points').value = '28';
        pendingPresetChildren = 3;
      } else {
        $<HTMLInputElement>('inp-strands').value = '64000';
        $<HTMLInputElement>('inp-points').value = '32';
        pendingPresetChildren = 3;
      }
      syncSolverLabels();
    });
  });

  ['inp-strands', 'inp-points', 'inp-loft'].forEach((id) => {
    $(id).addEventListener('input', syncSolverLabels);
  });
  ['sel-front', 'sel-parting', 'sel-flow', 'sel-threads'].forEach((id) => {
    $(id).addEventListener('change', markSolverSettingsPending);
  });
  btnSolve.addEventListener('click', () => runSolve(false));
  btnDockSolve?.addEventListener('click', () => runSolve(false));

  // Real-time WebGPU Finish controls (instant 60 FPS update!)
  const syncFinish = () => {
    const fp = readFinishParams();
    $('val-children').textContent = String(fp.children);
    $('val-density').textContent = fp.density.toFixed(2);
    $('val-radius').textContent = fp.radiusScale.toFixed(2);
    $('val-clump').textContent = fp.clump.toFixed(2);
    $('val-flyaways').textContent = fp.flyaways.toFixed(2);
    $('sum-finish').textContent = currentGroom?.facial ? t('facial.preview') : getLang() === 'en'
      ? `×${fp.children} · Den ${Math.round(fp.density * 100)}% · Clump ${fp.clump.toFixed(2)}`
      : `×${fp.children} · 密度 ${Math.round(fp.density * 100)}% · 聚束 ${fp.clump.toFixed(2)}`;
    renderer.updateFinish(fp);
    updateHud();
  };
  ['inp-children', 'inp-density', 'inp-radius', 'inp-clump', 'inp-flyaways'].forEach((id) => {
    $(id).addEventListener('input', () => {
      if (id === 'inp-children') pendingPresetChildren = null;
      syncFinish();
    });
  });

  // Shader & display controls
  const shaderShortLabel = (mode: number): string => {
    const keys: Record<number, I18nKey> = {
      0: 'shader.short0',
      1: 'shader.short1',
      2: 'shader.short2',
      3: 'shader.short3',
      4: 'shader.short4',
    };
    return t(keys[mode] ?? 'shader.short0');
  };
  const syncShader = () => {
    if (styleRoughness) styleRoughness[previewMode()] = roughnessInput.value;
    const sp = readShaderParams();
    $('val-light').textContent = `${sp.lightAngleDeg}°`;
    $('val-roughness').textContent = sp.roughness.toFixed(2);
    $('val-shadow').textContent = sp.shadowStrength.toFixed(2);
    $('val-self-ao').textContent = sp.selfAoStrength.toFixed(2);
    $('sum-shader').textContent = `${shaderShortLabel(sp.mode)} · ${sp.lightAngleDeg}° · R ${sp.roughness.toFixed(2)}`;
    $('custom-colors').classList.toggle('hidden', sp.mode !== 3);
    renderer.updateShader(sp);
  };
  [
    'sel-shader', 'col-root', 'col-mid', 'col-tip', 'inp-light', 'inp-roughness', 'inp-shadow', 'inp-self-ao',
    'chk-ao', 'chk-cavity', 'chk-show-hair', 'chk-show-scalp', 'chk-show-source', 'chk-show-guides',
  ].forEach((id) => {
    $(id).addEventListener('input', syncShader);
    $(id).addEventListener('change', syncShader);
  });

  const syncHeadLookLabel = (input: HTMLInputElement) => {
    $(`val-${input.id}`).textContent = input.valueAsNumber.toFixed(2);
  };
  $('hair-lookdev').addEventListener('input', (event) => {
    const input = event.target as HTMLInputElement;
    syncHeadLookLabel(input);
    if (currentGroom?.facial) return;
    if (input.id === 'hairTipTaper' || input.id === 'hairFrizzWave') syncFinish();
    else syncShader();
  });
  styleSelect.addEventListener('change', () => {
    const style = headStyle();
    pendingPresetChildren = null;
    $<HTMLInputElement>('inp-children').value = String(style.gnChildren);
    $<HTMLInputElement>('inp-clump').value = String(style.gnClump);
    $<HTMLInputElement>('inp-flyaways').value = String(style.gnFlyaways);
    styleRoughness = { head: String(style.roughness), facial: styleRoughness?.facial ?? roughnessInput.value };
    if (!currentGroom?.facial) roughnessInput.value = styleRoughness.head;
    for (const key of HEAD_LOOK_KEYS) {
      const input = $<HTMLInputElement>(key);
      input.valueAsNumber = style[key];
      syncHeadLookLabel(input);
    }
    syncFinish();
    syncShader();
    // The exact radii are also passed to the next explicit solve for export.
    if (!solving) setDockSolveLabel(null);
  });

  // Real-time WebGPU XPBD physics controls
  const syncXpbd = () => {
    const xp = readXpbdParams();
    $('val-inertia').textContent = xp.inertia.toFixed(2);
    $('val-stiffness').textContent = xp.stiffness.toFixed(2);
    $('val-damping').textContent = xp.damping.toFixed(3);
    $('val-wind').textContent = xp.wind.toFixed(2);
    $('sum-xpbd').textContent = currentGroom?.facial ? t('physics.off') : xp.enabled
      ? (getLang() === 'en' ? `XPBD On · Inertia ${xp.inertia.toFixed(2)}` : `XPBD 开启 · 惯性 ${xp.inertia.toFixed(2)}`)
      : t('physics.off');
    renderer.updateXpbd(xp);
  };
  ['chk-xpbd', 'inp-inertia', 'inp-stiffness', 'inp-damping', 'inp-wind'].forEach((id) => {
    $(id).addEventListener('input', syncXpbd);
    $(id).addEventListener('change', syncXpbd);
  });
  // The committed preview, not the mode being edited, owns the live controls.
  const syncPreviewMode = () => {
    const facial = Boolean(currentGroom?.facial);
    for (const id of ['inp-children', 'inp-clump', 'inp-flyaways', 'inp-self-ao', 'chk-cavity',
      'chk-xpbd', 'inp-inertia', 'inp-stiffness', 'inp-damping', 'inp-wind']) {
      $<HTMLInputElement>(id).disabled = facial;
    }
    if (styleRoughness) roughnessInput.value = styleRoughness[previewMode()];
    syncFinish();
    syncShader();
    syncXpbd();
  };
  const triggerShake = () => {
    $<HTMLInputElement>('chk-xpbd').checked = true;
    syncXpbd();
    renderer.triggerHeadShake();
  };
  btnHeadShake.addEventListener('click', triggerShake);
  btnDockShake?.addEventListener('click', triggerShake);
  btnXpbdReset.addEventListener('click', () => {
    renderer.resetXpbd();
  });

  // Export buttons (guarded against browser Blob/ArrayBuffer OOM)
  const runExport = (kind: string, fn: () => { filename: string; size: number }) => {
    if (!currentGroom) return;
    try {
      const { filename, size } = fn();
      recordLog('export', `${kind}: ${filename} (${(size / 1024).toFixed(1)} KB)`);
    } catch (err) {
      showAppError('export', err);
    }
  };
  btnExportAbc.addEventListener('click', () => runExport('abc_groom', () => {
    const base = (sourceMesh?.name ?? 'groom').replace(/\.[^.]+$/, '');
    const blob = exportGroomAlembic(currentGroom!, false);
    const filename = `${base}_ue_groom.abc`;
    triggerDownload(blob, filename);
    return { filename, size: blob.size };
  }));
  btnExportGuides.addEventListener('click', () => runExport('abc_guides', () => {
    const base = (sourceMesh?.name ?? 'groom').replace(/\.[^.]+$/, '');
    const blob = exportGroomAlembic(currentGroom!, true);
    const filename = `${base}_guides.abc`;
    triggerDownload(blob, filename);
    return { filename, size: blob.size };
  }));
  btnExportScalp.addEventListener('click', () => runExport('scalp_obj', () => {
    const base = (sourceMesh?.name ?? 'groom').replace(/\.[^.]+$/, '');
    const blob = exportScalpObj(currentGroom!);
    const filename = `${base}_scalp.obj`;
    triggerDownload(blob, filename);
    return { filename, size: blob.size };
  }));
  btnExportXgenGuides.addEventListener('click', () => runExport('xgen_guides', () => {
    const base = (sourceMesh?.name ?? 'groom').replace(/\.[^.]+$/, '');
    const { blob, filename } = exportXGenBundleZip(currentGroom!, base, 'XGEN_GUIDES');
    triggerDownload(blob, filename);
    return { filename, size: blob.size };
  }));
  btnExportXgenInteractive.addEventListener('click', () => runExport('xgen_interactive', () => {
    const base = (sourceMesh?.name ?? 'groom').replace(/\.[^.]+$/, '');
    const { blob, filename } = exportXGenBundleZip(currentGroom!, base, 'XGEN_INTERACTIVE');
    triggerDownload(blob, filename);
    return { filename, size: blob.size };
  }));

  window.addEventListener('unhandledrejection', (ev) => {
    const reason = ev.reason;
    const raw = reason instanceof Error ? reason.message : String(reason ?? '');
    if (!raw || /ResizeObserver|AbortError/i.test(raw)) return;
    if (/WebGPU|GPU|device lost/i.test(raw)) {
      showAppError('gpu', reason);
    } else if (/WebAssembly|WASM|SharedArrayBuffer|out of memory|OOM|RangeError/i.test(raw)) {
      showAppError('solve', reason);
    }
  });

  // Load the full P2.0 & H3.5 test-set catalog and launch the interactive Liquid-Glass Start Screen!
  try {
    const manifestUrl = new URL('./samples/manifest.json', window.location.href).href;
    const res = await fetch(manifestUrl, { cache: 'no-store' });
    if (res.ok) {
      const raw = (await res.json()) as SampleItem[];
      allSamples = raw.map((item) => ({
        ...item,
        model: item.model.startsWith('/samples/') ? `.${item.model}` : item.model,
        thumb: item.thumb.startsWith('/samples/') ? `.${item.thumb}` : item.thumb,
      }));
    }
  } catch {
    allSamples = [];
  }
  const syncSampleCountSummary = () => {
    const sumCount = document.getElementById('sum-sample-count');
    if (sumCount) {
      sumCount.textContent = getLang() === 'en' ? `${allSamples.length} samples` : `${allSamples.length} 案例`;
    }
  };
  syncSampleCountSummary();
  syncFinish();
  syncShader();
  syncXpbd();
  syncExportSummary();
  updateMeshMeta();
  updateHud();
  onLangChange(() => {
    syncPartPicker();
    syncThreadOptions();
    syncSampleCountSummary();
    syncFinish();
    syncShader();
    syncXpbd();
    syncExportSummary();
    updateMeshMeta();
    updateHud();
    if (!solving) setDockSolveLabel(null);
    if (activeWarnKind && !statusPill.classList.contains('hidden')) {
      const wk = meshWarnKey(activeWarnKind);
      if (wk) setStatus(t(wk), 'warn');
    } else if (lastActiveError && statusPill.classList.contains('error') && !statusPill.classList.contains('hidden')) {
      setStatus(formatAppError(lastActiveError.kind, lastActiveError.raw, lastActiveError.opts), true);
    }
    renderSampleGrid();
  });
  renderSampleGrid();
  landing.setSamples(allSamples);
}

bootstrap();
