export interface RuntimeLogEntry {
  ts: string;
  level: 'info' | 'warn' | 'error';
  tag: string;
  msg: string;
}

export interface GpuDeviceSnapshot {
  vendor: string;
  architecture: string;
  device: string;
  description: string;
  isFallbackAdapter: boolean;
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
  canvasSize: [number, number];
  currentFps: number;
}

const MAX_LOGS = 80;
const ringLogs: RuntimeLogEntry[] = [];
let consoleHooked = false;

function trimMsg(raw: string): string {
  return raw.replace(/\s+/g, ' ').trim().slice(0, 600);
}

export function recordLog(tag: string, msg: string, level: 'info' | 'warn' | 'error' = 'info'): void {
  ringLogs.push({
    ts: new Date().toISOString(),
    level,
    tag,
    msg: trimMsg(msg),
  });
  if (ringLogs.length > MAX_LOGS) {
    ringLogs.splice(0, ringLogs.length - MAX_LOGS);
  }
}

/** Non-invasively mirror console.warn / console.error into the in-memory ring buffer. */
export function initRuntimeDiagnostics(): void {
  if (consoleHooked) return;
  consoleHooked = true;

  const formatArgs = (args: unknown[]): string =>
    args
      .map((a) => {
        if (a instanceof Error) return a.stack || a.message;
        if (typeof a === 'string') return a;
        try {
          return JSON.stringify(a);
        } catch {
          return String(a);
        }
      })
      .join(' ');

  const origWarn = console.warn.bind(console);
  console.warn = (...args: unknown[]) => {
    recordLog('console', formatArgs(args), 'warn');
    origWarn(...args);
  };

  const origError = console.error.bind(console);
  console.error = (...args: unknown[]) => {
    recordLog('console', formatArgs(args), 'error');
    origError(...args);
  };

  window.addEventListener('error', (ev) => {
    recordLog('window.error', `${ev.message} (${ev.filename || 'unknown'}:${ev.lineno || 0})`, 'error');
  });

  recordLog('boot', `AnyHair WebGPU Studio initialized (${window.innerWidth}x${window.innerHeight}, dpr=${window.devicePixelRatio || 1})`);
}

export function getRecentLogs(): RuntimeLogEntry[] {
  return ringLogs.slice();
}

export function collectDeviceInfo(gpu?: GpuDeviceSnapshot | null): Record<string, unknown> {
  const nav = navigator as Navigator & {
    deviceMemory?: number;
    userAgentData?: { platform?: string; mobile?: boolean; brands?: Array<{ brand: string; version: string }> };
  };
  return {
    userAgent: nav.userAgent,
    platform: nav.userAgentData?.platform || nav.platform || '',
    mobile: Boolean(nav.userAgentData?.mobile),
    brands: nav.userAgentData?.brands || null,
    language: nav.language,
    hardwareConcurrency: nav.hardwareConcurrency || null,
    deviceMemoryGB: nav.deviceMemory ?? null,
    screen: `${window.screen?.width ?? 0}x${window.screen?.height ?? 0}`,
    viewport: `${window.innerWidth}x${window.innerHeight}`,
    dpr: window.devicePixelRatio || 1,
    crossOriginIsolated: Boolean(self.crossOriginIsolated),
    hasSharedArrayBuffer: typeof SharedArrayBuffer !== 'undefined',
    hasWebGpu: Boolean('gpu' in navigator),
    hasCompressionStream: typeof CompressionStream !== 'undefined',
    gpu: gpu ?? null,
  };
}
