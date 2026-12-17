import type { GpuPrepacked, GroomWithPreview, SolverMeshPayload, SolverHeadPayload, PreviewBudget, SolveParams } from './types';

type WasmPtr = number | bigint;

type SourceArgs = [
  vCount: number, tCount: number, pPos: WasmPtr, pIdx: WasmPtr, pUv: WasmPtr,
  pCol: WasmPtr, colorDomain: number,
  bTexW: number, bTexH: number, pBTex: WasmPtr,
  nTexW: number, nTexH: number, pNTex: WasmPtr,
  baseR: number, baseG: number, baseB: number,
];

interface MtgWasmModule {
  HEAPU8: Uint8Array;
  HEAP32: Int32Array;
  HEAPU32: Uint32Array;
  HEAPF32: Float32Array;
  _mtg_wasm_alloc(bytes: number): WasmPtr;
  _mtg_wasm_free_buf(ptr: WasmPtr): void;
  _mtg_wasm_last_error(): WasmPtr;
  _mtg_wasm_solve_out_of_memory?(): number;
  _mtg_wasm_abi_version(): number;
  _mtg_wasm_solve_facial?(
    ...args: [...SourceArgs,
      baseVertices: number, baseTriangles: number, basePos: WasmPtr, baseIdx: WasmPtr, baseUv: WasmPtr,
      colliderVertices: number, colliderTriangles: number, colliderPos: WasmPtr, colliderIdx: WasmPtr,
      preset: number, flags: number, guides: number, renders: number, points: number, seed: number,
      forward: number, up: number, autoScale: number, threads: number,
      length: number, density: number, width: number, launch: number, clump: number, frizz: number,
      curl: number, feather: number, setback: number, scale: number]
  ): WasmPtr;
  _mtg_wasm_solve(
    ...args: [...SourceArgs,
      hVCount: number, hTCount: number, pHPos: WasmPtr, pHIdx: WasmPtr,
      frontAxis: number, partingMode: number, seed: number,
      strandCount: number, pointsPerCurve: number, flowPrecision: number, threadCount: number,
      rootRadMm: number, tipRadMm: number, volumeLoft: number, headClearanceMm: number]
  ): WasmPtr;
  _mtg_wasm_pack_gpu(s: WasmPtr, tipRadiusMm: number, maxLosslessPts: number, worldUnitsPerMeter: number, headRadius: number): void;
  _mtg_wasm_pack_gpu_budgeted?(s: WasmPtr, tipRadiusMm: number, maxPoints: number, maxPackedBytes: number,
    worldUnitsPerMeter: number, headRadius: number): number;
  _mtg_wasm_destroy(s: WasmPtr): void;
  _mtg_wasm_curve_count(s: WasmPtr): number;
  _mtg_wasm_guide_count(s: WasmPtr): number;
  _mtg_wasm_render_count(s: WasmPtr): number;
  _mtg_wasm_scalp_vertex_count(s: WasmPtr): number;
  _mtg_wasm_scalp_triangle_count(s: WasmPtr): number;
  _mtg_wasm_stats_json_ptr(s: WasmPtr): WasmPtr;
  _mtg_wasm_stats_json_len(s: WasmPtr): number;
  _mtg_wasm_frame_front_axis(s: WasmPtr): number;
  _mtg_wasm_frame_origin_x(s: WasmPtr): number;
  _mtg_wasm_frame_origin_y(s: WasmPtr): number;
  _mtg_wasm_frame_origin_z(s: WasmPtr): number;
  _mtg_wasm_frame_scale(s: WasmPtr): number;
  _mtg_wasm_elapsed_ms(s: WasmPtr): number;
  _mtg_wasm_curve_offsets(s: WasmPtr): WasmPtr;
  _mtg_wasm_curve_root_uv(s: WasmPtr): WasmPtr;
  _mtg_wasm_curve_lock_id(s: WasmPtr): WasmPtr;
  _mtg_wasm_point_positions_xyz(s: WasmPtr): WasmPtr;
  _mtg_wasm_point_radius(s: WasmPtr): WasmPtr;
  _mtg_wasm_point_source_color_rgba(s: WasmPtr): WasmPtr;
  _mtg_wasm_scalp_positions_xyz(s: WasmPtr): WasmPtr;
  _mtg_wasm_scalp_triangle_indices(s: WasmPtr): WasmPtr;
  _mtg_wasm_scalp_vertex_uv(s: WasmPtr): WasmPtr;
  // C++ pre-packed GPU viewport getters
  _mtg_wasm_gpu_point_count(s: WasmPtr): number;
  _mtg_wasm_gpu_curve_count(s: WasmPtr): number;
  _mtg_wasm_gpu_strip_index_count(s: WasmPtr): number;
  _mtg_wasm_gpu_guide_line_floats(s: WasmPtr): number;
  _mtg_wasm_gpu_parent_pts(s: WasmPtr): WasmPtr;
  _mtg_wasm_gpu_shade_pts(s: WasmPtr): WasmPtr;
  _mtg_wasm_gpu_links(s: WasmPtr): WasmPtr;
  _mtg_wasm_gpu_curves_meta(s: WasmPtr): WasmPtr;
  _mtg_wasm_gpu_strip_indices(s: WasmPtr): WasmPtr;
  _mtg_wasm_gpu_density_counts(s: WasmPtr): WasmPtr;
  _mtg_wasm_gpu_guide_lines(s: WasmPtr): WasmPtr;
  _mtg_wasm_gpu_xpbd_guide_count(s: WasmPtr): number;
  _mtg_wasm_gpu_xpbd_guides(s: WasmPtr): WasmPtr;
  _mtg_wasm_gpu_physics_layout?(): number;
  _mtg_wasm_gpu_xpbd_skin_binds(s: WasmPtr): WasmPtr;
  _mtg_wasm_gpu_ref_r(s: WasmPtr): number;
  _mtg_wasm_gpu_ref_g(s: WasmPtr): number;
  _mtg_wasm_gpu_ref_b(s: WasmPtr): number;
  _mtg_wasm_gpu_tip_radius_world(s: WasmPtr): number;
}

const WASM_BUILD_TAG = 'facial_v1_20261216';
const DEFAULT_PREVIEW_BUDGET: PreviewBudget = { maxPoints: 1_800_000, maxPackedBytes: 384 * 1024 * 1024 };
interface WasmAsset {
  readonly file: string;
  readonly pointerKind: 'number' | 'bigint';
  readonly is64: boolean;
}
const WASM64_ASSET: WasmAsset = { file: 'mesh_to_groom_64.js', pointerKind: 'bigint', is64: true };
const WASM32_ASSET: WasmAsset = { file: 'mesh_to_groom.js', pointerKind: 'number', is64: false };
const nativeImport = new Function('u', 'return import(u)') as (
  u: string,
) => Promise<{ default: (opts: Record<string, unknown>) => Promise<MtgWasmModule> }>;

let modulePromise: Promise<MtgWasmModule> | null = null;
let activeWasmMode: 'wasm64' | 'wasm32' = 'wasm32';

function detectMemory64Shared(): boolean {
  try {
    new WebAssembly.Memory({
      initial: 1n,
      maximum: 2n,
      address: 'i64',
      shared: true,
    } as unknown as WebAssembly.MemoryDescriptor);
    return true;
  } catch {
    return false;
  }
}

async function loadWasmAsset(asset: WasmAsset, wasmBaseUrl: string, id: number): Promise<MtgWasmModule> {
  const jsUrl = new URL(`${asset.file}?v=${WASM_BUILD_TAG}`, wasmBaseUrl).href;
  self.postMessage({
    id,
    type: 'progress',
    stage: 'wasm_init',
    percent: 12,
    is64: asset.is64,
    message: asset.is64 ? '初始化 64 位多线程线程池与内存 (16GB)...' : '初始化多线程线程池与内存...',
  });
  let timer: ReturnType<typeof setTimeout> | undefined;
  const initPromise = nativeImport(jsUrl).then((m) =>
    m.default({
      mainScriptUrlOrBlob: jsUrl,
      locateFile: (file: string) =>
        new URL(`${file}?v=${WASM_BUILD_TAG}`, wasmBaseUrl).href,
    }),
  ).then((mod) => {
    if (typeof mod._mtg_wasm_last_error() !== asset.pointerKind) {
      throw new Error(`WASM pointer ABI mismatch for ${asset.file} (expected ${asset.pointerKind}).`);
    }
    return mod;
  });
  const timeoutPromise = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      reject(
        new Error(
          'WASM 多线程引擎初始化超时（请尝试关闭重复打开的同源标签页后刷新重试）。',
        ),
      );
    }, 25000);
  });
  try {
    return await Promise.race([initPromise, timeoutPromise]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}

async function getModule(wasmBaseUrl: string, id: number): Promise<MtgWasmModule> {
  if (!self.crossOriginIsolated || typeof SharedArrayBuffer === 'undefined') {
    throw new Error(
      `SharedArrayBuffer isolation unavailable (origin=${self.location.origin}, isolated=${String(self.crossOriginIsolated)})`,
    );
  }
  if (!modulePromise) {
    modulePromise = (async () => {
      if (detectMemory64Shared()) {
        try {
          const mod64 = await loadWasmAsset(WASM64_ASSET, wasmBaseUrl, id);
          activeWasmMode = 'wasm64';
          console.info(`[AnyHair WASM] Loaded WASM64 (16GB Memory64, tag=${WASM_BUILD_TAG})`);
          return mod64;
        } catch (err) {
          console.warn('[AnyHair WASM] WASM64 initialization failed, falling back to WASM32:', err);
        }
      }
      const mod32 = await loadWasmAsset(WASM32_ASSET, wasmBaseUrl, id);
      activeWasmMode = 'wasm32';
      console.info(`[AnyHair WASM] Loaded WASM32 (4GB, tag=${WASM_BUILD_TAG})`);
      return mod32;
    })().catch((err) => {
      modulePromise = null;
      throw err;
    });
  }
  return modulePromise;
}

class WasmAllocationError extends Error {
  readonly code = 'WASM_OUT_OF_MEMORY';

  constructor(message: string, readonly bytes?: number) {
    super(message);
  }
}

function byteOffset(ptr: WasmPtr): number {
  // Raw wasm32 exports return signed i32 values. Normalize that ABI without
  // truncating a wide pointer or silently rounding a bigint address.
  const offset = typeof ptr === 'number' && Number.isInteger(ptr) && ptr < 0 && ptr >= -0x80000000
    ? ptr + 0x100000000 : Number(ptr);
  if (!Number.isSafeInteger(offset) || offset <= 0) {
    throw new RangeError(`Invalid WASM address: ${ptr}`);
  }
  return offset;
}

function heapIndex(heap: ArrayBufferView, ptr: WasmPtr, start: number, count: number, width: number): number {
  const offset = byteOffset(ptr);
  const first = offset / width + start;
  const end = first + count;
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(count) || start < 0 || count < 0 ||
      offset % width !== 0 || !Number.isSafeInteger(end) || end > heap.byteLength / width) {
    throw new RangeError(`WASM memory range out of bounds (${ptr}, ${start}, ${count}, ${width})`);
  }
  return first;
}

function allocAndCopy(mod: MtgWasmModule, arr: Float32Array | Int32Array | Uint8Array | null,
  allocs: WasmPtr[], nullPtr: WasmPtr): WasmPtr {
  if (!arr?.length) return nullPtr;
  const bytes = arr.byteLength;
  if (bytes > 0xffffffff) throw new WasmAllocationError(`WASM input exceeds the allocation ABI (${bytes} bytes).`, bytes);
  const ptr = mod._mtg_wasm_alloc(bytes);
  if (ptr === 0 || ptr === 0n) throw new WasmAllocationError(`WASM could not allocate ${bytes} bytes for solver input.`, bytes);
  allocs.push(ptr);
  // malloc may grow memory and replace the HEAP views. Read the current view after the call.
  const heap = mod.HEAPU8;
  heap.set(new Uint8Array(arr.buffer, arr.byteOffset, bytes), heapIndex(heap, ptr, 0, bytes, 1));
  return ptr;
}

type WordArray = Float32Array | Int32Array | Uint32Array;

function sliceWords<T extends WordArray>(heap: T, ptr: WasmPtr, start: number, count: number): T {
  if (count === 0) return heap.slice(0, 0) as T;
  const first = heapIndex(heap, ptr, start, count, 4);
  return heap.slice(first, first + count) as T;
}

const decoder = new TextDecoder();
function readWasmString(mod: MtgWasmModule, ptr: WasmPtr, length?: number): string {
  if (ptr === 0 || ptr === 0n) return '';
  const heap = mod.HEAPU8;
  const first = heapIndex(heap, ptr, 0, length ?? 1, 1);
  const bytes = heap.subarray(first, length === undefined ? first + 16384 : first + length);
  const nul = bytes.indexOf(0);
  return decoder.decode(bytes.slice(0, nul < 0 ? bytes.length : nul));
}

function packPreview(mod: MtgWasmModule, session: WasmPtr, params: SolveParams, budget: PreviewBudget,
  rawPoints: number, worldUnitsPerMeter: number, headRadius: number): void {
  const { maxPoints, maxPackedBytes } = budget;
  if (![maxPoints, maxPackedBytes].every((n) => Number.isInteger(n) && n >= 0 && n <= 0xffffffff)) {
    throw new RangeError('Invalid WASM preview budget.');
  }
  if (mod._mtg_wasm_pack_gpu_budgeted) {
    const status = mod._mtg_wasm_pack_gpu_budgeted(session, params.tipRadiusMm, maxPoints, maxPackedBytes,
      worldUnitsPerMeter, headRadius);
    if (status === 1) throw new WasmAllocationError('WASM ran out of memory while packing the preview.');
    if (status !== 0) throw new Error('WASM preview budget is too small to pack the groom.');
  } else {
    // Older wasm32 builds are safe when the raw groom and worst-case aux data already fit.
    const maxAuxBytes = 101 * 4 + 1800 * 16 * 32 + 1600 * 46 * 24;
    if (rawPoints > maxPoints || rawPoints * 192 + maxAuxBytes > maxPackedBytes) {
      throw new Error('This preview exceeds the legacy WASM budget. Rebuild the module with python build_wasm.py.');
    }
    mod._mtg_wasm_pack_gpu(session, params.tipRadiusMm, maxPoints, worldUnitsPerMeter, headRadius);
  }
}

export interface WorkerRequest {
  id: number;
  mesh: SolverMeshPayload;
  headMesh: SolverHeadPayload | null;
  baseMesh?: SolverHeadPayload & { triangleUv: Float32Array | null };
  params: SolveParams;
  wasmBaseUrl: string;
  previewBudget?: PreviewBudget;
}

self.postMessage({ type: 'boot', tag: WASM_BUILD_TAG });
self.onmessage = async (ev: MessageEvent<WorkerRequest>) => {
  const { id, mesh, headMesh, baseMesh, params, wasmBaseUrl, previewBudget = DEFAULT_PREVIEW_BUDGET } = ev.data;
  try {
    self.postMessage({ id, type: 'progress', stage: 'init', percent: 4, message: '加载多线程 WASM 解算引擎...' });
    const mod = await getModule(wasmBaseUrl, id);
    const facial = params.facial;
    if (facial && typeof mod._mtg_wasm_solve_facial !== 'function') {
      throw new Error('Facial solver unavailable in this WASM bundle. Rebuild with python build_wasm.py and refresh.');
    }
    if (mod._mtg_wasm_gpu_physics_layout?.() !== 1) {
      throw new Error('WebGPU groom packing mismatch. Rebuild the WASM module with python build_wasm.py.');
    }

    // Dynamically adapt thread count to host CPU cores & chosen power mode (capped safely to PTHREAD_POOL_SIZE=32)
    const hw = typeof navigator !== 'undefined' && navigator.hardwareConcurrency ? navigator.hardwareConcurrency : 4;
    let threadCount = 1;
    if (self.crossOriginIsolated && params.threadMode !== 'single') {
      if (params.threadMode === 'max') {
        threadCount = Math.max(1, Math.min(hw, 32));
      } else if (params.threadMode === 'half') {
        threadCount = Math.max(1, Math.min(16, Math.floor(hw / 2)));
      } else {
        // Empirical sweet spot: full cores up to 24T (avoids 32T SMT sync contention)
        threadCount = Math.max(1, Math.min(hw, 24));
      }
    }

    self.postMessage({
      id,
      type: 'progress',
      stage: 'solving',
      percent: 16,
      threadCount,
      strandCount: params.strandCount,
      triangleCount: mesh.triangleCount,
      message: `正在并行求解 ${params.strandCount.toLocaleString()} 根立体发丝 (${threadCount} / ${hw} 线程)...`,
    });

    const allocs: WasmPtr[] = [];
    const nullPtr = typeof mod._mtg_wasm_last_error() === 'bigint' ? 0n : 0;
    let session: WasmPtr = nullPtr;
    try {
      const pPos = allocAndCopy(mod, mesh.positions, allocs, nullPtr);
      const pIdx = allocAndCopy(mod, mesh.indices, allocs, nullPtr);
      const pUv = allocAndCopy(mod, mesh.triangleUv, allocs, nullPtr);
      const pCol = allocAndCopy(mod, mesh.vertexColors, allocs, nullPtr);
      const pBTex = allocAndCopy(mod, mesh.baseColorTex?.rgba8 ?? null, allocs, nullPtr);
      const pNTex = allocAndCopy(mod, mesh.normalTex?.rgba8 ?? null, allocs, nullPtr);
      const pHPos = allocAndCopy(mod, headMesh?.positions ?? null, allocs, nullPtr);
      const pHIdx = allocAndCopy(mod, headMesh?.indices ?? null, allocs, nullPtr);

      const source: SourceArgs = [
        mesh.vertexCount,
        mesh.triangleCount,
        pPos,
        pIdx,
        pUv,
        pCol,
        mesh.vertexColors ? 1 : 0,
        mesh.baseColorTex?.width ?? 0,
        mesh.baseColorTex?.height ?? 0,
        pBTex,
        mesh.normalTex?.width ?? 0,
        mesh.normalTex?.height ?? 0,
        pNTex,
        mesh.baseColorLinear[0],
        mesh.baseColorLinear[1],
        mesh.baseColorLinear[2],
      ];
      const collision = [headMesh?.vertexCount ?? 0, headMesh?.triangleCount ?? 0, pHPos, pHIdx] as const;
      if (facial) {
        const basePos = allocAndCopy(mod, baseMesh?.positions ?? null, allocs, nullPtr);
        const baseIdx = allocAndCopy(mod, baseMesh?.indices ?? null, allocs, nullPtr);
        const baseUv = allocAndCopy(mod, baseMesh?.triangleUv ?? null, allocs, nullPtr);
        session = mod._mtg_wasm_solve_facial!(
          ...source, baseMesh?.vertexCount ?? 0, baseMesh?.triangleCount ?? 0, basePos, baseIdx, baseUv,
          ...collision, facial.preset, facial.flags, facial.guideCount, params.strandCount,
          params.pointsPerCurve, params.seed, params.frontAxis, facial.upAxis,
          Number(facial.autoScaleNormalize), threadCount, facial.lengthScale, facial.densityScale,
          facial.widthScale, facial.launchAngleDeg, facial.clumpStrength, facial.frizzStrength,
          facial.curlStrength, facial.edgeFeather, facial.mouthSetback, facial.manualScaleMult,
        );
      } else {
        session = mod._mtg_wasm_solve(
          ...source, ...collision, params.frontAxis, params.partingMode, params.seed,
          params.strandCount, params.pointsPerCurve, params.flowPrecision, threadCount,
          params.rootRadiusMm, params.tipRadiusMm, params.volumeLoft, params.headClearanceMm,
        );
      }

      for (const ptr of allocs) mod._mtg_wasm_free_buf(ptr);
      allocs.length = 0;

      if (!session) {
        if (mod._mtg_wasm_solve_out_of_memory?.()) throw new WasmAllocationError('WASM ran out of memory while solving the groom.');
        const err = readWasmString(mod, mod._mtg_wasm_last_error()) || 'WASM solve failed';
        throw new Error(err);
      }

      const stats = JSON.parse(readWasmString(mod,
        mod._mtg_wasm_stats_json_ptr(session),
        mod._mtg_wasm_stats_json_len(session),
      )) as Record<string, unknown>;
      stats.wasm_mode = activeWasmMode;
      // The legacy frame cannot encode ±Z; the facial diagnostics can. Its canonical unit is 1 mm.
      const frontAxis = facial && typeof stats.forward_axis === 'number'
        ? stats.forward_axis : mod._mtg_wasm_frame_front_axis(session);
      const fittedCenter = stats.cranial_center_world;
      const headCenter: [number, number, number] = Array.isArray(fittedCenter) &&
          fittedCenter.length === 3 && fittedCenter.every(Number.isFinite)
        ? [fittedCenter[0], fittedCenter[1], fittedCenter[2]]
        : [mod._mtg_wasm_frame_origin_x(session), mod._mtg_wasm_frame_origin_y(session), mod._mtg_wasm_frame_origin_z(session)];
      const frameScale = mod._mtg_wasm_frame_scale(session);
      // Facial packing uses a characteristic strand length for adaptive spline
      // subdivision, not a fitted skull. Rendering uses the actual packed bounds.
      const mm = facial ? stats.world_units_per_mm ?? frameScale : stats.groom_mm_world;
      const medianMm = stats.strand_length_mm_p50;
      const headRadius = facial
        ? frameScale * (typeof medianMm === 'number' && medianMm > 0 ? medianMm : 1)
        : typeof stats.skull_radius_world === 'number' && stats.skull_radius_world > 0
          ? stats.skull_radius_world : 0.095 * frameScale;
      const worldUnitsPerMeter = typeof mm === 'number' && Number.isFinite(mm) && mm > 0 ? 1000 * mm : 1;

      const totalCurves = mod._mtg_wasm_curve_count(session);
      const guideCount = mod._mtg_wasm_guide_count(session);
      const renderCount = mod._mtg_wasm_render_count(session);
      const rawOffsets = sliceWords(mod.HEAP32, mod._mtg_wasm_curve_offsets(session), 0, totalCurves + 1);

      const guidePtStart = rawOffsets[0];
      const guidePtStop = rawOffsets[guideCount];
      const guidePointCount = guidePtStop - guidePtStart;

      const renderPtStart = rawOffsets[guideCount];
      const renderPtStop = rawOffsets[totalCurves];
      const renderPointCount = renderPtStop - renderPtStart;

      self.postMessage({ id, type: 'progress', stage: 'pack_gpu', percent: 90, message: '打包 WebGPU 缓冲区...' });
      packPreview(mod, session, params, previewBudget, renderPointCount, worldUnitsPerMeter, headRadius);

      const gpuPtCount = mod._mtg_wasm_gpu_point_count(session);
      const gpuCurveCount = mod._mtg_wasm_gpu_curve_count(session);
      const stripIndexCount = mod._mtg_wasm_gpu_strip_index_count(session);
      const guideLineFloats = mod._mtg_wasm_gpu_guide_line_floats(session);
      const xpbdGuideCount = mod._mtg_wasm_gpu_xpbd_guide_count(session);

      const packedBytes = gpuPtCount * 160 + gpuCurveCount * 16 + stripIndexCount * 4 +
        101 * 4 + guideLineFloats * 4 + xpbdGuideCount * 16 * 32;
      if (gpuPtCount > previewBudget.maxPoints || packedBytes > previewBudget.maxPackedBytes) {
        throw new Error('WASM returned a preview that exceeds the requested budget.');
      }

      const gpu: GpuPrepacked = {
        pointCount: gpuPtCount,
        curveCount: gpuCurveCount,
        stripIndexCount,
        parentPts: sliceWords(mod.HEAPF32, mod._mtg_wasm_gpu_parent_pts(session), 0, gpuPtCount * 16),
        shadePts: sliceWords(mod.HEAPF32, mod._mtg_wasm_gpu_shade_pts(session), 0, gpuPtCount * 12),
        links: sliceWords(mod.HEAPU32, mod._mtg_wasm_gpu_links(session), 0, gpuPtCount * 4),
        curvesMeta: sliceWords(mod.HEAPF32, mod._mtg_wasm_gpu_curves_meta(session), 0, gpuCurveCount * 4),
        stripIndices: sliceWords(mod.HEAPU32, mod._mtg_wasm_gpu_strip_indices(session), 0, stripIndexCount),
        densityIndexCounts: sliceWords(mod.HEAPU32, mod._mtg_wasm_gpu_density_counts(session), 0, 101),
        guideLines: sliceWords(mod.HEAPF32, mod._mtg_wasm_gpu_guide_lines(session), 0, guideLineFloats),
        xpbdGuideCount,
        xpbdGuides: sliceWords(mod.HEAPF32, mod._mtg_wasm_gpu_xpbd_guides(session), 0, xpbdGuideCount * 16 * 8),
        xpbdSkinBinds: sliceWords(mod.HEAPF32, mod._mtg_wasm_gpu_xpbd_skin_binds(session), 0, gpuPtCount * 8),
      };

      const guideOffsets = new Int32Array(guideCount + 1);
      for (let i = 0; i <= guideCount; i++) guideOffsets[i] = rawOffsets[i] - guidePtStart;

      const renderOffsets = new Int32Array(renderCount + 1);
      for (let i = 0; i <= renderCount; i++) renderOffsets[i] = rawOffsets[guideCount + i] - renderPtStart;

      const pPosOut = mod._mtg_wasm_point_positions_xyz(session);
      const pRadOut = mod._mtg_wasm_point_radius(session);
      const pColOut = mod._mtg_wasm_point_source_color_rgba(session);

      // Copy ONLY the minimal lossless export arrays (skipping 11 Finish-only arrays already packed into gpu!)
      const renderPositions = sliceWords(mod.HEAPF32, pPosOut, renderPtStart * 3, renderPointCount * 3);
      const renderRadius = sliceWords(mod.HEAPF32, pRadOut, renderPtStart, renderPointCount);
      const renderColor = sliceWords(mod.HEAPF32, pColOut, renderPtStart * 4, renderPointCount * 4);
      const renderRootUv = sliceWords(mod.HEAPF32, mod._mtg_wasm_curve_root_uv(session), guideCount * 2, renderCount * 2);
      const renderLockId = sliceWords(mod.HEAP32, mod._mtg_wasm_curve_lock_id(session), guideCount, renderCount);

      const guidePositions = sliceWords(mod.HEAPF32, pPosOut, guidePtStart * 3, guidePointCount * 3);
      const guideRadius = sliceWords(mod.HEAPF32, pRadOut, guidePtStart, guidePointCount);
      const guideColor = sliceWords(mod.HEAPF32, pColOut, guidePtStart * 4, guidePointCount * 4);
      const guideRootUv = sliceWords(mod.HEAPF32, mod._mtg_wasm_curve_root_uv(session), 0, guideCount * 2);
      const guideLockId = sliceWords(mod.HEAP32, mod._mtg_wasm_curve_lock_id(session), 0, guideCount);

      const scalpVertexCount = mod._mtg_wasm_scalp_vertex_count(session);
      const scalpTriangleCount = mod._mtg_wasm_scalp_triangle_count(session);
      const scalpPositions = sliceWords(mod.HEAPF32, mod._mtg_wasm_scalp_positions_xyz(session), 0, scalpVertexCount * 3);
      const scalpIndices = sliceWords(mod.HEAP32, mod._mtg_wasm_scalp_triangle_indices(session), 0, scalpTriangleCount * 3);
      const scalpUv = sliceWords(mod.HEAPF32, mod._mtg_wasm_scalp_vertex_uv(session), 0, scalpVertexCount * 2);

      const elapsedMs = mod._mtg_wasm_elapsed_ms(session);
      const referenceColor: [number, number, number] = [
        mod._mtg_wasm_gpu_ref_r(session),
        mod._mtg_wasm_gpu_ref_g(session),
        mod._mtg_wasm_gpu_ref_b(session),
      ];
      const tipRadiusWorld = mod._mtg_wasm_gpu_tip_radius_world(session);

      mod._mtg_wasm_destroy(session);
      session = nullPtr;

      const groom: GroomWithPreview = {
        facial: Boolean(facial),
        guideCount,
        renderCount,
        gpu,
        renderOffsets,
        renderPointCount,
        renderPositions,
        renderRadius,
        renderColor,
        renderRootUv,
        renderLockId,
        guideOffsets,
        guidePointCount,
        guidePositions,
        guideRadius,
        guideColor,
        guideRootUv,
        guideLockId,
        scalpVertexCount,
        scalpTriangleCount,
        scalpPositions,
        scalpIndices,
        scalpUv,
        frontAxis,
        headCenter,
        headRadius,
        frameScale,
        referenceColor,
        tipRadiusWorld,
        elapsedMs,
        threadsUsed: threadCount,
        stats,
      };

      const transfer: Transferable[] = [
        gpu.parentPts.buffer,
        gpu.shadePts.buffer,
        gpu.links.buffer,
        gpu.curvesMeta.buffer,
        gpu.stripIndices.buffer,
        gpu.densityIndexCounts.buffer,
        gpu.guideLines.buffer,
        gpu.xpbdGuides.buffer,
        gpu.xpbdSkinBinds.buffer,
        renderOffsets.buffer,
        renderPositions.buffer,
        renderRadius.buffer,
        renderColor.buffer,
        renderRootUv.buffer,
        renderLockId.buffer,
        guideOffsets.buffer,
        guidePositions.buffer,
        guideRadius.buffer,
        guideColor.buffer,
        guideRootUv.buffer,
        guideLockId.buffer,
        scalpPositions.buffer,
        scalpIndices.buffer,
        scalpUv.buffer,
      ];

      self.postMessage({ id, type: 'progress', stage: 'transfer', percent: 98, message: '正在上传 WebGPU 缓冲区...' });
      self.postMessage({ id, type: 'done', groom }, transfer);
    } finally {
      for (const ptr of allocs) mod._mtg_wasm_free_buf(ptr);
      if (session) mod._mtg_wasm_destroy(session);
    }
  } catch (err) {
    self.postMessage({
      id,
      type: 'error',
      error: err instanceof Error ? err.message : String(err),
      ...(err instanceof WasmAllocationError ? { code: err.code, bytes: err.bytes } : {}),
    });
  }
};
