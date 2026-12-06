import type { GpuPrepacked, GroomBuffers, LoadedMesh, SolveParams } from './types';

interface MtgWasmModule {
  HEAPU8: Uint8Array;
  HEAP32: Int32Array;
  HEAPU32: Uint32Array;
  HEAPF32: Float32Array;
  UTF8ToString(ptr: number, maxBytes?: number): string;
  _mtg_wasm_alloc(bytes: number): number;
  _mtg_wasm_free_buf(ptr: number): void;
  _mtg_wasm_last_error(): number;
  _mtg_wasm_abi_version(): number;
  _mtg_wasm_solve(
    vCount: number, tCount: number, pPos: number, pIdx: number, pUv: number,
    pCol: number, colorDomain: number,
    bTexW: number, bTexH: number, pBTex: number,
    nTexW: number, nTexH: number, pNTex: number,
    baseR: number, baseG: number, baseB: number,
    hVCount: number, hTCount: number, pHPos: number, pHIdx: number,
    frontAxis: number, partingMode: number, seed: number,
    strandCount: number, pointsPerCurve: number, flowPrecision: number, threadCount: number,
    rootRadMm: number, tipRadMm: number, volumeLoft: number, headClearanceMm: number,
  ): number;
  _mtg_wasm_pack_gpu(s: number, tipRadiusMm: number, maxLosslessPts: number, worldUnitsPerMeter: number, headRadius: number): void;
  _mtg_wasm_destroy(s: number): void;
  _mtg_wasm_curve_count(s: number): number;
  _mtg_wasm_guide_count(s: number): number;
  _mtg_wasm_render_count(s: number): number;
  _mtg_wasm_scalp_vertex_count(s: number): number;
  _mtg_wasm_scalp_triangle_count(s: number): number;
  _mtg_wasm_stats_json_ptr(s: number): number;
  _mtg_wasm_stats_json_len(s: number): number;
  _mtg_wasm_frame_front_axis(s: number): number;
  _mtg_wasm_frame_origin_x(s: number): number;
  _mtg_wasm_frame_origin_y(s: number): number;
  _mtg_wasm_frame_origin_z(s: number): number;
  _mtg_wasm_frame_scale(s: number): number;
  _mtg_wasm_elapsed_ms(s: number): number;
  _mtg_wasm_curve_offsets(s: number): number;
  _mtg_wasm_curve_root_uv(s: number): number;
  _mtg_wasm_curve_lock_id(s: number): number;
  _mtg_wasm_point_positions_xyz(s: number): number;
  _mtg_wasm_point_radius(s: number): number;
  _mtg_wasm_point_source_color_rgba(s: number): number;
  _mtg_wasm_scalp_positions_xyz(s: number): number;
  _mtg_wasm_scalp_triangle_indices(s: number): number;
  _mtg_wasm_scalp_vertex_uv(s: number): number;
  // C++ pre-packed GPU viewport getters
  _mtg_wasm_gpu_point_count(s: number): number;
  _mtg_wasm_gpu_curve_count(s: number): number;
  _mtg_wasm_gpu_strip_index_count(s: number): number;
  _mtg_wasm_gpu_guide_line_floats(s: number): number;
  _mtg_wasm_gpu_parent_pts(s: number): number;
  _mtg_wasm_gpu_shade_pts(s: number): number;
  _mtg_wasm_gpu_links(s: number): number;
  _mtg_wasm_gpu_curves_meta(s: number): number;
  _mtg_wasm_gpu_strip_indices(s: number): number;
  _mtg_wasm_gpu_density_counts(s: number): number;
  _mtg_wasm_gpu_guide_lines(s: number): number;
  _mtg_wasm_gpu_xpbd_guide_count(s: number): number;
  _mtg_wasm_gpu_xpbd_guides(s: number): number;
  _mtg_wasm_gpu_physics_layout?(): number;
  _mtg_wasm_gpu_xpbd_skin_binds(s: number): number;
  _mtg_wasm_gpu_ref_r(s: number): number;
  _mtg_wasm_gpu_ref_g(s: number): number;
  _mtg_wasm_gpu_ref_b(s: number): number;
  _mtg_wasm_gpu_tip_radius_world(s: number): number;
}

const WASM_BUILD_TAG = 'v461_20261202_2130';
const nativeImport = new Function('u', 'return import(u)') as (
  u: string,
) => Promise<{ default: (opts: Record<string, unknown>) => Promise<MtgWasmModule> }>;

let modulePromise: Promise<MtgWasmModule> | null = null;

async function getModule(): Promise<MtgWasmModule> {
  if (!self.crossOriginIsolated || typeof SharedArrayBuffer === 'undefined') {
    throw new Error(
      `SharedArrayBuffer isolation unavailable (origin=${self.location.origin}, isolated=${String(self.crossOriginIsolated)})`,
    );
  }
  if (!modulePromise) {
    const jsUrl = new URL(`/wasm/mesh_to_groom.js?v=${WASM_BUILD_TAG}`, self.location.origin).href;
    const initPromise = nativeImport(jsUrl).then((m) =>
      m.default({
        mainScriptUrlOrBlob: jsUrl,
        locateFile: (file: string) =>
          new URL(`/wasm/${file}?v=${WASM_BUILD_TAG}`, self.location.origin).href,
      }),
    );
    const timeoutPromise = new Promise<never>((_, reject) => {
      setTimeout(() => {
        reject(
          new Error(
            'WASM 多线程引擎初始化超时（请尝试关闭重复打开的同源标签页后刷新重试）。',
          ),
        );
      }, 25000);
    });
    modulePromise = Promise.race([initPromise, timeoutPromise]).catch((err) => {
      modulePromise = null;
      throw err;
    });
  }
  return modulePromise;
}

function allocAndCopyF32(mod: MtgWasmModule, arr: Float32Array | null, allocs: number[]): number {
  if (!arr || arr.length === 0) return 0;
  const ptr = mod._mtg_wasm_alloc(arr.byteLength);
  allocs.push(ptr);
  mod.HEAPF32.set(arr, ptr >>> 2);
  return ptr;
}

function allocAndCopyI32(mod: MtgWasmModule, arr: Int32Array | null, allocs: number[]): number {
  if (!arr || arr.length === 0) return 0;
  const ptr = mod._mtg_wasm_alloc(arr.byteLength);
  allocs.push(ptr);
  mod.HEAP32.set(arr, ptr >>> 2);
  return ptr;
}

function allocAndCopyU8(mod: MtgWasmModule, arr: Uint8Array | null, allocs: number[]): number {
  if (!arr || arr.length === 0) return 0;
  const ptr = mod._mtg_wasm_alloc(arr.byteLength);
  allocs.push(ptr);
  mod.HEAPU8.set(arr, ptr >>> 0);
  return ptr;
}

function sliceF32(mod: MtgWasmModule, ptr: number, start: number, count: number): Float32Array {
  const base = (ptr >>> 2) + start;
  return new Float32Array(mod.HEAPF32.subarray(base, base + count));
}

function sliceI32(mod: MtgWasmModule, ptr: number, start: number, count: number): Int32Array {
  const base = (ptr >>> 2) + start;
  return new Int32Array(mod.HEAP32.subarray(base, base + count));
}

function sliceU32(mod: MtgWasmModule, ptr: number, start: number, count: number): Uint32Array {
  const base = (ptr >>> 2) + start;
  return new Uint32Array(mod.HEAPU32.subarray(base, base + count));
}

export interface WorkerRequest {
  id: number;
  mesh: LoadedMesh;
  headMesh: LoadedMesh | null;
  params: SolveParams;
}

self.onmessage = async (ev: MessageEvent<WorkerRequest>) => {
  const { id, mesh, headMesh, params } = ev.data;
  try {
    self.postMessage({ id, type: 'progress', message: '加载多线程 WASM 解算引擎...' });
    const mod = await getModule();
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
      message: `正在并行求解 ${params.strandCount.toLocaleString()} 根立体发丝 (${threadCount} / ${hw} 线程)...`,
    });

    const allocs: number[] = [];
    let session = 0;
    try {
      const pPos = allocAndCopyF32(mod, mesh.positions, allocs);
      const pIdx = allocAndCopyI32(mod, mesh.indices, allocs);
      const pUv = allocAndCopyF32(mod, mesh.triangleUv, allocs);
      const pCol = allocAndCopyF32(mod, mesh.vertexColors, allocs);
      const pBTex = allocAndCopyU8(mod, mesh.baseColorTex?.rgba8 ?? null, allocs);
      const pNTex = allocAndCopyU8(mod, mesh.normalTex?.rgba8 ?? null, allocs);
      const pHPos = allocAndCopyF32(mod, headMesh?.positions ?? null, allocs);
      const pHIdx = allocAndCopyI32(mod, headMesh?.indices ?? null, allocs);

      session = mod._mtg_wasm_solve(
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
        headMesh?.vertexCount ?? 0,
        headMesh?.triangleCount ?? 0,
        pHPos,
        pHIdx,
        params.frontAxis,
        params.partingMode,
        params.seed,
        params.strandCount,
        params.pointsPerCurve,
        params.flowPrecision,
        threadCount,
        params.rootRadiusMm,
        params.tipRadiusMm,
        params.volumeLoft,
        params.headClearanceMm,
      );

      for (const ptr of allocs) mod._mtg_wasm_free_buf(ptr);
      allocs.length = 0;

      if (!session) {
        const err = mod.UTF8ToString(mod._mtg_wasm_last_error() >>> 0) || 'WASM solve failed';
        throw new Error(err);
      }

      const stats = JSON.parse(mod.UTF8ToString(
        mod._mtg_wasm_stats_json_ptr(session) >>> 0,
        mod._mtg_wasm_stats_json_len(session),
      )) as Record<string, unknown>;
      const frontAxis = mod._mtg_wasm_frame_front_axis(session);
      const fittedCenter = stats.cranial_center_world;
      const headCenter: [number, number, number] = Array.isArray(fittedCenter) &&
          fittedCenter.length === 3 && fittedCenter.every(Number.isFinite)
        ? [fittedCenter[0], fittedCenter[1], fittedCenter[2]]
        : [mod._mtg_wasm_frame_origin_x(session), mod._mtg_wasm_frame_origin_y(session), mod._mtg_wasm_frame_origin_z(session)];
      const frameScale = mod._mtg_wasm_frame_scale(session);
      const headRadius = typeof stats.skull_radius_world === 'number' && stats.skull_radius_world > 0
        ? stats.skull_radius_world : 0.095 * frameScale;
      const mm = stats.groom_mm_world;
      const worldUnitsPerMeter = typeof mm === 'number' && Number.isFinite(mm) && mm > 0 ? 1000 * mm : 1;

      // Pack indexed triangle-strip GPU buffers directly in C++20 SIMD (zero JS intermediate copies!)
      self.postMessage({ id, type: 'progress', message: 'C++ SIMD 打包 WebGPU 缓冲区...' });
      mod._mtg_wasm_pack_gpu(session, params.tipRadiusMm, params.maxLosslessPts || 1_800_000, worldUnitsPerMeter, headRadius);

      const gpuPtCount = mod._mtg_wasm_gpu_point_count(session);
      const gpuCurveCount = mod._mtg_wasm_gpu_curve_count(session);
      const stripIndexCount = mod._mtg_wasm_gpu_strip_index_count(session);
      const guideLineFloats = mod._mtg_wasm_gpu_guide_line_floats(session);
      const xpbdGuideCount = mod._mtg_wasm_gpu_xpbd_guide_count(session);

      const gpu: GpuPrepacked = {
        pointCount: gpuPtCount,
        curveCount: gpuCurveCount,
        stripIndexCount,
        parentPts: sliceF32(mod, mod._mtg_wasm_gpu_parent_pts(session), 0, gpuPtCount * 16),
        shadePts: sliceF32(mod, mod._mtg_wasm_gpu_shade_pts(session), 0, gpuPtCount * 12),
        links: sliceU32(mod, mod._mtg_wasm_gpu_links(session), 0, gpuPtCount * 4),
        curvesMeta: sliceF32(mod, mod._mtg_wasm_gpu_curves_meta(session), 0, gpuCurveCount * 4),
        stripIndices: sliceU32(mod, mod._mtg_wasm_gpu_strip_indices(session), 0, stripIndexCount),
        densityIndexCounts: sliceU32(mod, mod._mtg_wasm_gpu_density_counts(session), 0, 101),
        guideLines: sliceF32(mod, mod._mtg_wasm_gpu_guide_lines(session), 0, guideLineFloats),
        xpbdGuideCount,
        xpbdGuides: sliceF32(mod, mod._mtg_wasm_gpu_xpbd_guides(session), 0, xpbdGuideCount * 16 * 8),
        // Legacy message fields are empty. The GPU consumes one authored guide pool.
        xpbdMacroCount: 0,
        xpbdMacroGuides: new Float32Array(0),
        xpbdMacroBinds: new Float32Array(0),
        xpbdSkinBinds: sliceF32(mod, mod._mtg_wasm_gpu_xpbd_skin_binds(session), 0, gpuPtCount * 8),
      };

      const totalCurves = mod._mtg_wasm_curve_count(session);
      const guideCount = mod._mtg_wasm_guide_count(session);
      const renderCount = mod._mtg_wasm_render_count(session);
      const rawOffsets = sliceI32(mod, mod._mtg_wasm_curve_offsets(session), 0, totalCurves + 1);

      const guidePtStart = rawOffsets[0];
      const guidePtStop = rawOffsets[guideCount];
      const guidePointCount = guidePtStop - guidePtStart;

      const renderPtStart = rawOffsets[guideCount];
      const renderPtStop = rawOffsets[totalCurves];
      const renderPointCount = renderPtStop - renderPtStart;

      const guideOffsets = new Int32Array(guideCount + 1);
      for (let i = 0; i <= guideCount; i++) guideOffsets[i] = rawOffsets[i] - guidePtStart;

      const renderOffsets = new Int32Array(renderCount + 1);
      for (let i = 0; i <= renderCount; i++) renderOffsets[i] = rawOffsets[guideCount + i] - renderPtStart;

      const pPosOut = mod._mtg_wasm_point_positions_xyz(session);
      const pRadOut = mod._mtg_wasm_point_radius(session);
      const pColOut = mod._mtg_wasm_point_source_color_rgba(session);

      // Copy ONLY the minimal lossless export arrays (skipping 11 Finish-only arrays already packed into gpu!)
      const renderPositions = sliceF32(mod, pPosOut, renderPtStart * 3, renderPointCount * 3);
      const renderRadius = sliceF32(mod, pRadOut, renderPtStart, renderPointCount);
      const renderColor = sliceF32(mod, pColOut, renderPtStart * 4, renderPointCount * 4);
      const renderRootUv = sliceF32(mod, mod._mtg_wasm_curve_root_uv(session), guideCount * 2, renderCount * 2);
      const renderLockId = sliceI32(mod, mod._mtg_wasm_curve_lock_id(session), guideCount, renderCount);

      const guidePositions = sliceF32(mod, pPosOut, guidePtStart * 3, guidePointCount * 3);
      const guideRadius = sliceF32(mod, pRadOut, guidePtStart, guidePointCount);
      const guideColor = sliceF32(mod, pColOut, guidePtStart * 4, guidePointCount * 4);
      const guideRootUv = sliceF32(mod, mod._mtg_wasm_curve_root_uv(session), 0, guideCount * 2);
      const guideLockId = sliceI32(mod, mod._mtg_wasm_curve_lock_id(session), 0, guideCount);

      const scalpVertexCount = mod._mtg_wasm_scalp_vertex_count(session);
      const scalpTriangleCount = mod._mtg_wasm_scalp_triangle_count(session);
      const scalpPositions = sliceF32(mod, mod._mtg_wasm_scalp_positions_xyz(session), 0, scalpVertexCount * 3);
      const scalpIndices = sliceI32(mod, mod._mtg_wasm_scalp_triangle_indices(session), 0, scalpTriangleCount * 3);
      const scalpUv = sliceF32(mod, mod._mtg_wasm_scalp_vertex_uv(session), 0, scalpVertexCount * 2);

      const elapsedMs = mod._mtg_wasm_elapsed_ms(session);
      const referenceColor: [number, number, number] = [
        mod._mtg_wasm_gpu_ref_r(session),
        mod._mtg_wasm_gpu_ref_g(session),
        mod._mtg_wasm_gpu_ref_b(session),
      ];
      const tipRadiusWorld = mod._mtg_wasm_gpu_tip_radius_world(session);

      mod._mtg_wasm_destroy(session);
      session = 0;

      const groom: GroomBuffers = {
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
    });
  }
};
