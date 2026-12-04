const WASM_BUILD_TAG = 'v474_20261204_1910';

let modulePromise = null;
let useWasm64 = false;

function detectMemory64Shared() {
  try {
    new WebAssembly.Memory({ initial: 1n, maximum: 2n, index: 'i64', shared: true });
    return true;
  } catch {
    return false;
  }
}

function nullPtr() {
  return useWasm64 ? 0n : 0;
}

function ptrByte(ptr) {
  return typeof ptr === 'bigint' ? Number(ptr) : (ptr >>> 0);
}

function ptrWord(ptr) {
  return Math.floor(ptrByte(ptr) / 4);
}

// Notify main thread immediately upon worker script execution
self.postMessage({ type: 'boot', tag: WASM_BUILD_TAG });

async function loadWasmScript(id, fileName) {
  const jsUrl = new URL(`./${fileName}?v=${WASM_BUILD_TAG}`, import.meta.url).href;
  const initPromise = import(jsUrl).then((m) => {
    self.postMessage({
      id,
      type: 'progress',
      stage: 'wasm_init',
      percent: 12,
      message: useWasm64 ? '初始化 64 位多线程线程池与内存 (16GB)...' : '初始化多线程线程池与内存...',
    });
    return m.default({
      mainScriptUrlOrBlob: jsUrl,
      locateFile: (file) => new URL(`./${file}?v=${WASM_BUILD_TAG}`, import.meta.url).href,
    });
  });
  const timeoutPromise = new Promise((_, reject) => {
    setTimeout(() => {
      reject(
        new Error(
          'WASM 多线程引擎初始化超时（25s）。请关闭多余的同源标签页后按 Ctrl+Shift+R 强刷重试。',
        ),
      );
    }, 25000);
  });
  return Promise.race([initPromise, timeoutPromise]);
}

async function getModule(id) {
  if (!self.crossOriginIsolated || typeof SharedArrayBuffer === 'undefined') {
    throw new Error(
      `当前页面未启用 SharedArrayBuffer 隔离环境 (origin=${self.location.origin}, isolated=${String(self.crossOriginIsolated)})，请使用 http://127.0.0.1:5173/ 或 http://localhost:5173/ 打开。`,
    );
  }
  if (!modulePromise) {
    self.postMessage({ id, type: 'progress', stage: 'wasm_load', percent: 6, message: '加载 WASM 引擎脚本...' });
    modulePromise = (async () => {
      if (detectMemory64Shared()) {
        useWasm64 = true;
        try {
          return await loadWasmScript(id, 'mesh_to_groom_64.js');
        } catch {
          useWasm64 = false;
        }
      }
      useWasm64 = false;
      return await loadWasmScript(id, 'mesh_to_groom.js');
    })().catch((err) => {
      modulePromise = null;
      throw err;
    });
  }
  return modulePromise;
}

function allocAndCopyF32(mod, arr, allocs) {
  if (!arr || arr.length === 0) return nullPtr();
  const ptr = mod._mtg_wasm_alloc(arr.byteLength);
  allocs.push(ptr);
  mod.HEAPF32.set(arr, ptrWord(ptr));
  return ptr;
}

function allocAndCopyI32(mod, arr, allocs) {
  if (!arr || arr.length === 0) return nullPtr();
  const ptr = mod._mtg_wasm_alloc(arr.byteLength);
  allocs.push(ptr);
  mod.HEAP32.set(arr, ptrWord(ptr));
  return ptr;
}

function allocAndCopyU8(mod, arr, allocs) {
  if (!arr || arr.length === 0) return nullPtr();
  const ptr = mod._mtg_wasm_alloc(arr.byteLength);
  allocs.push(ptr);
  mod.HEAPU8.set(arr, ptrByte(ptr));
  return ptr;
}

function sliceF32(mod, ptr, start, count) {
  const base = ptrWord(ptr) + start;
  return new Float32Array(mod.HEAPF32.subarray(base, base + count));
}

function sliceI32(mod, ptr, start, count) {
  const base = ptrWord(ptr) + start;
  return new Int32Array(mod.HEAP32.subarray(base, base + count));
}

function sliceU32(mod, ptr, start, count) {
  const base = ptrWord(ptr) + start;
  return new Uint32Array(mod.HEAPU32.subarray(base, base + count));
}

self.onmessage = async (ev) => {
  const payload = ev.data;
  if (!payload || payload.type === 'ping') {
    self.postMessage({ type: 'pong', tag: WASM_BUILD_TAG });
    return;
  }
  const { id, mesh, headMesh, params } = payload;
  try {
    self.postMessage({ id, type: 'progress', stage: 'init', percent: 4, message: '加载多线程 WASM 解算引擎...' });
    const mod = await getModule(id);
    if (mod._mtg_wasm_gpu_physics_layout?.() !== 1) {
      throw new Error('WebGPU groom packing mismatch. Rebuild the WASM module with python build_wasm.py.');
    }

    const hw = typeof navigator !== 'undefined' && navigator.hardwareConcurrency ? navigator.hardwareConcurrency : 4;
    let threadCount = 1;
    if (self.crossOriginIsolated && params.threadMode !== 'single') {
      if (params.threadMode === 'max') {
        threadCount = Math.max(1, Math.min(hw, 32));
      } else if (params.threadMode === 'half') {
        threadCount = Math.max(1, Math.min(16, Math.floor(hw / 2)));
      } else {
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
      message: `正在并行求解 ${params.strandCount.toLocaleString()} 根立体发丝 (${threadCount}T)...`,
    });

    const allocs = [];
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
        const err = mod.UTF8ToString(ptrByte(mod._mtg_wasm_last_error())) || 'WASM solve failed';
        throw new Error(err);
      }

      const stats = JSON.parse(
        mod.UTF8ToString(
          ptrByte(mod._mtg_wasm_stats_json_ptr(session)),
          mod._mtg_wasm_stats_json_len(session),
        ),
      );
      const frontAxis = mod._mtg_wasm_frame_front_axis(session);
      const fittedCenter = stats.cranial_center_world;
      const headCenter =
        Array.isArray(fittedCenter) && fittedCenter.length === 3 && fittedCenter.every(Number.isFinite)
          ? [fittedCenter[0], fittedCenter[1], fittedCenter[2]]
          : [
              mod._mtg_wasm_frame_origin_x(session),
              mod._mtg_wasm_frame_origin_y(session),
              mod._mtg_wasm_frame_origin_z(session),
            ];
      const frameScale = mod._mtg_wasm_frame_scale(session);
      const headRadius =
        typeof stats.skull_radius_world === 'number' && stats.skull_radius_world > 0
          ? stats.skull_radius_world
          : 0.095 * frameScale;
      const mm = stats.groom_mm_world;
      const worldUnitsPerMeter = typeof mm === 'number' && Number.isFinite(mm) && mm > 0 ? 1000 * mm : 1;

      self.postMessage({
        id,
        type: 'progress',
        stage: 'pack_gpu',
        percent: 90,
        message: 'C++ SIMD 打包 WebGPU 缓冲区与发束导发...',
      });
      mod._mtg_wasm_pack_gpu(
        session,
        params.tipRadiusMm,
        params.maxLosslessPts || 1_800_000,
        worldUnitsPerMeter,
        headRadius,
      );
      self.postMessage({
        id,
        type: 'progress',
        stage: 'transfer',
        percent: 96,
        message: '正在上传至 WebGPU 显存...',
      });

      const gpuPtCount = mod._mtg_wasm_gpu_point_count(session);
      const gpuCurveCount = mod._mtg_wasm_gpu_curve_count(session);
      const stripIndexCount = mod._mtg_wasm_gpu_strip_index_count(session);
      const guideLineFloats = mod._mtg_wasm_gpu_guide_line_floats(session);
      const xpbdGuideCount = mod._mtg_wasm_gpu_xpbd_guide_count(session);

      const gpu = {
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
      const referenceColor = [
        mod._mtg_wasm_gpu_ref_r(session),
        mod._mtg_wasm_gpu_ref_g(session),
        mod._mtg_wasm_gpu_ref_b(session),
      ];
      const tipRadiusWorld = mod._mtg_wasm_gpu_tip_radius_world(session);

      mod._mtg_wasm_destroy(session);
      session = 0;

      const groom = {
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

      const transfer = [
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
