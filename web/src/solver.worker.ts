import { GUIDE_BYTES, GUIDE_FLOATS, MAX_GUIDES, PHYSICS_LAYOUT, SKIN_BYTES, SKIN_FLOATS } from '@baitouwuya/webgpu-xpbd/abi';
import type {
  CardsAtlasPlane, CardsBuffers, CardsDoneResponse, CardsWorkerRequest, GpuPrepacked, GroomWithPreview,
  PreviewBudget, SolveParams, SolveStats, SolverHeadPayload, SolverMeshPayload, ThreadMode,
} from './types';

type WasmPtr = number | bigint;

type SourceArgs = [
  vCount: number, tCount: number, pPos: WasmPtr, pIdx: WasmPtr, pUv: WasmPtr,
  pCol: WasmPtr, colorDomain: number,
  bTexW: number, bTexH: number, pBTex: WasmPtr,
  nTexW: number, nTexH: number, pNTex: WasmPtr,
  baseR: number, baseG: number, baseB: number,
];

type HeadArgs = [vertices: number, triangles: number, positions: WasmPtr, indices: WasmPtr];
type CardsScalar = 'vertex_count' | 'index_count' | 'card_count' | 'tile_count' | 'output_flags' |
  'style_mode' | 'material_mode' | 'triangle_budget' | 'frame_front_axis' | 'frame_origin_x' |
  'frame_origin_y' | 'frame_origin_z' | 'frame_scale' | 'meters_per_world_unit' | 'groom_mm_world' |
  'stage02_ms' | 'backend_ms' | 'atlas_ms' | 'plane_count' | 'xpbd_guide_count';
type CardsStream = 'positions' | 'normals' | 'tangents' | 'uvs' | 'colors' | 'indices' |
  'xpbd_guides' | 'xpbd_skin_binds' | 'collider_params';
type CardsPlaneScalar = 'semantic' | 'width' | 'height' | 'row_order' | 'byte_count';
type CardsWasmApi = {
  [K in `_mtg_wasm_cards_${CardsScalar}`]: (s: WasmPtr) => number;
} & {
  [K in `_mtg_wasm_cards_${CardsStream}`]: (s: WasmPtr) => WasmPtr;
} & {
  [K in `_mtg_wasm_cards_plane_${CardsPlaneScalar}`]: (s: WasmPtr, plane: number) => number;
} & {
  _mtg_wasm_cards_layout(): number;
  _mtg_wasm_cards_last_error(): WasmPtr;
  _mtg_wasm_cards_out_of_memory(): number;
  _mtg_wasm_cards_plane_pixels_ptr(s: WasmPtr, plane: number): WasmPtr;
  _mtg_wasm_free_cards_v2(s: WasmPtr): void;
  _mtg_wasm_solve_cards_v2(...args: [...SourceArgs, ...HeadArgs,
    frontAxis: number, partingMode: number, seed: number, flowPrecision: number, threadCount: number,
    volumeLoft: number, headClearanceMm: number, styleMode: number, materialMode: number,
    triangleBudget: number, atlasWidth: number, atlasHeight: number, tileCount: number, cardFlags: number]): WasmPtr;
};

interface MtgWasmModule extends Partial<CardsWasmApi> {
  HEAPU8: Uint8Array;
  HEAP32: Int32Array;
  HEAPU32: Uint32Array;
  HEAPF32: Float32Array;
  _mtg_wasm_alloc(bytes: number): WasmPtr;
  _mtg_wasm_free_buf(ptr: WasmPtr): void;
  _mtg_wasm_last_error(): WasmPtr;
  _mtg_wasm_solve_out_of_memory?(): number;
  _mtg_wasm_abi_version?(): number;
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
  _mtg_wasm_curve_foreground_tier?(s: WasmPtr): WasmPtr;
  _mtg_wasm_curve_updo_region?(s: WasmPtr): WasmPtr;
  _mtg_wasm_curve_braid_bundle?(s: WasmPtr): WasmPtr;
  _mtg_wasm_curve_source_component?(s: WasmPtr): WasmPtr;
  _mtg_wasm_curve_scalp_gather_end?(s: WasmPtr): WasmPtr;
  _mtg_wasm_curve_root_triangle?(s: WasmPtr): WasmPtr;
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

const EXPECTED_WASM_ABI = 101; // MTG_ABI_VERSION in mesh_to_groom_c_api.h
class WasmAbiMismatchError extends Error {}

const WASM_BUILD_TAG = 'v1_4_3_20261229_019f00f2c4';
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
    if (mod._mtg_wasm_abi_version) {
      const version = mod._mtg_wasm_abi_version();
      if (version !== EXPECTED_WASM_ABI) {
        throw new WasmAbiMismatchError(
          `WASM ABI version mismatch for ${asset.file}: expected ${EXPECTED_WASM_ABI}, got ${version}. ` +
          'Hard-refresh the page. If the mismatch persists, rebuild with python build_wasm.py.',
        );
      }
    }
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
          if (err instanceof WasmAbiMismatchError) throw err;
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
  readonly bytes?: number;

  constructor(message: string, bytes?: number) {
    super(message);
    this.bytes = bytes;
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

function copyHeapSlice<T extends Uint8Array | WordArray>(heap: T, first: number, count: number): T {
  try {
    return heap.slice(first, first + count) as T;
  } catch (err) {
    // Bounds were already checked. A typed-array allocation can fail after a
    // successful native solve (particularly when copying several atlas planes).
    if (err instanceof RangeError) {
      throw new WasmAllocationError('Not enough memory to copy solver output.', count * heap.BYTES_PER_ELEMENT);
    }
    throw err;
  }
}

function sliceWords<T extends WordArray>(heap: T, ptr: WasmPtr, start: number, count: number): T {
  if (count === 0) return heap.slice(0, 0) as T;
  const first = heapIndex(heap, ptr, start, count, 4);
  return copyHeapSlice(heap, first, count);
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
    const maxAuxBytes = 101 * 4 + MAX_GUIDES * GUIDE_BYTES + 1600 * 46 * 24;
    if (rawPoints > maxPoints || rawPoints * 192 + maxAuxBytes > maxPackedBytes) {
      throw new Error('This preview exceeds the legacy WASM budget. Rebuild the module with python build_wasm.py.');
    }
    mod._mtg_wasm_pack_gpu(session, params.tipRadiusMm, maxPoints, worldUnitsPerMeter, headRadius);
  }
}

export interface WorkerRequest {
  type?: 'solve';
  id: number;
  mesh: SolverMeshPayload;
  headMesh: SolverHeadPayload | null;
  baseMesh?: SolverHeadPayload & { triangleUv: Float32Array | null };
  params: SolveParams;
  wasmBaseUrl: string;
  previewBudget?: PreviewBudget;
}

function resolveThreadCount(mode: ThreadMode, hw: number): number {
  // Keep the caller + helpers within the prestarted Emscripten pool.
  if (!self.crossOriginIsolated || mode === 'single') return 1;
  if (mode === 'max') return Math.max(1, Math.min(hw, 32));
  if (mode === 'half') return Math.max(1, Math.min(16, Math.floor(hw / 2)));
  return Math.max(1, Math.min(hw, 24));
}

function allocSource(mod: MtgWasmModule, mesh: SolverMeshPayload, allocs: WasmPtr[], nil: WasmPtr): SourceArgs {
  const copy = (arr: Float32Array | Int32Array | Uint8Array | null) => allocAndCopy(mod, arr, allocs, nil);
  const b = mesh.baseColorTex, n = mesh.normalTex;
  return [mesh.vertexCount, mesh.triangleCount, copy(mesh.positions), copy(mesh.indices), copy(mesh.triangleUv),
    copy(mesh.vertexColors), mesh.vertexColors ? 1 : 0, b?.width ?? 0, b?.height ?? 0, copy(b?.rgba8 ?? null),
    n?.width ?? 0, n?.height ?? 0, copy(n?.rgba8 ?? null), ...mesh.baseColorLinear];
}

function allocHead(mod: MtgWasmModule, mesh: SolverHeadPayload | null, allocs: WasmPtr[], nil: WasmPtr): HeadArgs {
  return [mesh?.vertexCount ?? 0, mesh?.triangleCount ?? 0,
    allocAndCopy(mod, mesh?.positions ?? null, allocs, nil), allocAndCopy(mod, mesh?.indices ?? null, allocs, nil)];
}

function retireInputs(mod: MtgWasmModule, allocs: WasmPtr[]): void {
  while (allocs.length) mod._mtg_wasm_free_buf(allocs.pop()!);
}

function u32(value: number): boolean {
  return Number.isInteger(value) && value >= 0 && value <= 0xffffffff;
}

function validateCardsMesh(mesh: SolverHeadPayload | SolverMeshPayload): void {
  if (!u32(mesh.vertexCount) || !u32(mesh.triangleCount) || !mesh.vertexCount || !mesh.triangleCount ||
      mesh.positions.length !== mesh.vertexCount * 3 || mesh.indices.length !== mesh.triangleCount * 3) {
    throw new Error('Invalid Cards v2 mesh buffer lengths');
  }
  if (!('triangleUv' in mesh)) return;
  if ((mesh.triangleUv && mesh.triangleUv.length !== mesh.triangleCount * 6) ||
      (mesh.vertexColors && mesh.vertexColors.length !== mesh.vertexCount * 4)) {
    throw new Error('Invalid Cards v2 source attribute lengths');
  }
  for (const tex of [mesh.baseColorTex, mesh.normalTex]) {
    if (tex && (!u32(tex.width) || !u32(tex.height) || !tex.width || !tex.height ||
        tex.rgba8.length !== tex.width * tex.height * 4)) throw new Error('Invalid Cards v2 input texture lengths');
  }
}

function solveCards(mod: MtgWasmModule, request: CardsWorkerRequest, threadCount: number): void {
  if (mod._mtg_wasm_cards_layout?.() !== 2 || typeof mod._mtg_wasm_solve_cards_v2 !== 'function') {
    throw new Error('Cards v2 unavailable or ABI mismatch. Rebuild with python build_wasm.py and refresh.');
  }
  const api = mod as MtgWasmModule & CardsWasmApi;
  const { id, mesh, headMesh, params: p } = request;
  const options = [p.styleMode ?? 0, p.materialMode ?? 0, p.triangleBudget ?? 0, p.atlasWidth ?? 0,
    p.atlasHeight ?? 0, p.tileCount ?? 0, p.cardFlags ?? 0] as const;
  if (![p.frontAxis, p.partingMode, p.seed, p.flowPrecision, ...options].every(u32) ||
      !Number.isFinite(p.volumeLoft) || !Number.isFinite(p.headClearanceMm)) {
    throw new Error('Invalid Cards v2 solve options');
  }
  validateCardsMesh(mesh);
  if (headMesh) validateCardsMesh(headMesh);
  self.postMessage({ id, type: 'progress', stage: 'solving', percent: 16, threadCount,
    triangleCount: mesh.triangleCount, message: '正在求解发片 (Cards v2)...' });

  const allocs: WasmPtr[] = [];
  const nil = typeof mod._mtg_wasm_last_error() === 'bigint' ? 0n : 0;
  let session: WasmPtr = nil;
  let cards: CardsBuffers;
  try {
    const source = allocSource(mod, mesh, allocs, nil);
    const head = allocHead(mod, headMesh, allocs, nil);
    session = api._mtg_wasm_solve_cards_v2(...source, ...head, p.frontAxis, p.partingMode, p.seed,
      p.flowPrecision, threadCount, p.volumeLoft, p.headClearanceMm, ...options);
    // The solve borrows inputs synchronously. Retire them before copying the large atlas.
    retireInputs(mod, allocs);
    if (!session) {
      const detail = readWasmString(mod, api._mtg_wasm_cards_last_error());
      if (api._mtg_wasm_cards_out_of_memory()) {
        throw new WasmAllocationError(detail || 'WASM ran out of memory while solving Cards v2.');
      }
      throw new Error(detail || 'WASM Cards v2 solve failed');
    }
    const scalar = (name: CardsScalar) => api[`_mtg_wasm_cards_${name}`](session);
    const planeField = (name: CardsPlaneScalar, plane: number) => api[`_mtg_wasm_cards_plane_${name}`](session, plane);
    const floats = (name: Exclude<CardsStream, 'indices'>, count: number) =>
      sliceWords(mod.HEAPF32, api[`_mtg_wasm_cards_${name}`](session), 0, count);
    const vertexCount = scalar('vertex_count'), indexCount = scalar('index_count');
    const styleMode = scalar('style_mode'), materialMode = scalar('material_mode');
    if ((styleMode !== 1 && styleMode !== 2) || (materialMode !== 1 && materialMode !== 2)) {
      throw new Error('Unsupported Cards v2 style or material returned by WASM');
    }
    const xpbdGuideCount = scalar('xpbd_guide_count');
    if (!u32(xpbdGuideCount) || xpbdGuideCount > MAX_GUIDES) {
      throw new Error('Invalid Cards v2 XPBD guide count');
    }
    const c = floats('collider_params', 16);
    if (c[15] !== 0 && (c[15] !== 1 || !c.every(Number.isFinite) ||
        c[3] <= 0 || c[4] <= 0 || c[5] <= 0 || c[6] <= 0)) {
      throw new Error('Invalid Cards v2 collider parameters');
    }
    const atlasPlanes: CardsAtlasPlane[] = [];
    const planeCount = scalar('plane_count');
    if (!u32(planeCount) || planeCount > 3) throw new Error('Invalid Cards v2 atlas plane count');
    for (let i = 0; i < planeCount; i++) {
      const semantic = planeField('semantic', i);
      const width = planeField('width', i), height = planeField('height', i);
      const rowOrder = planeField('row_order', i), byteCount = planeField('byte_count', i);
      if ((semantic !== 0x201 && semantic !== 0x202 && semantic !== 0x203) || rowOrder !== 0 ||
          !u32(width) || !u32(height) || width < 256 || width > 4096 || height < 256 || height > 4096 ||
          byteCount !== width * height * 4) {
        throw new Error('Invalid Cards v2 atlas plane descriptor');
      }
      const heap = mod.HEAPU8;
      const begin = heapIndex(heap, api._mtg_wasm_cards_plane_pixels_ptr(session, i), 0, byteCount, 1);
      atlasPlanes.push({ semantic, width, height, rowOrder, rgba8: copyHeapSlice(heap, begin, byteCount) });
    }
    cards = {
      positions: floats('positions', vertexCount * 3), normals: floats('normals', vertexCount * 3),
      tangents: floats('tangents', vertexCount * 4), uvs: floats('uvs', vertexCount * 2),
      colors: floats('colors', vertexCount * 4),
      indices: sliceWords(mod.HEAPU32, api._mtg_wasm_cards_indices(session), 0, indexCount), atlasPlanes,
      xpbdGuideCount,
      xpbdGuides: floats('xpbd_guides', xpbdGuideCount * GUIDE_FLOATS),
      xpbdSkinBinds: floats('xpbd_skin_binds', vertexCount * SKIN_FLOATS),
      collider: c[15] === 0 ? null : {
        headCenter: [c[0], c[1], c[2]], skullRadius: c[3], headRadii: [c[4], c[5], c[6]], neckZBottom: c[7],
        neckCenterXY: [c[8], c[9]], neckTopRadiiXY: [c[10], c[11]], neckBottomRadiiXY: [c[12], c[13]], neckZTop: c[14],
      },
      frame: { origin: [scalar('frame_origin_x'), scalar('frame_origin_y'), scalar('frame_origin_z')],
        scale: scalar('frame_scale'), frontAxis: scalar('frame_front_axis') },
      metersPerWorldUnit: scalar('meters_per_world_unit'), groomMmWorld: scalar('groom_mm_world'),
      stats: { vertexCount, indexCount, cardCount: scalar('card_count'), tileCount: scalar('tile_count'),
        outputFlags: scalar('output_flags'), triangleBudget: scalar('triangle_budget'), styleMode, materialMode,
        stage02Ms: scalar('stage02_ms'), backendMs: scalar('backend_ms'), atlasMs: scalar('atlas_ms'),
        wasmMode: activeWasmMode },
    };
  } finally {
    if (session) api._mtg_wasm_free_cards_v2(session);
    retireInputs(mod, allocs);
  }
  const response: CardsDoneResponse = { id, type: 'cardsDone', cards };
  const transfer = [cards.positions, cards.normals, cards.tangents, cards.uvs, cards.colors, cards.indices,
    cards.xpbdGuides, cards.xpbdSkinBinds, ...cards.atlasPlanes.map(plane => plane.rgba8)].map(view => view.buffer);
  self.postMessage(response, transfer);
}

self.postMessage({ type: 'boot', tag: WASM_BUILD_TAG });
self.onmessage = async (ev: MessageEvent<WorkerRequest | CardsWorkerRequest>) => {
  const request = ev.data;
  const { id, wasmBaseUrl } = request;
  try {
    self.postMessage({ id, type: 'progress', stage: 'init', percent: 4, message: '加载多线程 WASM 解算引擎...' });
    const mod = await getModule(wasmBaseUrl, id);
    const hw = typeof navigator !== 'undefined' && navigator.hardwareConcurrency ? navigator.hardwareConcurrency : 4;
    const threadCount = resolveThreadCount(request.params.threadMode, hw);
    if (request.type === 'solveCards') {
      solveCards(mod, request, threadCount);
      return;
    }
    const { mesh, headMesh, baseMesh, params, previewBudget = DEFAULT_PREVIEW_BUDGET } = request;
    const facial = params.facial;
    if (facial && typeof mod._mtg_wasm_solve_facial !== 'function') {
      throw new Error('Facial solver unavailable in this WASM bundle. Rebuild with python build_wasm.py and refresh.');
    }
    if (mod._mtg_wasm_gpu_physics_layout?.() !== PHYSICS_LAYOUT) {
      throw new Error('WebGPU groom packing mismatch. Rebuild the WASM module with python build_wasm.py.');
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
      const source = allocSource(mod, mesh, allocs, nullPtr);
      const collision = allocHead(mod, headMesh, allocs, nullPtr);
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

      retireInputs(mod, allocs);

      if (!session) {
        if (mod._mtg_wasm_solve_out_of_memory?.()) throw new WasmAllocationError('WASM ran out of memory while solving the groom.');
        const err = readWasmString(mod, mod._mtg_wasm_last_error()) || 'WASM solve failed';
        throw new Error(err);
      }

      const stats = JSON.parse(readWasmString(mod,
        mod._mtg_wasm_stats_json_ptr(session),
        mod._mtg_wasm_stats_json_len(session),
      )) as SolveStats;
      for (const key of ['hair_card_strips', 'alpha_card_strips'] as const) {
        if (!Number.isSafeInteger(stats[key]) || (stats[key] ?? -1) < 0) delete stats[key];
      }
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
      // The head frame normalizes geometry. Only the solver's calibrated millimeter is a metric scale.
      const mm = facial ? stats.world_units_per_mm ?? frameScale : stats.groom_mm_world;
      const worldUnitsPerMeter = typeof mm === 'number' && Number.isFinite(mm) && mm > 0 ? 1000 * mm : 1;
      // Facial packing uses a characteristic strand length for adaptive spline
      // subdivision, not a fitted skull. Rendering uses the actual packed bounds.
      const medianMm = stats.strand_length_mm_p50;
      const headRadius = facial
        ? frameScale * (typeof medianMm === 'number' && medianMm > 0 ? medianMm : 1)
        : typeof stats.skull_radius_world === 'number' && stats.skull_radius_world > 0
          ? stats.skull_radius_world : 0.095 * worldUnitsPerMeter;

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
      if (!u32(xpbdGuideCount) || xpbdGuideCount > MAX_GUIDES) {
        throw new Error('Invalid groom XPBD guide count');
      }

      const packedBytes = gpuPtCount * (64 + 48 + 16 + SKIN_BYTES) + gpuCurveCount * 16 + stripIndexCount * 4 +
        101 * 4 + guideLineFloats * 4 + xpbdGuideCount * GUIDE_BYTES;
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
        xpbdGuides: sliceWords(mod.HEAPF32, mod._mtg_wasm_gpu_xpbd_guides(session), 0, xpbdGuideCount * GUIDE_FLOATS),
        xpbdSkinBinds: sliceWords(mod.HEAPF32, mod._mtg_wasm_gpu_xpbd_skin_binds(session), 0, gpuPtCount * SKIN_FLOATS),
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
      // Older builds may expose only a subset. Never read address zero as a column.
      const column = (getter?: (s: WasmPtr) => WasmPtr) => {
        const ptr = typeof getter === 'function' && getter(session);
        return ptr ? sliceWords(mod.HEAP32, ptr, 0, guideCount) : undefined;
      };
      const guideColumns = {
        guideForegroundTier: column(mod._mtg_wasm_curve_foreground_tier),
        guideUpdoRegion: column(mod._mtg_wasm_curve_updo_region),
        guideBraidBundle: column(mod._mtg_wasm_curve_braid_bundle),
        guideSourceComponent: column(mod._mtg_wasm_curve_source_component),
        guideScalpGatherEnd: column(mod._mtg_wasm_curve_scalp_gather_end),
        guideRootTriangle: column(mod._mtg_wasm_curve_root_triangle),
      };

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
        ...guideColumns,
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
        ...Object.values(guideColumns).flatMap(values => values ? [values.buffer] : []),
        scalpPositions.buffer,
        scalpIndices.buffer,
        scalpUv.buffer,
      ];

      self.postMessage({ id, type: 'progress', stage: 'transfer', percent: 98, message: '正在上传 WebGPU 缓冲区...' });
      self.postMessage({ id, type: 'done', groom }, transfer);
    } finally {
      if (session) mod._mtg_wasm_destroy(session);
      retireInputs(mod, allocs);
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
