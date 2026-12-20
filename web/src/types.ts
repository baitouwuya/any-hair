export type MeshWarningKind = 'hair_cards' | 'open_sheets' | 'low_poly' | 'full_body' | null;

export interface MeshDiagnostics {
  boundaryRatio: number | null;
  componentCount: number | null;
  alphaCutoutRatio: number;
  repairedSeams: number;
  repairedWindingTris: number;
  warningKind: MeshWarningKind;
}

/** Contiguous visible glTF node in the merged, world-space vertex/index streams. */
export interface MeshPart {
  name: string;
  firstVertex: number;
  vertexCount: number;
  firstTriangle: number;
  triangleCount: number;
  hasUv: boolean;
  hasColor: boolean;
  material: Pick<LoadedMesh, 'baseColorLinear' | 'baseColorTex' | 'normalTex'>;
}

export interface LoadedMesh {
  parts?: MeshPart[];
  name: string;
  vertexCount: number;
  triangleCount: number;
  /** Blender +Z up world coordinates, length = vertexCount * 3 */
  positions: Float32Array;
  /** Original OBJ position IDs for expanded rendering vertices. Never position-weld unrelated IDs. */
  sourceVertexIds?: Int32Array;
  /** Optional authored smooth vertex normals (Blender +Z up), length = vertexCount * 3 */
  normals?: Float32Array | null;
  /** length = triangleCount * 3 */
  indices: Int32Array;
  /** Per-vertex UVs (Blender +V up), length = vertexCount * 2, or null */
  vertexUv?: Float32Array | null;
  /** Per-triangle corner UVs, length = triangleCount * 6, or null */
  triangleUv: Float32Array | null;
  /** Optional RGBA32F vertex colors, length = vertexCount * 4 */
  vertexColors: Float32Array | null;
  baseColorTex: { width: number; height: number; rgba8: Uint8Array } | null;
  normalTex: { width: number; height: number; rgba8: Uint8Array } | null;
  baseColorLinear: [number, number, number];
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  diagnostics?: MeshDiagnostics;
}

export interface SolverMeshPayload {
  vertexCount: number;
  triangleCount: number;
  positions: Float32Array;
  indices: Int32Array;
  triangleUv: Float32Array | null;
  vertexColors: Float32Array | null;
  baseColorTex: { width: number; height: number; rgba8: Uint8Array } | null;
  normalTex: { width: number; height: number; rgba8: Uint8Array } | null;
  baseColorLinear: [number, number, number];
  /** Original vertex count before removing unreferenced source vertices */
  originalVertexCount: number;
}

export interface SolverHeadPayload {
  vertexCount: number;
  triangleCount: number;
  positions: Float32Array;
  indices: Int32Array;
  originalVertexCount: number;
}

export type ThreadMode = 'auto' | 'max' | 'half' | 'single';

export type FacialPreset = 'stubble' | 'scruffy' | 'short' | 'full' | 'long';

export interface FacialLookDevParams {
  tipTaper: number;
  strayAmount: number;
  creviceShadow: number;
  colorContrast: number;
  lockVariation: number;
}

export interface FacialParams {
  preset: number;
  flags: number;
  guideCount: number;
  upAxis: number;
  autoScaleNormalize: boolean;
  lengthScale: number;
  densityScale: number;
  widthScale: number;
  launchAngleDeg: number;
  clumpStrength: number;
  frizzStrength: number;
  curlStrength: number;
  edgeFeather: number;
  mouthSetback: number;
  manualScaleMult: number;
}

export interface SolveParams {
  /** Absent for the original head-hair solver. Facial counts of zero use preset budgets. */
  facial?: FacialParams;
  frontAxis: number;     // 0=Auto, 1=+X, 2=-X, 3=+Y, 4=-Y, facial only: 5=+Z, 6=-Z
  partingMode: number;   // 0=Auto, 1=Center, 2=Left, 3=Right, 4=Whorl
  seed: number;
  strandCount: number;
  pointsPerCurve: number;
  flowPrecision: number; // 0=Auto, 1=Coarse, 2=Standard, 3=Fine
  threadMode: ThreadMode;
  rootRadiusMm: number;
  tipRadiusMm: number;
  volumeLoft: number;
  headClearanceMm: number;
}

/** Optional settings default to the native Cards v2 backend policy (zero on the wire). */
export interface CardsSolveParams extends Pick<SolveParams,
  'frontAxis' | 'partingMode' | 'seed' | 'flowPrecision' | 'threadMode' | 'volumeLoft' | 'headClearanceMm'> {
  styleMode?: 0 | 1 | 2;       // 0=default, 1=anime VRoid tube, 2=realistic strip
  materialMode?: 0 | 1 | 2;    // 0=style default, 1=opaque gradient, 2=alpha atlas
  triangleBudget?: number;   // [5000, 80000], hard cap
  atlasWidth?: number;        // power of two in [256, 4096]
  atlasHeight?: number;       // independently a power of two in [256, 4096]
  tileCount?: number;         // [1, 32]
  cardFlags?: number;         // 8=skip atlas; geometry UVs are still present
}

export interface CardsAtlasPlane {
  semantic: 0x201 | 0x202 | 0x203; // albedo/straight alpha (sRGB RGB), tangent normal/flow, attr ID/depth
  width: number;
  height: number;
  /** MTG_ROW_V0_FIRST. Upload/encode row zero first and use the UVs unchanged. */
  rowOrder: 0;
  rgba8: Uint8Array;           // tightly packed width * height * 4 bytes
}

export interface CardsStats {
  cardCount: number;
  vertexCount: number;        // packed count after splitting corner UVs/tangent handedness
  indexCount: number;
  tileCount: number;
  triangleBudget: number;     // effective backend budget
  outputFlags: number;        // 1=reduced density, 2=rejected rails
  styleMode: 1 | 2;
  materialMode: 1 | 2;
  stage02Ms: number;
  backendMs: number;
  atlasMs: number;
  wasmMode: 'wasm32' | 'wasm64';
}

/** Fitted in world XYZ. Neck is absent when neckZTop <= neckZBottom. */
export interface CardsCollider {
  headCenter: [number, number, number];
  headRadii: [number, number, number];
  neckCenterXY: [number, number];
  neckTopRadiiXY: [number, number];
  neckBottomRadiiXY: [number, number];
  neckZBottom: number;
  neckZTop: number;
  skullRadius: number;
}

export interface CardsBuffers {
  /** World space in the source frame (+Z up in Studio). */
  positions: Float32Array;    // XYZ
  normals: Float32Array;      // XYZ
  tangents: Float32Array;     // XYZW; bitangent = cross(normal, tangent.xyz) * tangent.w
  uvs: Float32Array;          // UV pairs, atlas V=0 addresses the first byte row
  colors: Float32Array;       // scene-linear RGBA tint, A=1
  indices: Uint32Array;       // CCW triangle-list triples, no restart index
  atlasPlanes: CardsAtlasPlane[];
  xpbdGuideCount: number;     // zero for an entirely rigid mesh
  xpbdGuides: Float32Array;   // 16 GuideRestParticle stations * 8 floats per guide
  xpbdSkinBinds: Float32Array; // 8 floats per packed vertex, including UV/handedness splits
  collider: CardsCollider | null;
  frame: { origin: [number, number, number]; scale: number; frontAxis: number };
  metersPerWorldUnit: number;
  groomMmWorld: number;
  stats: CardsStats;
}

export interface CardsWorkerRequest {
  type: 'solveCards';
  id: number;
  mesh: SolverMeshPayload;
  headMesh: SolverHeadPayload | null;
  params: CardsSolveParams;
  wasmBaseUrl: string;
}

export interface CardsDoneResponse {
  type: 'cardsDone';
  id: number;
  cards: CardsBuffers;
}

export type HeadHairStyleId = 'default' | 'realistic-fine' | 'tousled';

interface HeadHairShading {
  hairRootShadow: number;
  hairColorContrast: number;
  hairSaturation: number;
  hairLockVariation: number;
  radialRoughness: number;
  coat: number;
}

export interface HeadHairStyle extends HeadHairShading {
  rootRadiusMm: number;
  tipRadiusMm: number;
  gnChildren: number;
  gnClump: number;
  gnFlyaways: number;
  roughness: number;
  hairTipTaper: number;
  hairFrizzWave: number;
}

export interface FinishParams {
  hairTipTaper: number;
  hairFrizzWave: number;
  rootRadiusRatio: number; // preview relative to the last committed solve
  tipRadiusRatio: number;
  children: number;      // 1..5
  density: number;       // 0.05..1.0
  radiusScale: number;   // 0.2..3.0
  clump: number;         // 0.0..1.5
  flyaways: number;      // 0.0..2.0
}

export interface ShaderParams extends HeadHairShading {
  facialLookDev: FacialLookDevParams;
  mode: number;          // 0=Source, 1=DarkBrown, 2=Champagne, 3=Custom
  rootColor: [number, number, number];
  midColor: [number, number, number];
  tipColor: [number, number, number];
  lightAngleDeg: number;
  roughness: number;      // 0.15..0.60 (default 0.28 matching GroomConfig)
  shadowStrength: number; // 0.0..1.5 (default 1.0)
  selfAoStrength: number; // 0.0..1.5 (default 0.85)
  enableAo: boolean;
  enableCavity: boolean;
  showHair: boolean;
  showScalp: boolean;
  showSource: boolean;
  showGuides: boolean;
}

export interface XpbdParams {
  enabled: boolean;
  inertia: number;       // 0.0..2.5 (default 1.15)
  stiffness: number;     // 0.0..1.0 (default 0.68)
  damping: number;       // 0.01..0.30 (default 0.055)
  wind: number;          // 0.0..1.5 (default 0.0)
}

export interface PreviewBudget {
  maxPoints: number;
  maxPackedBytes: number;
}

export interface GpuPrepacked {
  pointCount: number;
  curveCount: number;
  stripIndexCount: number;
  /** 16 floats (64 bytes) per parent point for finish.wgsl */
  parentPts: Float32Array;
  /** 12 floats (48 bytes) per parent point for hair.wgsl shading */
  shadePts: Float32Array;
  /** 4 uint32 (16 bytes) per parent point */
  links: Uint32Array;
  /** 4 floats (16 bytes) per curve */
  curvesMeta: Float32Array;
  /** Indexed triangle-strip indices with 0xFFFFFFFF primitive restart (3x fewer vertices!) */
  stripIndices: Uint32Array;
  /** 101-entry table mapping density [0..100]% -> exact drawIndexed count */
  densityIndexCounts: Uint32Array;
  /** guide preview line-list positions (3 floats per vertex) */
  guideLines: Float32Array;
  /** number of fine lock 16-particle XPBD guides */
  xpbdGuideCount: number;
  /** 16 particles * 8 floats per fine lock guide */
  xpbdGuides: Float32Array;
  /** 8 floats per parent point for parallel-transport XPBD skinning */
  xpbdSkinBinds: Float32Array;
}

export interface SolveStats extends Record<string, unknown> {
  /** Omitted by solvers that don't report head-hair strip diagnostics. */
  hair_card_strips?: number;
  alpha_card_strips?: number;
  wasm_mode?: 'wasm32' | 'wasm64';
}

export interface GroomBuffers {
  facial: boolean;
  /** Total curves = guideCount + renderCount */
  guideCount: number;
  renderCount: number;
  /** Lossless render curves (for Alembic export) */
  renderOffsets: Int32Array;        // length = renderCount + 1 (0-based into renderPoints)
  renderPointCount: number;
  renderPositions: Float32Array;    // 3 * renderPointCount
  renderRadius: Float32Array;       // renderPointCount
  renderColor: Float32Array;        // 4 * renderPointCount
  renderRootUv: Float32Array;       // 2 * renderCount
  renderLockId: Int32Array;         // renderCount

  /** Guide curves (for visualization & Alembic export) */
  guideOffsets: Int32Array;         // length = guideCount + 1 (0-based into guidePoints)
  guidePointCount: number;
  guidePositions: Float32Array;     // 3 * guidePointCount
  guideRadius: Float32Array;        // guidePointCount
  guideColor: Float32Array;         // 4 * guidePointCount
  guideRootUv: Float32Array;        // 2 * guideCount
  guideLockId: Int32Array;          // guideCount

  /** Binding scalp mesh */
  scalpVertexCount: number;
  scalpTriangleCount: number;
  scalpPositions: Float32Array;     // 3 * scalpVertexCount
  scalpIndices: Int32Array;         // 3 * scalpTriangleCount
  scalpUv: Float32Array;            // 2 * scalpVertexCount

  /** Frame & diagnostics */
  frontAxis: number;
  headCenter: [number, number, number];
  headRadius: number;
  frameScale: number;
  referenceColor: [number, number, number];
  tipRadiusWorld: number;
  elapsedMs: number;
  threadsUsed: number;
  stats: SolveStats;
}

/** The worker payload owns packed arrays only through the viewport upload. */
export interface GroomWithPreview extends GroomBuffers {
  gpu: GpuPrepacked;
}
