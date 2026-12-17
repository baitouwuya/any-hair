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
  /** Original vertex count before solver-only position deduplication */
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
  stats: Record<string, unknown>;
}

/** The worker payload owns packed arrays only through the viewport upload. */
export interface GroomWithPreview extends GroomBuffers {
  gpu: GpuPrepacked;
}
