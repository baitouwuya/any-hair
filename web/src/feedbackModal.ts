import { collectDeviceInfo, getRecentLogs, recordLog, type GpuDeviceSnapshot } from './diagnostics';
import { getLang, onLangChange, pickLang, type Lang } from './i18n';
import { CORE_VERSION, WEB_VERSION } from './releaseNotes';
import type { LoadedMesh } from './types';

export const FEEDBACK_ENDPOINT = 'https://any-hair-feedback.531078251.workers.dev/';

const MAX_MODEL_BYTES = 30 * 1024 * 1024; // 30 MB after Draco + Gzip
const MAX_IMAGE_BYTES = 8 * 1024 * 1024;  // 8 MB after WebP

export type FeedbackCategory =
  | 'solve_error'
  | 'hair_quality'
  | 'gpu_compat'
  | 'export_issue'
  | 'feature';

export interface FeedbackContextSnapshot {
  stage: 'landing' | 'studio';
  suggestedCategory?: FeedbackCategory;
  sourceMesh: LoadedMesh | null;
  lastLocalFile: File | null;
  hasSolvedGroom: boolean;
  activeSampleId: string | null;
  lastErrorKind: string | null;
  lastErrorRaw: string | null;
  gpuInfo: GpuDeviceSnapshot | null;
  solveParams?: Record<string, unknown> | null;
  captureRenderCanvas: () => Promise<HTMLCanvasElement | null>;
}

interface DracoEncoderApi {
  Encoder: new () => {
    SetSpeedOptions: (encSpeed: number, decSpeed: number) => void;
    SetEncodingMethod: (method: number) => void;
    SetAttributeQuantization: (attr: number, bits: number) => void;
    EncodeMeshToDracoBuffer: (mesh: unknown, out: unknown) => number;
  };
  MeshBuilder: new () => {
    AddFloatAttributeToMesh: (mesh: unknown, attr: number, count: number, itemSize: number, arr: Float32Array) => number;
    AddFacesToMesh: (mesh: unknown, faceCount: number, arr: Int32Array | Uint32Array) => boolean;
  };
  Mesh: new () => unknown;
  DracoInt8Array: new () => { GetValue: (i: number) => number };
  POSITION: number;
  NORMAL: number;
  TEX_COORD: number;
  MESH_EDGEBREAKER_ENCODING: number;
  destroy: (obj: unknown) => void;
}

interface CompressedPayload {
  file: File;
  originalSize: number;
  compressedSize: number;
  method: string;
}

interface FeedbackCopy {
  kicker: string;
  title: string;
  subtitleLanding: string;
  subtitleStudio: string;
  categoryLabel: string;
  categories: Array<{ value: FeedbackCategory; label: string }>;
  descLabel: string;
  optionalTag: string;
  descPlaceholder: string;
  consentAssetsTitle: string;
  consentAssetsSub: string;
  consentAssetsSampleTitle: string;
  consentAssetsSampleSub: string;
  consentDeviceTitle: string;
  consentDeviceSub: string;
  landingNote: string;
  capturingRender: string;
  renderReadyLabel: string;
  renderUnavailable: string;
  modelReadyFmt: (name: string, tris: number) => string;
  sampleReadyFmt: (id: string) => string;
  submitBtn: string;
  compressingBtn: string;
  compressingViewsOnlyBtn: string;
  submittingBtn: string;
  closeAria: string;
  errModelTooLarge: string;
  errSubmitFailed: string;
  successMsg: string;
}

const COPY: Record<Lang, FeedbackCopy> = {
  zh: {
    kicker: '问题反馈 · FEEDBACK',
    title: '提交问题反馈',
    subtitleLanding: '当前位于主页，将仅提交文字反馈（无需登录）；如需附带模型与渲染图，请进入工作台后再点击反馈。',
    subtitleStudio: '无需登录即可提交；系统可自动采集当前原模型与结果渲染图，在本地完成压缩后上传至私有存储。',
    categoryLabel: '问题类型',
    categories: [
      { value: 'solve_error', label: '解算报错 / 无法生成发丝' },
      { value: 'hair_quality', label: '毛发破损 / 缺失 / 方向异常' },
      { value: 'gpu_compat', label: 'WebGPU 黑屏 / 闪退 / 卡顿' },
      { value: 'export_issue', label: '导出异常（UE / Blender / Maya XGen）' },
      { value: 'feature', label: '功能建议 / 其他反馈' },
    ],
    descLabel: '问题描述',
    optionalTag: '（可选）',
    descPlaceholder: '简述遇到的问题、期望效果或改进建议，可不填直接提交…',
    consentAssetsTitle: '同意上传当前原模型与 6 视图渲染图',
    consentAssetsSub: '提交时自动截取 6 视图（AVIF / WebP 压缩），原模型与贴图经 Draco + WebP + Gzip 打包上传，仅用于排查',
    consentAssetsSampleTitle: '同意上传当前 6 视图渲染图',
    consentAssetsSampleSub: '内置样例无需重复上传原模型，提交时仅自动截取 6 视图（AVIF / WebP 压缩）以节省流量',
    consentDeviceTitle: '同意附带设备信息与运行日志',
    consentDeviceSub: '含浏览器、WebGPU 显卡型号、解算参数及近期控制台/报错日志，帮助定位兼容性问题',
    landingNote: '主页模式下不会采集模型或渲染图，仅提交所选问题类型与上方文字。',
    capturingRender: '正在生成 6 视图与压缩模型…',
    renderReadyLabel: '',
    renderUnavailable: '',
    modelReadyFmt: (name, tris) => `${name}（${(tris / 1000).toFixed(1)}k 面）`,
    sampleReadyFmt: (id) => `内置样例 ${id}`,
    submitBtn: '提交反馈',
    compressingBtn: '正在截取 6 视图并压缩模型…',
    compressingViewsOnlyBtn: '正在截取 6 视图…',
    submittingBtn: '正在上传…',
    closeAria: '关闭反馈弹窗',
    errModelTooLarge: '原模型经 Draco + Gzip 压缩后仍超过 30 MB，请取消勾选「上传原模型」后再提交',
    errSubmitFailed: '提交失败，请检查网络后重试',
    successMsg: '反馈已收到，感谢帮助改进 AnyHair！',
  },
  en: {
    kicker: 'FEEDBACK · REPORT',
    title: 'Send Feedback',
    subtitleLanding: 'On the Start Screen only text feedback is sent (no sign-in needed). Open a model in Studio to include mesh & render snapshots.',
    subtitleStudio: 'No sign-in needed. Your current source mesh and rendered viewport can be automatically compressed locally and sent to private storage.',
    categoryLabel: 'Issue Type',
    categories: [
      { value: 'solve_error', label: 'Solve Error / Failed to Generate' },
      { value: 'hair_quality', label: 'Broken / Missing Strands / Orientation' },
      { value: 'gpu_compat', label: 'WebGPU Blank Screen / Crash / Lag' },
      { value: 'export_issue', label: 'Export Issue (UE / Blender / Maya XGen)' },
      { value: 'feature', label: 'Feature Request / Other' },
    ],
    descLabel: 'Description',
    optionalTag: '(Optional)',
    descPlaceholder: 'Briefly describe the issue or suggestion (optional)…',
    consentAssetsTitle: 'Include current source mesh & 6-view render',
    consentAssetsSub: 'On submit, captures 6 canonical views (AVIF / WebP) and packs mesh + textures with Draco + WebP + Gzip',
    consentAssetsSampleTitle: 'Include 6-view render snapshot',
    consentAssetsSampleSub: 'Built-in sample mesh is skipped to save bandwidth; only 6 canonical views (AVIF / WebP) are uploaded',
    consentDeviceTitle: 'Include device info & runtime logs',
    consentDeviceSub: 'Browser, WebGPU adapter, solver parameters, and recent error logs to diagnose compatibility',
    landingNote: 'On the Start Screen, no mesh or screenshot is collected — text feedback only.',
    capturingRender: 'Rendering 6 views & compressing…',
    renderReadyLabel: '',
    renderUnavailable: '',
    modelReadyFmt: (name, tris) => `${name} (${(tris / 1000).toFixed(1)}k tris)`,
    sampleReadyFmt: (id) => `Built-in ${id}`,
    submitBtn: 'Submit Feedback',
    compressingBtn: 'Capturing 6 views & compressing…',
    compressingViewsOnlyBtn: 'Capturing 6 views…',
    submittingBtn: 'Uploading…',
    closeAria: 'Close feedback dialog',
    errModelTooLarge: 'Compressed model still exceeds 30 MB; uncheck source mesh upload and retry',
    errSubmitFailed: 'Upload failed. Please check your connection and try again',
    successMsg: 'Feedback received — thank you for helping improve AnyHair!',
  },
  ja: {
    kicker: 'FEEDBACK · フィードバック',
    title: 'フィードバックを送信',
    subtitleLanding: 'スタート画面からはテキストのみ送信されます（ログイン不要）。モデルやレンダリング画像を添付する場合はスタジオ内で開いてください。',
    subtitleStudio: 'ログイン不要で送信できます。現在のモデルと 6 方向プレビューをローカルで圧縮し、プライベートストレージへ安全に送信します。',
    categoryLabel: '問題の種類',
    categories: [
      { value: 'solve_error', label: '計算エラー / ヘア生成失敗' },
      { value: 'hair_quality', label: '毛束の破損 / 欠損 / 方向異常' },
      { value: 'gpu_compat', label: 'WebGPU 画面真っ暗 / クラッシュ / 重い' },
      { value: 'export_issue', label: 'エクスポート異常（UE / Blender / Maya XGen）' },
      { value: 'feature', label: '機能要望 / その他' },
    ],
    descLabel: '詳細',
    optionalTag: '（任意）',
    descPlaceholder: '発生した現象や改善要望をご記入ください（未入力でも送信可）…',
    consentAssetsTitle: '現在の元モデルと 6 方向レンダリング画像を添付する',
    consentAssetsSub: '送信時に 6 方向ビュー（AVIF / WebP）を自動取得し、モデルとテクスチャを Draco + WebP + Gzip で圧縮して原因調査のみに使用します',
    consentAssetsSampleTitle: '現在の 6 方向レンダリング画像を添付する',
    consentAssetsSampleSub: '内蔵サンプルの元モデルは送信せず、6 方向ビュー（AVIF / WebP）のみ添付して通信量を節約します',
    consentDeviceTitle: 'デバイス情報と動作ログを添付する',
    consentDeviceSub: 'ブラウザ・WebGPU アダプタ・計算パラメータ・直近のエラーログを含め、互換性問題の特定に役立てます',
    landingNote: 'スタート画面ではモデルや画像は収集されず、選択した種別とテキストのみ送信されます。',
    capturingRender: '6 方向ビューの生成とモデル圧縮中…',
    renderReadyLabel: '',
    renderUnavailable: '',
    modelReadyFmt: (name, tris) => `${name}（${(tris / 1000).toFixed(1)}k 面）`,
    sampleReadyFmt: (id) => `内蔵サンプル ${id}`,
    submitBtn: '送信する',
    compressingBtn: '6 方向ビュー取得・圧縮中…',
    compressingViewsOnlyBtn: '6 方向ビュー取得中…',
    submittingBtn: '送信中…',
    closeAria: 'フィードバック画面を閉じる',
    errModelTooLarge: '圧縮後のモデルが 30 MB を超えています。「元モデルを添付」のチェックを外して再送信してください',
    errSubmitFailed: '送信に失敗しました。ネットワークを確認して再試行してください',
    successMsg: 'フィードバックを受信しました。AnyHair の改善にご協力ありがとうございます！',
  },
  ko: {
    kicker: 'FEEDBACK · 피드백',
    title: '피드백 보내기',
    subtitleLanding: '시작 화면에서는 텍스트 피드백만 전송됩니다(로그인 불필요). 모델과 렌더 이미지를 함께 보내려면 스튜디오에서 열어 주세요.',
    subtitleStudio: '로그인 없이 제출할 수 있습니다. 현재 원본 모델과 6방향 렌더 뷰를 로컬에서 압축해 비공개 저장소로 전송합니다.',
    categoryLabel: '문의 유형',
    categories: [
      { value: 'solve_error', label: '계산 오류 / 모발 생성 실패' },
      { value: 'hair_quality', label: '모발 깨짐 / 누락 / 방향 이상' },
      { value: 'gpu_compat', label: 'WebGPU 빈 화면 / 충돌 / 끊김' },
      { value: 'export_issue', label: '내보내기 오류 (UE / Blender / Maya XGen)' },
      { value: 'feature', label: '기능 제안 / 기타 의견' },
    ],
    descLabel: '상세 내용',
    optionalTag: '(선택)',
    descPlaceholder: '발생한 문제나 개선 아이디어를 간단히 적어 주세요(선택 사항)…',
    consentAssetsTitle: '현재 원본 모델 및 6방향 렌더 스냅샷 포함',
    consentAssetsSub: '제출 시 6방향 뷰(AVIF / WebP)를 자동 캡처하고 모델·텍스처를 Draco + WebP + Gzip으로 압축해 문제 분석 용도로만 사용합니다',
    consentAssetsSampleTitle: '현재 6방향 렌더 스냅샷 포함',
    consentAssetsSampleSub: '내장 샘플 모델은 중복 업로드하지 않고 6방향 뷰(AVIF / WebP)만 첨부해 데이터 사용량을 절약합니다',
    consentDeviceTitle: '기기 정보 및 실행 로그 포함',
    consentDeviceSub: '브라우저, WebGPU GPU 모델, 솔버 파라미터 및 최근 오류 로그를 포함해 호환성 진단에 활용합니다',
    landingNote: '시작 화면에서는 모델이나 스크린샷을 수집하지 않으며 선택한 유형과 텍스트만 전송합니다.',
    capturingRender: '6방향 뷰 렌더링 및 모델 압축 중…',
    renderReadyLabel: '',
    renderUnavailable: '',
    modelReadyFmt: (name, tris) => `${name} (${(tris / 1000).toFixed(1)}k 면)`,
    sampleReadyFmt: (id) => `내장 샘플 ${id}`,
    submitBtn: '피드백 제출',
    compressingBtn: '6방향 뷰 캡처 및 압축 중…',
    compressingViewsOnlyBtn: '6방향 뷰 캡처 중…',
    submittingBtn: '업로드 중…',
    closeAria: '피드백 창 닫기',
    errModelTooLarge: '압축된 모델이 30 MB를 초과합니다. "원본 모델 포함"을 해제한 뒤 다시 제출해 주세요',
    errSubmitFailed: '업로드에 실패했습니다. 네트워크 연결을 확인한 뒤 다시 시도해 주세요',
    successMsg: '피드백이 접수되었습니다. AnyHair 개선에 참여해 주셔서 감사합니다!',
  },
};

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function encodeDracoInWorker(
  vertexCount: number,
  triangleCount: number,
  posYup: Float32Array,
  indices: Int32Array,
  normYup: Float32Array | null,
  uvFlip: Float32Array | null,
): Promise<{ dracoBytes: Uint8Array; dracoAttrs: Record<string, number> }> {
  return new Promise((resolve, reject) => {
    const workerUrl = new URL('./draco/draco-encode-worker.js', window.location.href).href;
    const w = new Worker(workerUrl);
    const id = Math.floor(Math.random() * 1e9);
    const timer = window.setTimeout(() => {
      w.terminate();
      reject(new Error('Draco encode timed out'));
    }, 20000);
    w.onmessage = (ev: MessageEvent) => {
      const data = ev.data;
      if (!data || data.id !== id) return;
      window.clearTimeout(timer);
      w.terminate();
      if (data.ok && data.dracoBytes) {
        resolve({ dracoBytes: new Uint8Array(data.dracoBytes), dracoAttrs: data.dracoAttrs });
      } else {
        reject(new Error(data.error || 'Draco encode failed'));
      }
    };
    w.onerror = (ev: ErrorEvent) => {
      window.clearTimeout(timer);
      w.terminate();
      reject(new Error(ev.message || 'Draco worker error'));
    };
    w.onmessageerror = () => {
      window.clearTimeout(timer);
      w.terminate();
      reject(new Error('Draco worker messageerror'));
    };
    const indicesCopy = new Int32Array(indices);
    const transfer: Transferable[] = [posYup.buffer, indicesCopy.buffer];
    if (normYup) transfer.push(normYup.buffer);
    if (uvFlip) transfer.push(uvFlip.buffer);
    w.postMessage(
      { id, vertexCount, triangleCount, posYup, indices: indicesCopy, normYup, uvFlip },
      transfer,
    );
  });
}

interface EncodedGlbImage {
  bytes: Uint8Array;
  mimeType: 'image/webp' | 'image/jpeg';
}

interface EmbeddedGlbTextures {
  baseColorLinear: [number, number, number];
  baseColorImg?: EncodedGlbImage | null;
  normalImg?: EncodedGlbImage | null;
}

/** Downscale and WebP-compress (with JPEG fallback) an RGBA8 texture for GLB (EXT_texture_webp). */
async function compressRgbaTextureForGlb(
  tex: { width: number; height: number; rgba8: Uint8Array } | null | undefined,
  maxDim: number,
  quality: number,
): Promise<EncodedGlbImage | null> {
  if (!tex || tex.width <= 0 || tex.height <= 0 || tex.rgba8.byteLength < tex.width * tex.height * 4) {
    return null;
  }
  const srcCanvas = document.createElement('canvas');
  srcCanvas.width = tex.width;
  srcCanvas.height = tex.height;
  const srcCtx = srcCanvas.getContext('2d');
  if (!srcCtx) return null;
  const clamped = new Uint8ClampedArray(tex.width * tex.height * 4);
  clamped.set(tex.rgba8.subarray(0, clamped.length));
  srcCtx.putImageData(new ImageData(clamped, tex.width, tex.height), 0, 0);

  const scale = Math.min(1, maxDim / Math.max(tex.width, tex.height));
  const outW = Math.max(1, Math.round(tex.width * scale));
  const outH = Math.max(1, Math.round(tex.height * scale));
  let targetCanvas = srcCanvas;
  if (outW !== tex.width || outH !== tex.height) {
    const dst = document.createElement('canvas');
    dst.width = outW;
    dst.height = outH;
    const dstCtx = dst.getContext('2d');
    if (dstCtx) {
      dstCtx.imageSmoothingEnabled = true;
      dstCtx.imageSmoothingQuality = 'high';
      dstCtx.drawImage(srcCanvas, 0, 0, outW, outH);
      targetCanvas = dst;
    }
  }
  let blob = await canvasToBlob(targetCanvas, 'image/webp', quality);
  let mimeType: 'image/webp' | 'image/jpeg' = 'image/webp';
  if (!blob || blob.size === 0 || blob.type !== 'image/webp') {
    blob = await canvasToBlob(targetCanvas, 'image/jpeg', quality);
    mimeType = 'image/jpeg';
  }
  srcCanvas.width = 0;
  srcCanvas.height = 0;
  if (targetCanvas !== srcCanvas) {
    targetCanvas.width = 0;
    targetCanvas.height = 0;
  }
  if (!blob || blob.size === 0) return null;
  return { bytes: new Uint8Array(await blob.arrayBuffer()), mimeType };
}

/** Wrap a Draco-encoded mesh + compressed WebP/JPEG textures into a valid GLB 2.0 binary. */
function buildDracoGlb(
  meshName: string,
  dracoBytes: Uint8Array,
  vertexCount: number,
  indexCount: number,
  posMin: [number, number, number],
  posMax: [number, number, number],
  dracoAttrs: Record<string, number>,
  textures?: EmbeddedGlbTextures,
): Uint8Array {
  const accessors: Array<Record<string, unknown>> = [
    {
      componentType: 5126, // FLOAT
      count: vertexCount,
      type: 'VEC3',
      min: posMin,
      max: posMax,
    },
    {
      componentType: 5125, // UNSIGNED_INT
      count: indexCount,
      type: 'SCALAR',
    },
  ];
  const primAttrs: Record<string, number> = { POSITION: 0 };
  if ('NORMAL' in dracoAttrs) {
    primAttrs.NORMAL = accessors.length;
    accessors.push({ componentType: 5126, count: vertexCount, type: 'VEC3' });
  }
  if ('TEXCOORD_0' in dracoAttrs) {
    primAttrs.TEXCOORD_0 = accessors.length;
    accessors.push({ componentType: 5126, count: vertexCount, type: 'VEC2' });
  }

  const pad4 = (n: number) => (4 - (n % 4)) % 4;
  const chunks: Uint8Array[] = [dracoBytes];
  const bufferViews: Array<Record<string, unknown>> = [
    { buffer: 0, byteOffset: 0, byteLength: dracoBytes.byteLength },
  ];
  let binOffset = dracoBytes.byteLength + pad4(dracoBytes.byteLength);

  const images: Array<Record<string, unknown>> = [];
  const gltfTextures: Array<Record<string, unknown>> = [];
  let usesWebP = false;

  const addTexture = (img: EncodedGlbImage): number => {
    const bvIdx = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: binOffset, byteLength: img.bytes.byteLength });
    chunks.push(img.bytes);
    binOffset += img.bytes.byteLength + pad4(img.bytes.byteLength);
    const imgIdx = images.length;
    images.push({ bufferView: bvIdx, mimeType: img.mimeType });
    const texIdx = gltfTextures.length;
    if (img.mimeType === 'image/webp') {
      usesWebP = true;
      gltfTextures.push({ sampler: 0, extensions: { EXT_texture_webp: { source: imgIdx } } });
    } else {
      gltfTextures.push({ source: imgIdx, sampler: 0 });
    }
    return texIdx;
  };

  const pbr: Record<string, unknown> = {
    baseColorFactor: textures?.baseColorImg
      ? [1, 1, 1, 1]
      : [
          textures?.baseColorLinear?.[0] ?? 0.5,
          textures?.baseColorLinear?.[1] ?? 0.5,
          textures?.baseColorLinear?.[2] ?? 0.5,
          1,
        ],
    metallicFactor: 0,
    roughnessFactor: 0.72,
  };
  const material: Record<string, unknown> = {
    name: `${meshName}_mat`,
    pbrMetallicRoughness: pbr,
  };

  if (textures?.baseColorImg && textures.baseColorImg.bytes.byteLength > 0 && 'TEXCOORD_0' in dracoAttrs) {
    pbr.baseColorTexture = { index: addTexture(textures.baseColorImg) };
  }

  if (textures?.normalImg && textures.normalImg.bytes.byteLength > 0 && 'TEXCOORD_0' in dracoAttrs) {
    material.normalTexture = { index: addTexture(textures.normalImg) };
  }

  const binData = new Uint8Array(binOffset);
  let writeOff = 0;
  for (const chunk of chunks) {
    binData.set(chunk, writeOff);
    writeOff += chunk.byteLength + pad4(chunk.byteLength);
  }

  const extensionsUsed = ['KHR_draco_mesh_compression'];
  const extensionsRequired = ['KHR_draco_mesh_compression'];
  if (usesWebP) {
    extensionsUsed.push('EXT_texture_webp');
    extensionsRequired.push('EXT_texture_webp');
  }

  const gltf: Record<string, unknown> = {
    asset: { version: '2.0', generator: `AnyHair Feedback Draco (${CORE_VERSION})` },
    extensionsUsed,
    extensionsRequired,
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ name: meshName, mesh: 0 }],
    materials: [material],
    meshes: [
      {
        name: meshName,
        primitives: [
          {
            attributes: primAttrs,
            indices: 1,
            material: 0,
            mode: 4, // TRIANGLES
            extensions: {
              KHR_draco_mesh_compression: {
                bufferView: 0,
                attributes: dracoAttrs,
              },
            },
          },
        ],
      },
    ],
    buffers: [{ byteLength: binData.byteLength }],
    bufferViews,
    accessors,
  };
  if (images.length > 0) {
    gltf.images = images;
    gltf.textures = gltfTextures;
    gltf.samplers = [{ magFilter: 9729, minFilter: 9987, wrapS: 10497, wrapT: 10497 }];
  }

  const jsonRaw = new TextEncoder().encode(JSON.stringify(gltf));
  const jsonPad = pad4(jsonRaw.byteLength);
  const jsonLen = jsonRaw.byteLength + jsonPad;
  const binLen = binData.byteLength;
  const totalLen = 12 + 8 + jsonLen + 8 + binLen;

  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true); // 'glTF'
  dv.setUint32(4, 2, true);          // version 2
  dv.setUint32(8, totalLen, true);

  let offset = 12;
  dv.setUint32(offset, jsonLen, true);
  dv.setUint32(offset + 4, 0x4e4f534a, true); // 'JSON'
  out.set(jsonRaw, offset + 8);
  for (let i = 0; i < jsonPad; i++) out[offset + 8 + jsonRaw.byteLength + i] = 0x20;
  offset += 8 + jsonLen;

  dv.setUint32(offset, binLen, true);
  dv.setUint32(offset + 4, 0x004e4942, true); // 'BIN\0'
  out.set(binData, offset + 8);
  return out;
}

async function gzipBytes(data: Uint8Array): Promise<Blob | null> {
  if (typeof CompressionStream === 'undefined') return null;
  const copy = new Uint8Array(data.byteLength);
  copy.set(data);
  const stream = new Blob([copy]).stream().pipeThrough(new CompressionStream('gzip'));
  return new Response(stream).blob();
}

/** Compress the active LoadedMesh using Draco (GLB KHR_draco_mesh_compression) + Gzip! */
async function compressLoadedMeshDracoGzip(
  mesh: LoadedMesh,
  fallbackLocalFile: File | null,
): Promise<CompressedPayload> {
  const asciiBase = (mesh.name || 'hair_mesh')
    .replace(/\.[^.]+$/, '')
    .replace(/[^a-zA-Z0-9._-]+/g, '_')
    .replace(/^_+|_+$/g, '');
  const baseName = /[a-zA-Z0-9]/.test(asciiBase) ? asciiBase : 'hair_mesh';
  const rawEstimate =
    fallbackLocalFile?.size ??
    (mesh.positions.byteLength +
      mesh.indices.byteLength +
      (mesh.normals?.byteLength ?? 0) +
      (mesh.vertexUv?.byteLength ?? 0));

  try {
    const vCount = mesh.vertexCount;
    const posYup = new Float32Array(vCount * 3);
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    // Convert Blender Z-up (x, y, z) -> glTF Y-up (x, z, -y) for exact Blender/glTF round-trip
    for (let i = 0; i < vCount; i++) {
      const o = i * 3;
      const x = mesh.positions[o];
      const y = mesh.positions[o + 2];
      const z = -mesh.positions[o + 1];
      posYup[o] = x;
      posYup[o + 1] = y;
      posYup[o + 2] = z;
      if (x < minX) minX = x; if (y < minY) minY = y; if (z < minZ) minZ = z;
      if (x > maxX) maxX = x; if (y > maxY) maxY = y; if (z > maxZ) maxZ = z;
    }

    let normYup: Float32Array | null = null;
    if (mesh.normals && mesh.normals.length === vCount * 3) {
      normYup = new Float32Array(vCount * 3);
      for (let i = 0; i < vCount; i++) {
        const o = i * 3;
        normYup[o] = mesh.normals[o];
        normYup[o + 1] = mesh.normals[o + 2];
        normYup[o + 2] = -mesh.normals[o + 1];
      }
    }

    let uvFlip: Float32Array | null = null;
    if (mesh.vertexUv && mesh.vertexUv.length === vCount * 2) {
      uvFlip = new Float32Array(vCount * 2);
      for (let i = 0; i < vCount; i++) {
        uvFlip[i * 2] = mesh.vertexUv[i * 2];
        uvFlip[i * 2 + 1] = 1.0 - mesh.vertexUv[i * 2 + 1];
      }
    }

    const [{ dracoBytes, dracoAttrs }, baseColorImg, normalImg] = await Promise.all([
      encodeDracoInWorker(vCount, mesh.triangleCount, posYup, mesh.indices, normYup, uvFlip),
      compressRgbaTextureForGlb(mesh.baseColorTex, 1024, 0.78),
      compressRgbaTextureForGlb(mesh.normalTex, 512, 0.82),
    ]);

    const glbBytes = buildDracoGlb(
      baseName,
      dracoBytes,
      vCount,
      mesh.triangleCount * 3,
      [minX, minY, minZ],
      [maxX, maxY, maxZ],
      dracoAttrs,
      {
        baseColorLinear: mesh.baseColorLinear,
        baseColorImg,
        normalImg,
      },
    );

    const texCodec = baseColorImg?.mimeType === 'image/webp' || normalImg?.mimeType === 'image/webp'
      ? 'WebP'
      : baseColorImg || normalImg
        ? 'JPEG'
        : '';
    const gzBlob = await gzipBytes(glbBytes);
    if (gzBlob && gzBlob.size < glbBytes.byteLength * 0.98) {
      const gzFile = new File([gzBlob], `${baseName}_draco.glb.gz`, { type: 'application/gzip' });
      return {
        file: gzFile,
        originalSize: rawEstimate,
        compressedSize: gzFile.size,
        method: texCodec ? `Draco+${texCodec}+Gzip` : 'Draco+Gzip',
      };
    }

    const glbCopy = new Uint8Array(glbBytes.byteLength);
    glbCopy.set(glbBytes);
    const glbFile = new File([glbCopy], `${baseName}_draco.glb`, { type: 'model/gltf-binary' });
    return {
      file: glbFile,
      originalSize: rawEstimate,
      compressedSize: glbFile.size,
      method: texCodec ? `Draco+${texCodec}` : 'Draco',
    };
  } catch (err) {
    recordLog('feedback', `Draco encode fallback to Gzip: ${err instanceof Error ? err.message : String(err)}`, 'warn');
    if (fallbackLocalFile) {
      const buf = new Uint8Array(await fallbackLocalFile.arrayBuffer());
      const gzBlob = await gzipBytes(buf);
      if (gzBlob && gzBlob.size < fallbackLocalFile.size * 0.96) {
        const gzFile = new File([gzBlob], `${fallbackLocalFile.name}.gz`, { type: 'application/gzip' });
        return {
          file: gzFile,
          originalSize: fallbackLocalFile.size,
          compressedSize: gzFile.size,
          method: 'Gzip',
        };
      }
      return {
        file: fallbackLocalFile,
        originalSize: fallbackLocalFile.size,
        compressedSize: fallbackLocalFile.size,
        method: 'Original',
      };
    }
    throw err;
  }
}

function canvasToBlob(canvas: HTMLCanvasElement, mime: string, quality: number): Promise<Blob | null> {
  return new Promise((resolve) => canvas.toBlob((b) => resolve(b), mime, quality));
}

/** Compress 6-view render canvas: prefers native AVIF when supported by browser, else WebP, else JPEG. */
async function compressSixViewCanvas(canvas: HTMLCanvasElement): Promise<{ file: File; method: string } | null> {
  const tryEncode = async (mime: string, ext: string, method: string, quality: number) => {
    const blob = await canvasToBlob(canvas, mime, quality);
    if (blob && blob.size > 0 && blob.type === mime) {
      return { blob, ext, method };
    }
    return null;
  };

  let res =
    (await tryEncode('image/avif', '.avif', 'AVIF', 0.68)) ??
    (await tryEncode('image/webp', '.webp', 'WebP', 0.80)) ??
    (await tryEncode('image/jpeg', '.jpg', 'JPEG', 0.80));
  if (!res) return null;
  if (res.blob.size > MAX_IMAGE_BYTES) {
    res = (await tryEncode(res.blob.type, res.ext, res.method, 0.62)) ?? res;
  }
  const file = new File([res.blob], `six_views${res.ext}`, { type: res.blob.type });
  return { file, method: res.method };
}

export interface FeedbackModalController {
  open: (overrideCategory?: FeedbackCategory) => void;
  close: () => void;
}

export function initFeedbackModal(getContext: () => FeedbackContextSnapshot): FeedbackModalController {
  const triggerBtn = document.getElementById('btn-feedback-open') as HTMLButtonElement | null;
  const triggerLabel = document.getElementById('btn-feedback-label');
  const overlay = document.getElementById('feedback-modal');
  const kickerEl = document.getElementById('feedback-kicker');
  const titleEl = document.getElementById('feedback-title');
  const subtitleEl = document.getElementById('feedback-subtitle');
  const closeBtn = document.getElementById('feedback-close') as HTMLButtonElement | null;
  const formEl = document.getElementById('feedback-form') as HTMLFormElement | null;
  const categoryLabelEl = document.getElementById('feedback-category-label');
  const categorySelect = document.getElementById('feedback-category') as HTMLSelectElement | null;
  const descLabelEl = document.getElementById('feedback-desc-label');
  const descOptEl = document.getElementById('feedback-desc-opt');
  const descInput = document.getElementById('feedback-message') as HTMLTextAreaElement | null;

  const assetsBox = document.getElementById('feedback-consent-assets-box');
  const chkAssets = document.getElementById('chk-feedback-assets') as HTMLInputElement | null;
  const assetsTitleEl = document.getElementById('feedback-consent-assets-title');
  const assetsSubEl = document.getElementById('feedback-consent-assets-sub');

  const chkDevice = document.getElementById('chk-feedback-device') as HTMLInputElement | null;
  const deviceTitleEl = document.getElementById('feedback-consent-device-title');
  const deviceSubEl = document.getElementById('feedback-consent-device-sub');
  const landingNoteEl = document.getElementById('feedback-landing-note');

  const statusEl = document.getElementById('feedback-status');
  const submitBtn = document.getElementById('feedback-submit') as HTMLButtonElement | null;

  if (!overlay || !formEl || !categorySelect || !descInput || !submitBtn) {
    return { open: () => {}, close: () => {} };
  }

  let isOpen = false;
  let busyPhase: 'idle' | 'compressing' | 'submitting' = 'idle';
  let activeSnapshot: FeedbackContextSnapshot | null = null;

  const isBuiltInSampleCtx = (ctx: FeedbackContextSnapshot): boolean =>
    Boolean(ctx.activeSampleId && !ctx.lastLocalFile);

  const setStatusMsg = (type: 'error' | 'success' | 'info' | null, text = '') => {
    if (!statusEl) return;
    if (!type) {
      statusEl.textContent = '';
      statusEl.className = 'feedback-status hidden';
      return;
    }
    statusEl.textContent = text;
    statusEl.className = `feedback-status ${type}`;
  };

  const syncSubmitButton = () => {
    const copy = COPY[getLang()];
    const ctx = activeSnapshot ?? getContext();
    submitBtn.disabled = busyPhase !== 'idle';
    submitBtn.textContent =
      busyPhase === 'compressing'
        ? (isBuiltInSampleCtx(ctx) ? copy.compressingViewsOnlyBtn : copy.compressingBtn)
        : busyPhase === 'submitting'
          ? copy.submittingBtn
          : copy.submitBtn;
  };

  const renderCopy = () => {
    const lang = getLang();
    const copy = COPY[lang];
    const ctx = activeSnapshot ?? getContext();
    const isStudio = ctx.stage === 'studio';

    if (triggerLabel) {
      triggerLabel.textContent = pickLang({ zh: '反馈', en: 'Feedback', ja: 'フィードバック', ko: '피드백' });
    }
    if (triggerBtn) {
      triggerBtn.title = pickLang({
        zh: '提交问题反馈',
        en: 'Send feedback or report an issue',
        ja: 'フィードバックを送信・不具合を報告',
        ko: '피드백 보내기 또는 문제 신고',
      });
    }
    if (kickerEl) kickerEl.textContent = copy.kicker;
    if (titleEl) titleEl.textContent = copy.title;
    if (subtitleEl) subtitleEl.textContent = isStudio ? copy.subtitleStudio : copy.subtitleLanding;
    if (closeBtn) closeBtn.setAttribute('aria-label', copy.closeAria);
    if (categoryLabelEl) categoryLabelEl.textContent = copy.categoryLabel;

    const prevCat = categorySelect.value as FeedbackCategory;
    categorySelect.innerHTML = '';
    for (const opt of copy.categories) {
      const o = document.createElement('option');
      o.value = opt.value;
      o.textContent = opt.label;
      categorySelect.appendChild(o);
    }
    if (prevCat && copy.categories.some((c) => c.value === prevCat)) {
      categorySelect.value = prevCat;
    }

    if (descLabelEl) descLabelEl.textContent = copy.descLabel;
    if (descOptEl) descOptEl.textContent = copy.optionalTag;
    descInput.placeholder = copy.descPlaceholder;

    if (assetsBox) assetsBox.classList.toggle('hidden', !isStudio);
    if (landingNoteEl) {
      landingNoteEl.classList.toggle('hidden', isStudio);
      landingNoteEl.textContent = copy.landingNote;
    }

    const isBuiltInSample = isBuiltInSampleCtx(ctx);
    if (assetsTitleEl) {
      if (isBuiltInSample && ctx.activeSampleId) {
        assetsTitleEl.textContent = `${copy.consentAssetsSampleTitle} · ${copy.sampleReadyFmt(ctx.activeSampleId)}`;
      } else {
        const meshSuffix = ctx.sourceMesh ? ` · ${copy.modelReadyFmt(ctx.sourceMesh.name, ctx.sourceMesh.triangleCount)}` : '';
        assetsTitleEl.textContent = `${copy.consentAssetsTitle}${meshSuffix}`;
      }
    }
    if (assetsSubEl) {
      assetsSubEl.textContent = isBuiltInSample ? copy.consentAssetsSampleSub : copy.consentAssetsSub;
    }
    if (deviceTitleEl) deviceTitleEl.textContent = copy.consentDeviceTitle;
    if (deviceSubEl) deviceSubEl.textContent = copy.consentDeviceSub;

    syncSubmitButton();
  };

  const open = (overrideCategory?: FeedbackCategory) => {
    const ctx = getContext();
    activeSnapshot = ctx;
    setStatusMsg(null);

    if (chkAssets) chkAssets.checked = true;
    if (chkDevice) chkDevice.checked = true;

    renderCopy();
    const pick = overrideCategory ?? ctx.suggestedCategory;
    if (pick) categorySelect.value = pick;

    isOpen = true;
    overlay.classList.remove('hidden');
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        overlay.classList.add('open');
      });
    });
  };

  const close = () => {
    if (!isOpen || busyPhase !== 'idle') return;
    isOpen = false;
    overlay.classList.remove('open');
    window.setTimeout(() => {
      if (!isOpen) overlay.classList.add('hidden');
    }, 220);
  };

  triggerBtn?.addEventListener('click', () => open());
  closeBtn?.addEventListener('click', close);
  overlay.addEventListener('click', (e) => {
    if (e.target === overlay) close();
  });
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && isOpen) close();
  });

  formEl.addEventListener('submit', async (e) => {
    e.preventDefault();
    if (busyPhase !== 'idle') return;
    const copy = COPY[getLang()];
    const ctx = activeSnapshot ?? getContext();
    const isStudio = ctx.stage === 'studio';
    const isBuiltInSample = isBuiltInSampleCtx(ctx);
    const allowAssets = isStudio && Boolean(chkAssets?.checked);
    const allowDevice = Boolean(chkDevice?.checked);

    setStatusMsg(null);

    let compressedModel: CompressedPayload | null = null;
    let compressedRender: { file: File; method: string } | null = null;

    if (allowAssets) {
      busyPhase = 'compressing';
      syncSubmitButton();
      try {
        const shouldUploadModel = Boolean(ctx.sourceMesh && !isBuiltInSample);
        const [renderResult, modelResult] = await Promise.all([
          ctx.captureRenderCanvas().then((c) => (c ? compressSixViewCanvas(c) : null)).catch(() => null),
          shouldUploadModel && ctx.sourceMesh
            ? compressLoadedMeshDracoGzip(ctx.sourceMesh, ctx.lastLocalFile).catch((err) => {
                recordLog('feedback', `Model compression failed: ${err instanceof Error ? err.message : String(err)}`, 'error');
                return null;
              })
            : Promise.resolve(null),
        ]);
        compressedRender = renderResult;
        compressedModel = modelResult;
        if (compressedModel && compressedModel.compressedSize > MAX_MODEL_BYTES) {
          busyPhase = 'idle';
          syncSubmitButton();
          setStatusMsg('error', copy.errModelTooLarge);
          return;
        }
      } catch (err) {
        recordLog('feedback', `Asset capture failed: ${err instanceof Error ? err.message : String(err)}`, 'error');
      }
    }

    busyPhase = 'submitting';
    syncSubmitButton();

    try {
      const fd = new FormData();
      fd.append('category', categorySelect.value || 'solve_error');
      fd.append('message', descInput.value.trim());

      const meta: Record<string, unknown> = {
        stage: ctx.stage,
        coreVersion: CORE_VERSION,
        webVersion: WEB_VERSION,
        lang: getLang(),
        consentAssets: allowAssets,
        consentDeviceAndLogs: allowDevice,
        activeSampleId: isStudio ? ctx.activeSampleId : null,
        hasSolvedGroom: isStudio ? ctx.hasSolvedGroom : false,
      };

      if (allowAssets) {
        meta.sourceMesh = ctx.sourceMesh
          ? {
              name: ctx.sourceMesh.name,
              vertexCount: ctx.sourceMesh.vertexCount,
              triangleCount: ctx.sourceMesh.triangleCount,
              diagnostics: ctx.sourceMesh.diagnostics ?? null,
            }
          : null;
        meta.modelCompression = compressedModel
          ? {
              name: compressedModel.file.name,
              originalSize: compressedModel.originalSize,
              compressedSize: compressedModel.compressedSize,
              method: compressedModel.method,
            }
          : isBuiltInSample
            ? {
                skipped: true,
                reason: 'builtin_sample',
                sampleId: ctx.activeSampleId,
              }
            : null;
        meta.renderSnapshot = compressedRender
          ? {
              name: compressedRender.file.name,
              size: compressedRender.file.size,
              method: compressedRender.method,
              layout: '6-view-3x2',
            }
          : null;
      }

      if (allowDevice) {
        meta.url = window.location.href;
        meta.device = collectDeviceInfo(ctx.gpuInfo);
        meta.solveParams = isStudio ? (ctx.solveParams ?? null) : null;
        meta.lastErrorKind = ctx.lastErrorKind;
        meta.lastErrorRaw = ctx.lastErrorRaw;
        meta.logs = getRecentLogs();
      }

      fd.append('meta', JSON.stringify(meta));
      if (allowAssets && compressedModel) {
        fd.append('model', compressedModel.file, compressedModel.file.name);
      }
      if (allowAssets && compressedRender) {
        fd.append('image', compressedRender.file, compressedRender.file.name);
      }

      const res = await fetch(FEEDBACK_ENDPOINT, { method: 'POST', body: fd });
      const data = await res.json().catch(() => ({ ok: false, error: `HTTP ${res.status}` }));
      if (!res.ok || !data?.ok) {
        throw new Error(data?.error || `HTTP ${res.status}`);
      }

      setStatusMsg('success', copy.successMsg);
      descInput.value = '';
      window.setTimeout(() => {
        busyPhase = 'idle';
        syncSubmitButton();
        close();
      }, 1400);
      return;
    } catch (err) {
      setStatusMsg('error', `${copy.errSubmitFailed} (${err instanceof Error ? err.message : String(err)})`);
    }
    busyPhase = 'idle';
    syncSubmitButton();
  });

  renderCopy();
  onLangChange(renderCopy);

  try {
    if (new URLSearchParams(window.location.search).get('modal') === 'feedback') {
      open();
    }
  } catch {
    // ignore
  }

  return { open, close };
}
