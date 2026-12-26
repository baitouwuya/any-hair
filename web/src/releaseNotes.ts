import { getLang, onLangChange, type Lang } from './i18n';

/**
 * Native C++ / DLL core & Blender add-on version.
 * Bumping CORE_VERSION opens the full release-notes modal for returning users.
 */
export const CORE_VERSION = '1.4.2';

/**
 * WebGPU Studio frontend version using date-time (YYYY.MM.DD-HHmm).
 * Bumping WEB_VERSION alone (while CORE_VERSION stays unchanged) shows a brief
 * auto-dismissing frosted capsule at the top instead of blocking with a full modal.
 */
export const WEB_VERSION = '2026.12.27-0145';

/** Backward-compatible alias for the main core version. */
export const APP_VERSION = CORE_VERSION;

export const CORE_VERSION_STORAGE_KEY = 'anyhair_seen_core_version';
export const WEB_VERSION_STORAGE_KEY = 'anyhair_seen_web_version';
const LEGACY_VERSION_STORAGE_KEY = 'anyhair_seen_version';

const WEB_PILL_DURATION_MS = 6000;

export type ReleaseModalMode = 'welcome' | 'changelog';
export type ReleasePreviewMode = ReleaseModalMode | 'web';

interface ReleaseHighlight {
  badge: string;
  title: string;
  desc: string;
}

interface ReleaseCopy {
  kicker: string;
  title: string;
  subtitle: string;
  items: ReleaseHighlight[];
  noticeLabel: string;
  noticeText: string;
  noticeLinkText: string;
  cta: string;
  closeAria: string;
}

interface WebUpdatePillCopy {
  badge: string;
  summary: string;
  closeAria: string;
}

const GITHUB_URL = 'https://github.com/baitouwuya/any-hair';

const WELCOME_COPY: Record<Lang, ReleaseCopy> = {
  zh: {
    kicker: `AnyHair Core · v${CORE_VERSION}`,
    title: '欢迎使用 AnyHair WebGPU Studio',
    subtitle: '浏览器端零门槛发块转三维体积毛发工作台，基于原生 C++20 多线程内核与 WebGPU 实时渲染。',
    items: [
      {
        badge: '01',
        title: '实体发块一键转立体毛发',
        desc: '导入 Tripo AI / ZBrush / Blender 实体发块网格（.glb / .gltf / .obj），自动拟合头皮并生成多层级三维发丝，支持最高 500 万面模型。',
      },
      {
        badge: '02',
        title: '实时 GPU 造型与物理预览',
        desc: '支持 60 FPS 调节子发密度、粗细、聚束、碎发与 PBR 发丝着色（含实时 3D 自遮蔽 Self-AO），并内置 XPBD 甩头惯性晃动预览。',
      },
      {
        badge: '03',
        title: '一键导出多引擎毛发资产',
        desc: '支持导出 Unreal / Blender Alembic (.abc)、绑定头皮 (.obj) 及 Maya XGen 完整导入包 (.zip)。点击悬浮案例或中央 + 即可开始。',
      },
    ],
    noticeLabel: '温馨提示',
    noticeText:
      'Web 版受浏览器显存、WebGPU 驱动与沙箱性能限制，部分设备或复杂模型可能出现无法运行、解算异常或毛发不完整/破损等问题；追求最佳稳定度与解算质量，推荐使用原生 Blender 插件：',
    noticeLinkText: '获取 Blender 插件 ↗',
    cta: '开始体验',
    closeAria: '关闭欢迎弹窗',
  },
  en: {
    kicker: `AnyHair Core · v${CORE_VERSION}`,
    title: 'Welcome to AnyHair WebGPU Studio',
    subtitle: 'Zero-setup browser studio converting sculpted 3D hair meshes into volumetric strand grooms via C++20 WASM & WebGPU.',
    items: [
      {
        badge: '01',
        title: 'Sculpted Mesh to Volumetric Groom',
        desc: 'Drop solid hair blocks from Tripo AI, ZBrush, or Blender (.glb / .gltf / .obj) to fit a scalp and trace layered 3D strands — up to 5M triangles.',
      },
      {
        badge: '02',
        title: 'Real-Time GPU Grooming & Physics',
        desc: 'Tune children, density, clumping, flyaways, and physical hair shading (with real-time 3D Self-AO) at 60 FPS, plus interactive XPBD head-shake physics.',
      },
      {
        badge: '03',
        title: 'Production Asset Export',
        desc: 'Export Unreal / Blender Alembic (.abc), binding scalp (.obj), and Maya XGen bundles (.zip). Click any floating sample or the center + to begin.',
      },
    ],
    noticeLabel: 'Note',
    noticeText:
      'Due to browser WebGPU, VRAM, and WASM sandbox limits, some devices or heavy meshes may fail to run or produce incomplete/fragmented strands. For full stability and production quality, use the native Blender add-on:',
    noticeLinkText: 'Get Blender Add-on ↗',
    cta: 'Get Started',
    closeAria: 'Close welcome dialog',
  },
  ja: {
    kicker: `AnyHair Core · v${CORE_VERSION}`,
    title: 'AnyHair WebGPU Studio へようこそ',
    subtitle: 'ネイティブ C++20 マルチスレッド WASM と WebGPU により、3D ヘアメッシュから立体グルームを生成するブラウザスタジオです。',
    items: [
      {
        badge: '01',
        title: 'ソリッド髪メッシュから立体ヘアをワンクリック生成',
        desc: 'Tripo AI / ZBrush / Blender のヘアメッシュ（.glb / .gltf / .obj）を読み込み、頭皮フィットから多層 3D ストランドを自動生成（最大 500 万面対応）。',
      },
      {
        badge: '02',
        title: 'リアルタイム GPU 造形 & 物理プレビュー',
        desc: '60 FPS で子毛密度・太さ・束感・アホ毛・PBR ヘアシェーディング（3D Self-AO 付き）を調整でき、XPBD 物理スウェイも即座に確認できます。',
      },
      {
        badge: '03',
        title: '主要 3D ツールへそのままエクスポート',
        desc: 'Unreal / Blender 用 Alembic (.abc)、バインド頭皮 (.obj)、Maya XGen 一括バンドル (.zip) に対応。サンプルまたは中央の + から開始できます。',
      },
    ],
    noticeLabel: 'ご案内',
    noticeText:
      'Web 版はブラウザの VRAM・WebGPU ドライバ・サンドボックス制限の影響を受けるため、高密度モデルでは不完全な結果や動作不良が起きる場合があります。最高の安定性と品質にはネイティブ Blender アドオンを推奨します：',
    noticeLinkText: 'Blender アドオンを入手 ↗',
    cta: 'はじめる',
    closeAria: 'ウェルカムダイアログを閉じる',
  },
  ko: {
    kicker: `AnyHair Core · v${CORE_VERSION}`,
    title: 'AnyHair WebGPU Studio에 오신 것을 환영합니다',
    subtitle: '네이티브 C++20 멀티스레드 WASM과 WebGPU로 스컬프팅 헤어 메시를 입체 그룸으로 변환하는 브라우저 스튜디오입니다.',
    items: [
      {
        badge: '01',
        title: '솔리드 헤어 블록을 입체 모발로 원클릭 변환',
        desc: 'Tripo AI / ZBrush / Blender 헤어 메시(.glb / .gltf / .obj)를 불러와 두피 피팅과 다층 3D 모발을 자동 생성합니다(최대 500만 삼각형 지원).',
      },
      {
        badge: '02',
        title: '실시간 GPU 스타일링 및 물리 프리뷰',
        desc: '60 FPS로 자식모 밀도, 굵기, 뭉침, 잔머리 및 PBR 셰이딩(실시간 3D Self-AO 포함)을 조절하고 XPBD 고개 흔들기 물리를 즉시 확인할 수 있습니다.',
      },
      {
        badge: '03',
        title: '주요 엔진용 에셋 즉시 내보내기',
        desc: 'Unreal / Blender Alembic(.abc), 바인딩 두피(.obj), Maya XGen 패키지(.zip) 내보내기를 지원합니다. 샘플 또는 중앙 + 버튼을 눌러 시작하세요.',
      },
    ],
    noticeLabel: '안내',
    noticeText:
      '웹 버전은 브라우저 VRAM, WebGPU 드라이버 및 샌드박스 제약으로 인해 일부 기기나 대용량 모델에서 오류가 발생할 수 있습니다. 최상의 안정성과 품질을 원하시면 네이티브 Blender 애드온을 권장합니다:',
    noticeLinkText: 'Blender 애드온 받기 ↗',
    cta: '시작하기',
    closeAria: '환영 창 닫기',
  },
};

const CHANGELOG_COPY: Record<Lang, ReleaseCopy> = {
  zh: {
    kicker: `核心更新 · v${CORE_VERSION}`,
    title: `AnyHair 核心已更新至 v${CORE_VERSION}`,
    subtitle: '本次小版本全面升级引导线求解与 Maya XGen Classic 导发质量，并扩展原生 D3D11 GPU 加速与 Cycles GPU 自动开启：',
    items: [
      {
        badge: '导发',
        title: '引导线全链路重构 & Maya XGen Classic 导发质量飞跃',
        desc: '重写引导线弧长归一化、CPU/GPU 容差与 BVH 溢出回放、仿真槽位映射；彻底消除 XGen Ptex 单根微分区、双马尾扎口刺猬扎堆、穿头皮与 >45° 急折，补齐多站点编发三维股瓣引导线抽样。',
      },
      {
        badge: 'GPU',
        title: '原生 D3D11 GPU 加速扩展至 6 阶段 & Blender Cycles GPU 自动开启',
        desc: '新增底层毛囊匹配与落点发射 GPU 计算着色器（单次 BVH4 上传复用，常规发型加速 0.3–1.0 秒），Blender 插件生成时显示 GPU/CPU 耗时并在可用时自动启用 Cycles GPU 渲染。',
      },
      {
        badge: 'MAYA',
        title: '延续 v1.4.1 Maya 四模式导出缩放与防崩溃保护',
        desc: '保留四端统一的 Maya 导出比例（场景单位 / 原始厘米 / 按毛发校准 / 自定义）、实时 cm 高度预览与 Interactive/Classic 面积归一化防 OOM 保护。',
      },
      {
        badge: '文档',
        title: '中英文 README 排版精修 & CLI/MCP 完整导发选项',
        desc: '更新中英文 README 首屏徽章与快速开始，CLI 新增可选 Classic 导发数量与控制点预算参数，全面覆盖桌面端、CLI、MCP 与 WebGPU 四语言体验。',
      },
    ],
    noticeLabel: '温馨提示',
    noticeText:
      'Web 版受浏览器显存、WebGPU 驱动与沙箱性能限制，若遇无法运行、解算异常或毛发不完整/破损，建议使用原生 Blender 插件获得完整算力与最佳效果：',
    noticeLinkText: '获取 Blender 插件 ↗',
    cta: '知道了',
    closeAria: '关闭更新弹窗',
  },
  en: {
    kicker: `Core Update · v${CORE_VERSION}`,
    title: `AnyHair Core Updated to v${CORE_VERSION}`,
    subtitle: 'v1.4.2 overhauls the guide curve pipeline and Maya XGen Classic guide quality, expands native D3D11 GPU acceleration to 6 stages, and auto-enables Cycles GPU:',
    items: [
      {
        badge: 'GUIDES',
        title: 'Guide Curve Pipeline Overhaul & XGen Classic Guide Quality',
        desc: 'Unifies guide arc-length normalization, CPU/GPU tolerances, BVH stack overflow replay, and simulation slot mapping; eliminates XGen Ptex singleton fragments, ponytail tie clumping, scalp penetrations, and >45° kinks while adding multi-station braid lobe sampling.',
      },
      {
        badge: 'GPU',
        title: '6-Stage Native D3D11 GPU Acceleration & Auto Cycles GPU',
        desc: 'Expands D3D11 compute shaders to undercoat follicle matching and settle launch trials with single BVH4 upload reuse (0.3–1.0 s faster on standard meshes), reports GPU/CPU stats in Blender, and auto-selects Cycles GPU when enabled.',
      },
      {
        badge: 'MAYA',
        title: 'Builds on v1.4.1 4-Mode Maya Scale & Loader Crash Protection',
        desc: 'Keeps unified Maya scale modes (Scene / Raw cm / Groom calibration / Custom), live cm height preview, and Interactive/Classic area-normalized OOM protection across all surfaces.',
      },
      {
        badge: 'DOCS',
        title: 'Refreshed Bilingual READMEs & Optional CLI XGen Budgets',
        desc: 'Updates English & Chinese READMEs with cleaner badges and quickstart guides, and adds opt-in Classic guide/CV budgets to standalone CLI exports.',
      },
    ],
    noticeLabel: 'Note',
    noticeText:
      'Because browser WebGPU, VRAM, and WASM sandboxes have hardware limits, if you hit startup errors or incomplete/fragmented strands, we recommend solving with the native Blender add-on:',
    noticeLinkText: 'Get Blender Add-on ↗',
    cta: 'Got It',
    closeAria: 'Close release notes dialog',
  },
  ja: {
    kicker: `コア更新 · v${CORE_VERSION}`,
    title: `AnyHair コアを v${CORE_VERSION} へ更新しました`,
    subtitle: 'v1.4.2 ではガイドカーブ全工程と Maya XGen Classic ガイド品質を大幅強化し、ネイティブ D3D11 GPU 6 段階高速化と Cycles GPU 自動切替を追加しました：',
    items: [
      {
        badge: 'ガイド',
        title: 'ガイドライン全工程刷新 & Maya XGen Classic 品質向上',
        desc: '弧長正規化・CPU/GPU 誤差統一・BVH 溢れ再評価を整備し、XGen Ptex 微細断片・結び目集中・頭皮貫通・>45° 急折を解消。編み込み多地点サンプリングも補完しました。',
      },
      {
        badge: 'GPU',
        title: 'ネイティブ D3D11 GPU 6 段階高速化 & Cycles GPU 自動有効化',
        desc: 'アンダーコート毛根照合と発射試行を D3D11 コンピュートシェーダーへ拡張（BVH4 単一アップロード再利用）。Blender で GPU/CPU 統計を表示し Cycles GPU を自動選択します。',
      },
      {
        badge: 'MAYA',
        title: 'v1.4.1 の Maya 4 種倍率モードとクラッシュ防止を継承',
        desc: '4 種の Maya 書き出し倍率・リアルタイム全高プレビュー・Interactive/Classic 面積正規化 OOM ガードを全環境で維持しています。',
      },
      {
        badge: '改善',
        title: 'README 刷新 & CLI XGen ガイド数/CV 上限オプション',
        desc: '英中 README の構成とクイックスタートを刷新し、CLI の Classic XGen 書き出しに任意ガイド数・CV 数制限を追加しました。',
      },
    ],
    noticeLabel: 'ご案内',
    noticeText:
      'Web 版にはブラウザの WebGPU / VRAM / WASM 制限があります。起動エラーや複雑なモデルの計算にはネイティブ Blender アドオンのご利用をおすすめします：',
    noticeLinkText: 'Blender アドオンを入手 ↗',
    cta: '了解',
    closeAria: '更新情報を閉じる',
  },
  ko: {
    kicker: `코어 업데이트 · v${CORE_VERSION}`,
    title: `AnyHair 코어가 v${CORE_VERSION}(으)로 업데이트되었습니다`,
    subtitle: 'v1.4.2는 가이드 커브 파이프라인과 Maya XGen Classic 가이드 품질을 전면 개선하고, 네이티브 D3D11 GPU 6단계 가속과 Cycles GPU 자동 활성화를 제공합니다:',
    items: [
      {
        badge: '가이드',
        title: '가이드 커브 전면 개편 및 Maya XGen Classic 품질 향상',
        desc: '호 길이 정규화·CPU/GPU 오차 정렬·BVH 오버플로 재실행을 통합하고, XGen Ptex 미세 조각·포니테일 뭉침·두피 관통·>45° 급꺾임을 해소했으며 땋은 머리 다지점 샘플링을 보완했습니다.',
      },
      {
        badge: 'GPU',
        title: '네이티브 D3D11 GPU 6단계 가속 및 Cycles GPU 자동 활성화',
        desc: '언더코트 모근 매칭과 발사 탐색을 D3D11 컴퓨트 셰이더로 확장하고(BVH4 단일 업로드 재사용), Blender에서 GPU/CPU 통계를 표시하며 Cycles GPU를 자동 선택합니다.',
      },
      {
        badge: 'MAYA',
        title: 'v1.4.1 Maya 4가지 배율 모드 및 크래시 방지 기능 유지',
        desc: '전 플랫폼 Maya 4가지 내보내기 배율, 실시간 cm 높이 미리보기 및 Interactive/Classic 면적 기준 OOM 방지를 그대로 제공합니다.',
      },
      {
        badge: '문서',
        title: 'README 개편 및 CLI XGen 가이드/CV 예산 옵션 추가',
        desc: '영/중 README 배지와 빠른 시작 가이드를 정돈하고 독립 CLI Classic XGen 내보내기에 선택적 가이드/CV 수 제한을 추가했습니다.',
      },
    ],
    noticeLabel: '안내',
    noticeText:
      '웹 버전은 브라우저 WebGPU, VRAM 및 WASM 샌드박스 한계가 있습니다. 실행 오류나 대용량 모델 계산 시 네이티브 Blender 애드온 사용을 권장합니다:',
    noticeLinkText: 'Blender 애드온 받기 ↗',
    cta: '확인',
    closeAria: '업데이트 안내 닫기',
  },
};

const WEB_UPDATE_COPY: Record<Lang, WebUpdatePillCopy> = {
  zh: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web 端已升级至 v1.4.2：引导线全链路与 Maya XGen Classic 导发质量大幅升级（零 Ptex 碎片/零穿头皮/多站点编发抽样）',
    closeAria: '关闭 Web 更新提示',
  },
  en: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web updated to v1.4.2: Guide curve pipeline & Maya XGen Classic guide quality overhaul (zero Ptex fragments/penetrations, multi-station braid sampling)',
    closeAria: 'Dismiss web update notice',
  },
  ja: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web 版を v1.4.2 へ更新：ガイドカーブ全工程と Maya XGen Classic ガイド品質を大幅強化（Ptex 断片・貫通ゼロ＆編み込み多地点抽出）',
    closeAria: 'Web 更新通知を閉じる',
  },
  ko: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web v1.4.2 업데이트: 가이드 커브 파이프라인 및 Maya XGen Classic 가이드 품질 전면 개선(Ptex 조각·관통 0 및 땋은 머리 다지점 샘플링)',
    closeAria: '웹 업데이트 알림 닫기',
  },
};

function readStorage(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeStorage(key: string, value: string): void {
  try {
    localStorage.setItem(key, value);
  } catch {
    // ignore storage quota/privacy mode errors
  }
}

function readStoredVersions(): { core: string | null; web: string | null } {
  const legacy = readStorage(LEGACY_VERSION_STORAGE_KEY);
  return {
    core: readStorage(CORE_VERSION_STORAGE_KEY) ?? legacy,
    web: readStorage(WEB_VERSION_STORAGE_KEY) ?? legacy,
  };
}

function markCoreAndWebSeen(): void {
  writeStorage(CORE_VERSION_STORAGE_KEY, CORE_VERSION);
  writeStorage(WEB_VERSION_STORAGE_KEY, WEB_VERSION);
  writeStorage(LEGACY_VERSION_STORAGE_KEY, CORE_VERSION);
}

function markWebSeen(): void {
  writeStorage(WEB_VERSION_STORAGE_KEY, WEB_VERSION);
}

function showWebUpdatePill(isPreview: boolean): void {
  const pill = document.getElementById('web-update-pill');
  const badgeEl = document.getElementById('web-update-badge');
  const textEl = document.getElementById('web-update-text');
  const closeBtn = document.getElementById('web-update-close') as HTMLButtonElement | null;
  const barEl = document.getElementById('web-update-bar');
  if (!pill || !badgeEl || !textEl || !closeBtn) return;

  if (!isPreview) {
    markWebSeen();
  }

  const render = () => {
    const copy = WEB_UPDATE_COPY[getLang()];
    badgeEl.textContent = copy.badge;
    textEl.textContent = copy.summary;
    closeBtn.setAttribute('aria-label', copy.closeAria);
  };

  let closed = false;
  let paused = false;
  let remainingMs = WEB_PILL_DURATION_MS;
  let lastTickMs = performance.now();
  let rafId = 0;

  const dismiss = () => {
    if (closed) return;
    closed = true;
    if (rafId) cancelAnimationFrame(rafId);
    pill.classList.remove('open');
    window.setTimeout(() => {
      pill.classList.add('hidden');
    }, 280);
  };

  const tick = (now: number) => {
    if (closed) return;
    const dt = Math.min(100, Math.max(0, now - lastTickMs));
    lastTickMs = now;
    if (!paused) {
      remainingMs = Math.max(0, remainingMs - dt);
      if (barEl) {
        barEl.style.transform = `scaleX(${(remainingMs / WEB_PILL_DURATION_MS).toFixed(4)})`;
      }
      if (remainingMs <= 0) {
        dismiss();
        return;
      }
    }
    rafId = requestAnimationFrame(tick);
  };

  render();
  onLangChange(() => {
    if (!closed) render();
  });

  if (barEl) barEl.style.transform = 'scaleX(1)';
  pill.classList.remove('hidden');
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      pill.classList.add('open');
      lastTickMs = performance.now();
      rafId = requestAnimationFrame(tick);
    });
  });

  pill.addEventListener('mouseenter', () => {
    paused = true;
  });
  pill.addEventListener('mouseleave', () => {
    paused = false;
    lastTickMs = performance.now();
  });
  closeBtn.addEventListener('click', dismiss);
}

export function initReleaseModal(): void {
  let previewOverride: ReleasePreviewMode | null = null;
  try {
    const p = new URLSearchParams(window.location.search).get('modal');
    if (p === 'welcome' || p === 'changelog' || p === 'web') previewOverride = p;
  } catch {
    // ignore URL errors
  }

  const stored = readStoredVersions();

  // Web-only update: show brief auto-dismissing top capsule (unless a core modal is also needed)
  if (previewOverride === 'web') {
    showWebUpdatePill(true);
    return;
  }

  let modalMode: ReleaseModalMode | null = previewOverride;
  let fromCoreVersion: string | null = null;

  if (!modalMode) {
    if (!stored.core) {
      modalMode = 'welcome';
    } else if (stored.core !== CORE_VERSION) {
      modalMode = 'changelog';
      fromCoreVersion = stored.core;
    } else if (stored.web !== WEB_VERSION) {
      showWebUpdatePill(false);
      return;
    }
  } else if (modalMode === 'changelog') {
    fromCoreVersion = stored.core && stored.core !== CORE_VERSION ? stored.core : '0.9.0';
  }

  if (!modalMode) return;

  const overlay = document.getElementById('release-modal');
  const kickerEl = document.getElementById('release-kicker');
  const titleEl = document.getElementById('release-title');
  const subtitleEl = document.getElementById('release-subtitle');
  const listEl = document.getElementById('release-list');
  const noticeEl = document.getElementById('release-notice');
  const ctaBtn = document.getElementById('release-cta') as HTMLButtonElement | null;
  const closeBtn = document.getElementById('release-close') as HTMLButtonElement | null;
  if (!overlay || !kickerEl || !titleEl || !subtitleEl || !listEl || !ctaBtn || !closeBtn) return;

  const activeMode: ReleaseModalMode = modalMode;

  const render = () => {
    const lang = getLang();
    const copy = activeMode === 'welcome' ? WELCOME_COPY[lang] : CHANGELOG_COPY[lang];
    kickerEl.textContent =
      activeMode === 'changelog' && fromCoreVersion
        ? `${copy.kicker} (${fromCoreVersion} → ${CORE_VERSION})`
        : copy.kicker;
    titleEl.textContent = copy.title;
    subtitleEl.textContent = copy.subtitle;
    ctaBtn.textContent = copy.cta;
    closeBtn.setAttribute('aria-label', copy.closeAria);

    listEl.innerHTML = '';
    for (const item of copy.items) {
      const li = document.createElement('li');
      li.className = 'release-item';
      const badge = document.createElement('span');
      badge.className = 'release-item-badge';
      badge.textContent = item.badge;
      const body = document.createElement('div');
      body.className = 'release-item-body';
      const h = document.createElement('div');
      h.className = 'release-item-title';
      h.textContent = item.title;
      const d = document.createElement('div');
      d.className = 'release-item-desc';
      d.textContent = item.desc;
      body.append(h, d);
      li.append(badge, body);
      listEl.appendChild(li);
    }

    if (noticeEl) {
      noticeEl.innerHTML = '';
      const tag = document.createElement('strong');
      tag.className = 'release-notice-label';
      tag.textContent = copy.noticeLabel;
      const text = document.createTextNode(` ${copy.noticeText} `);
      const link = document.createElement('a');
      link.className = 'release-notice-link';
      link.href = GITHUB_URL;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      link.textContent = copy.noticeLinkText;
      noticeEl.append(tag, text, link);
    }
  };

  let closed = false;
  const dismiss = () => {
    if (closed) return;
    closed = true;
    if (!previewOverride) {
      markCoreAndWebSeen();
    }
    overlay.classList.remove('open');
    window.setTimeout(() => {
      overlay.classList.add('hidden');
    }, 220);
  };

  render();
  onLangChange(() => {
    if (!closed) render();
  });

  overlay.classList.remove('hidden');
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      overlay.classList.add('open');
    });
  });

  ctaBtn.addEventListener('click', dismiss);
  closeBtn.addEventListener('click', dismiss);
  overlay.addEventListener('click', (e) => {
    if (e.target === overlay) dismiss();
  });
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !closed) dismiss();
  });
}
