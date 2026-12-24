import { getLang, onLangChange, type Lang } from './i18n';

/**
 * Native C++ / DLL core & Blender add-on version.
 * Bumping CORE_VERSION opens the full release-notes modal for returning users.
 */
export const CORE_VERSION = '1.4.1';

/**
 * WebGPU Studio frontend version using date-time (YYYY.MM.DD-HHmm).
 * Bumping WEB_VERSION alone (while CORE_VERSION stays unchanged) shows a brief
 * auto-dismissing frosted capsule at the top instead of blocking with a full modal.
 */
export const WEB_VERSION = '2026.12.25-0445';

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
    subtitle: '本次小版本重点修复 Maya XGen 导出尺寸比例与防崩溃保护，统一四端缩放选项，并同步 macOS 构建与导出修复：',
    items: [
      {
        badge: 'MAYA',
        title: 'Maya XGen 新增 4 种导出缩放模式与实时高度预览',
        desc: '跨 Blender 插件、WebGPU Studio、CLI 与 MCP 新增「场景单位（米转厘米）」「原始厘米（1:1）」「按毛发校准」「自定义」四种模式，曲线、发丝直径与头皮共用同一换算系数，并实时显示预计总高（cm）。',
      },
      {
        badge: '稳定',
        title: 'Maya 导入脚本单位校验与 XGen 防 OOM 崩溃保护',
        desc: '自动校验 Maya 场景 Y-up 与厘米（cm）单位；Interactive Groom 按头皮面积归一化初始密度并拦截不支持 -density 的超大网格，彻底避免 100× 尺寸失配引发的百万根默认毛发崩溃；同步修复 CLI 版 Maya 脚本路径与分步检查。',
      },
      {
        badge: 'MACOS',
        title: 'macOS 动态库 @loader_path、Cards 运动导出与 APFS 校验修复',
        desc: '修复 macOS 构建的 @loader_path 链接配置、验证 Cards v2 运动数据导出以及 APFS 大小写兼容的 MCP 预览路径检查。',
      },
      {
        badge: '生态',
        title: '延续 v1.4.0 写实发片 v2、多马尾/刘海求解与四语言 WebGPU 体验',
        desc: '完整保留 Realistic Hair Cards v2、多马尾/侧发/刘海发丝求解优化、中/英/日/韩四语支持及开源 GPU XPBD World 物理联动。',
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
    subtitle: 'v1.4.1 resolves Maya XGen export scale mismatches and density-driven crashes across all surfaces, plus macOS build and export fixes:',
    items: [
      {
        badge: 'MAYA',
        title: '4 Maya XGen Export Scale Modes & Live Height Preview',
        desc: 'Adds Scene units (m→cm), Raw cm (1:1), Groom calibration, and Custom cm/unit across Blender Add-on, WebGPU Studio, CLI, and MCP — applying one shared scale to curves, diameters, and scalp with live cm height preview.',
      },
      {
        badge: 'STABILITY',
        title: 'Maya Loader Unit Preflight & XGen Density OOM Protection',
        desc: 'Enforces Y-up & cm units before import, normalizes Interactive Groom initial density by scalp area (blocking unsafe oversized meshes when -density is absent), and fixes CLI Maya loader OBJ path & scene validation.',
      },
      {
        badge: 'MACOS',
        title: 'macOS @loader_path, Cards v2 Motion Export & APFS Checks',
        desc: 'Fixes CMake @loader_path on macOS, verifies Cards v2 motion export, and handles APFS path checks cleanly in MCP preview workflows.',
      },
      {
        badge: 'CORE',
        title: 'Includes v1.4.0 Realistic Cards v2, Strands & 4-Language Studio',
        desc: 'Carries forward Realistic Hair Cards v2, multi-ponytail & bangs strand improvements, ZH/EN/JA/KO localization, and GPU XPBD World physics.',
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
    subtitle: 'v1.4.1 では Maya XGen 書き出しのスケール不整合とクラッシュ対策を全環境へ導入し、macOS 向け修正も反映しました：',
    items: [
      {
        badge: 'MAYA',
        title: 'Maya XGen 4 種の書き出し倍率モード & リアルタイム全高プレビュー',
        desc: 'Blender・WebGPU Studio・CLI・MCP に「シーン単位（m→cm）」「cm のまま（1:1）」「グルームの実寸に合わせる」「カスタム」を追加し、カーブ・太さ・頭皮へ同一倍率を適用します。',
      },
      {
        badge: '安定性',
        title: 'Maya 読込スクリプトの単位検証 & XGen 密度 OOM 防止ガード',
        desc: '読込前に Y-up と cm 単位を検証し、Interactive Groom の初期密度を頭皮面積で正規化（-density 非対応時の巨大メッシュ暴走も遮断）。CLI 用 Maya スクリプトのパス不具合も修正しました。',
      },
      {
        badge: 'MACOS',
        title: 'macOS @loader_path・Cards v2 モーション書き出し・APFS 修正',
        desc: 'macOS 向け CMake @loader_path 設定、Cards v2 モーション出力検証、APFS プレビューパス検証を修正しました。',
      },
      {
        badge: 'コア',
        title: 'v1.4.0 の写実カード v2・発毛改善・4 言語 UI を継承',
        desc: 'Realistic Hair Cards v2、マルチポニーテール/前髪ストランド改善、4 言語ローカライズ、GPU XPBD World 連携をそのまま引き継ぎます。',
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
    subtitle: 'v1.4.1은 전 플랫폼 Maya XGen 내보내기 배율 불일치 및 크래시 방지 가드와 macOS 빌드·내보내기 수정을 포함합니다:',
    items: [
      {
        badge: 'MAYA',
        title: 'Maya XGen 4가지 내보내기 배율 모드 및 실시간 높이 미리보기',
        desc: 'Blender 애드온·WebGPU Studio·CLI·MCP에 장면 단위(m→cm), cm 그대로(1:1), 그룸 실측 크기, 사용자 지정 모드를 추가해 커브·굵기·두피에 동일 배율을 적용합니다.',
      },
      {
        badge: '안정성',
        title: 'Maya 로더 단위 검사 및 XGen 밀도 OOM 크래시 방지',
        desc: '가져오기 전 Y-up·cm 단위를 검증하고 Interactive Groom 초기 밀도를 두피 면적 기준으로 안전 정규화하며, CLI Maya 로더의 경로·검증 버그를 수정했습니다.',
      },
      {
        badge: 'MACOS',
        title: 'macOS @loader_path, Cards v2 모션 내보내기 및 APFS 수정',
        desc: 'macOS CMake @loader_path 설정, Cards v2 모션 내보내기 검증 및 APFS MCP 프리뷰 경로 검사를 수정했습니다.',
      },
      {
        badge: '코어',
        title: 'v1.4.0 Realistic 카드 v2, 모발 개선 및 4개 언어 UI 유지',
        desc: 'Realistic Hair Cards v2, 멀티 포니테일·앞머리 솔버 개선, 중/영/일/한 4개 언어 지원 및 GPU XPBD World 연동을 그대로 제공합니다.',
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
    summary: 'Web 端已升级至 v1.4.1：新增 Maya XGen 4 种导出比例与实时高度预览、Maya 导入防崩溃保护，并同步 macOS 修复',
    closeAria: '关闭 Web 更新提示',
  },
  en: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web updated to v1.4.1: 4 Maya XGen export scale modes with live cm height preview, Maya loader crash guards & macOS fixes',
    closeAria: 'Dismiss web update notice',
  },
  ja: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web 版を v1.4.1 へ更新：Maya XGen 4 種の書き出し倍率・全高プレビュー、Maya 読込クラッシュ対策および macOS 修正',
    closeAria: 'Web 更新通知を閉じる',
  },
  ko: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web v1.4.1 업데이트: Maya XGen 4가지 내보내기 배율·실시간 높이 미리보기, Maya 로더 크래시 방지 및 macOS 수정',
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
