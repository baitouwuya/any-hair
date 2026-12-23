import { getLang, onLangChange, type Lang } from './i18n';

/**
 * Native C++ / DLL core & Blender add-on version.
 * Bumping CORE_VERSION opens the full release-notes modal for returning users.
 */
export const CORE_VERSION = '1.4.0';

/**
 * WebGPU Studio frontend version using date-time (YYYY.MM.DD-HHmm).
 * Bumping WEB_VERSION alone (while CORE_VERSION stays unchanged) shows a brief
 * auto-dismissing frosted capsule at the top instead of blocking with a full modal.
 */
export const WEB_VERSION = '2026.12.23-1700';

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
    subtitle: '本次版本对写实发片管线进行架构级重构，同步强化多马尾/刘海/侧发发丝求解质量，并正式上线 Web 端四语种支持：',
    items: [
      {
        badge: '发片',
        title: 'Realistic Hair Cards v2 架构重做与刘海/冠顶专项补全',
        desc: '写实发片接入 Macro Master Guides，新增额前刘海专场补全与致密底层托底（Path A2.6）、按需冠顶微封补与发辫末端流苏 XPBD 摆尾驱动，覆盖率与观感显著跃升。',
      },
      {
        badge: '发丝',
        title: '多马尾扎口收束与螺旋侧发 / 高颅顶前刘海漏空修复',
        desc: '新增多马尾扎口收敛通道与方位角重试，加入侧颊薄壁发束防误判保护及前额蓬松刘海径向放行判定，彻底修复长螺旋侧发截短与前刘海缺块。',
      },
      {
        badge: '多语',
        title: 'WebGPU Studio 新增简体中文 / English / 日本語 / 한국어 四语适配',
        desc: '右上角语言选择器升级为悬停 + 点击双触发磨砂玻璃下拉菜单，全站界面、参数说明、错误提示与更新日志均已完整适配四种语言。',
      },
      {
        badge: '生态',
        title: 'Blender Huang 材质、共享预设与 MCP / GPU XPBD 生态全线同步',
        desc: '持续配套 Blender 5.3 插件、独立 CLI/Wheel、`anyhair-mcp` 与开源 GPU XPBD World 物理联动，桌面端与 Web 端统一内核。',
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
    subtitle: 'v1.4.0 brings a major Realistic Hair Cards v2 overhaul, multi-ponytail & bangs/cheek-lock strand fixes, and full 4-language WebGPU Studio localization:',
    items: [
      {
        badge: 'CARDS',
        title: 'Realistic Hair Cards v2 Overhaul, Bangs Completion & Crown Sealing',
        desc: 'Integrates Macro Master Guides into Realistic Cards v2, adds priority anterior bangs completion with dense base backing (Path A2.6), on-demand crown pinhole sealing, and distal-tassel braid XPBD motion.',
      },
      {
        badge: 'STRANDS',
        title: 'Multi-Ponytail Gather & Spiral Cheek-Lock / Forehead Bangs Fixes',
        desc: 'Adds multi-ponytail gather collars and retry stability, protects thin cheek locks from cavity mis-classification, and fixes elevated forehead bangs rooting coverage.',
      },
      {
        badge: 'I18N',
        title: '4-Language WebGPU Studio (ZH / EN / JA / KO) & Frosted Menu',
        desc: 'Replaces the language toggle with a hover + click frosted glass dropdown and ships complete Japanese and Korean localization across all controls, errors, and release notes.',
      },
      {
        badge: 'ECOSYSTEM',
        title: 'Unified Blender Add-on, Self-Contained CLI/Wheel & MCP Server',
        desc: 'Continues shipping Blender 5.3 Huang/Chiang Lookdev, feathered root caps, shared presets, anyhair-mcp, and GPU XPBD World physics integration.',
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
    subtitle: 'v1.4.0 では写実ヘアカード v2 の大幅刷新、マルチポニーテール・前髪/サイドロック計算の根因修正、Web 版 4 言語対応を実施しました：',
    items: [
      {
        badge: 'カード',
        title: 'Realistic Hair Cards v2 刷新・前髪補完・つむじピンホール封止',
        desc: 'Macro Master Guides を写実カードに統合し、前髪専用補完と高密度ベース裏打ち（Path A2.6）、つむじ局所封止、編み込み先端 XPBD 駆動を導入しました。',
      },
      {
        badge: '発毛',
        title: 'マルチポニーテール収束・螺旋サイド髪/前髪欠損の修正',
        desc: '複数ポニーテール結束パスと再試行安定化を追加。薄いサイド毛束の誤除外防止と前額ボリューム前髪のルート判定改善で欠損を解消しました。',
      },
      {
        badge: '多言語',
        title: '日本語・韓国語を含む 4 言語対応 & すりガラス言語メニュー',
        desc: '右上の言語切替をホバー＋クリック対応のドロップダウンに刷新し、UI・エラー案内・リリースノート全編を中/英/日/韓の 4 言語に対応しました。',
      },
      {
        badge: '連携',
        title: 'Blender 5.3 プラグイン・CLI/Wheel・MCP・GPU XPBD 連携',
        desc: 'Huang/Chiang BSDF、フェザー頭皮キャップ、共通プリセット、anyhair-mcp、GPU XPBD World 物理連携を最新コアへ同期しました。',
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
    subtitle: 'v1.4.0은 Realistic Hair Cards v2 대규모 개편, 멀티 포니테일·앞머리/옆머리 솔버 수정, WebGPU Studio 4개 언어 지원을 제공합니다:',
    items: [
      {
        badge: '카드',
        title: 'Realistic Hair Cards v2 개편, 앞머리 보완 및 정수리 핀홀 보정',
        desc: 'Macro Master Guides를 사실적 카드에 통합하고, 앞머리 우선 보완 및 고밀도 베이스 받침(Path A2.6), 정수리 국소 보정, 땋은 머리 끝단 XPBD 구동을 추가했습니다.',
      },
      {
        badge: '모발',
        title: '멀티 포니테일 묶음 수렴 및 나선형 옆머리·앞머리 누락 수정',
        desc: '다중 포니테일 묶음 채널과 재시도 안정성을 강화하고, 얇은 옆머리 오분류 방지 및 풍성한 앞머리 루팅 판정을 개선해 빈 공간을 해결했습니다.',
      },
      {
        badge: '다국어',
        title: '한국어·일본어 포함 4개 언어 지원 및 프로스트 글래스 메뉴',
        desc: '우측 상단 언어 선택기를 호버+클릭 드롭다운으로 개편하고 모든 컨트롤, 오류 안내 및 릴리스 노트를 중/영/일/한 4개 언어로 완전 지원합니다.',
      },
      {
        badge: '생태계',
        title: 'Blender 5.3 애드온, 독립 CLI/Wheel, MCP 및 GPU XPBD 동기화',
        desc: 'Huang/Chiang BSDF, 페더 두피 캡, 공유 프리셋, anyhair-mcp 및 GPU XPBD World 물리 연동을 최신 코어와 함께 제공합니다.',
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
    summary: 'Web 端已升级至 v1.4.0：写实发片 v2 重构与刘海/冠顶补全、多马尾与侧发/刘海发丝修复，以及中/英/日/韩四语支持',
    closeAria: '关闭 Web 更新提示',
  },
  en: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web updated to v1.4.0: Realistic Cards v2 overhaul & bangs/crown completion, multi-ponytail & bangs strand fixes, plus ZH/EN/JA/KO i18n',
    closeAria: 'Dismiss web update notice',
  },
  ja: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web 版を v1.4.0 へ更新：写実カード v2 刷新・前髪/つむじ補完、マルチポニーテール/前髪ストランド修正、4 言語対応',
    closeAria: 'Web 更新通知を閉じる',
  },
  ko: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web v1.4.0 업데이트: Realistic 카드 v2 개편·앞머리/정수리 보완, 멀티 포니테일·앞머리 모발 수정 및 4개 언어 지원',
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
