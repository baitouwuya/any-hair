import { getLang, onLangChange, type Lang } from './i18n';

/**
 * Native C++ / DLL core & Blender add-on version.
 * Bumping CORE_VERSION opens the full release-notes modal for returning users.
 */
export const CORE_VERSION = '1.3.1';

/**
 * WebGPU Studio frontend version using date-time (YYYY.MM.DD-HHmm).
 * Bumping WEB_VERSION alone (while CORE_VERSION stays unchanged) shows a brief
 * auto-dismissing frosted capsule at the top instead of blocking with a full modal.
 */
export const WEB_VERSION = '2026.12.22-1445';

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
    subtitle: '本次小版本重点强化发丝求解质量、Blender 写实材质与 Web 端工作台交互，同步升级独立 WebGPU XPBD 物理包：',
    items: [
      {
        badge: '导发',
        title: '稀疏工作流级主引导线（Macro Master Guides）与编发/束口升级',
        desc: '自动合成 ~580–605 根 C² 平滑主引导线并保持 64k 渲染发丝精确主从绑定；修复双马花辫、贴头浮雕麻花辫、头皮回环、束口折返、颞部暗坑与开放/闭合头骨穿模。',
      },
      {
        badge: '材质',
        title: 'Blender 新增 Huang 头发着色模型与羽化哑光头皮底盖',
        desc: '支持 Principled Hair BSDF 的 CHIANG / HUANG 切换与高光平衡、可选测地羽化防露头皮底盖，以及 Cycles 24 弹射高透射预览。',
      },
      {
        badge: '交互',
        title: 'Web 端全新横向模式栏（头发 / 胡须 / 发片 Beta）与液体动效',
        desc: '底部控制栏升级为 GPU 弹性滑动胶囊切换与便当盒高度液体伸缩动效，并抽离独立物理包 @baitouwuya/webgpu-xpbd。',
      },
      {
        badge: '发片',
        title: '继续保留 Beta 发片模式、共享预设与 MCP 生态',
        desc: '原生 C++20/WASM 发片求解与 .glb/PNG 导出持续迭代中，桌面端同步内置清洁版发丝可用性评测工具与 anyhair-mcp 服务。',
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
    subtitle: 'This update upgrades strand solver quality (Macro Master Guides, braid/gather/seam & head-clearance fixes), Blender Lookdev, and the WebGPU Studio dock:',
    items: [
      {
        badge: 'GUIDES',
        title: 'Studio-Grade Macro Master Guides & Braid / Gather / Seam Fixes',
        desc: 'Synthesizes ~580–605 C2 master guides with exact 64k master-slave bindings, fixes twin/mounted braids, scalp loops, temple pockets, braid-wall seams, splayed ahoge, and head pre-clearance.',
      },
      {
        badge: 'LOOKDEV',
        title: 'Huang Hair BSDF Model & Feathered Under-Scalp Matte Root Cap',
        desc: 'Adds CHIANG / HUANG hair shading selector with specular tuning, optional geodesic-feathered root cap to prevent scalp show-through, and a 24-bounce Cycles preview floor.',
      },
      {
        badge: 'WEB UI',
        title: 'Animated Horizontal Mode Dock & Modular @baitouwuya/webgpu-xpbd',
        desc: 'Replaces the dropdown with an elastic GPU pill switcher (Head / Facial / Hair Cards Beta) and fluid drawer morphing, backed by the standalone @baitouwuya/webgpu-xpbd solver package.',
      },
      {
        badge: 'CARDS',
        title: 'Beta Hair Cards Pipeline, Shared Presets & Usability Evaluator',
        desc: 'Continues shipping Beta Hair Cards (.glb + atlas PNG export) alongside shared Addon/CLI presets, anyhair-mcp, and a clean-room strand usability evaluator.',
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
    subtitle: 'ストランド計算品質（マクロマスターガイド・編み込み/継ぎ目/貫通対策）、Blender ルックデブ、WebGPU スタジオ UI を大幅に強化しました：',
    items: [
      {
        badge: 'ガイド',
        title: 'スタジオ品質の Macro Master Guides と編み込み・束口修正',
        desc: '約 580〜605 本の C² 滑らかなマスターガイドを生成し 64k レンダリング毛と正確に連動。ツイン編み込み、浮き彫り編み込み、こめかみ凹み、頭部貫通を改善。',
      },
      {
        badge: '質感',
        title: 'Blender に Huang ヘア BSDF とフェザー頭皮キャップを追加',
        desc: 'Principled Hair BSDF の CHIANG / HUANG 切替、測地フェザー付きマット頭皮底面、Cycles 24 バウンス透過プレビューに対応。',
      },
      {
        badge: 'WEB UI',
        title: '横並びモードタブ & 独立物理パッケージ @baitouwuya/webgpu-xpbd',
        desc: 'ドロップダウンを廃止し、GPU 弾性スライドタブ（頭髪 / ヒゲ / ヘアカード Beta）と滑らかなパネル伸縮アニメーションを採用。',
      },
      {
        badge: 'カード',
        title: 'Beta ヘアカード生成・共通プリセット・評価ツールを継続強化',
        desc: 'ネイティブ C++20/WASM によるヘアカード（.glb / アトラス PNG 出力）に加え、共通プリセット・anyhair-mcp・品質評価ツールを搭載。',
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
    subtitle: '이번 업데이트는 모발 솔버 품질(매크로 마스터 가이드, 땋은 머리/이음새/관통 개선), Blender 룩뎁 및 WebGPU 스튜디오 UI를 강화했습니다:',
    items: [
      {
        badge: '가이드',
        title: '스튜디오급 Macro Master Guides 및 땋은 머리·묶음 개선',
        desc: '약 580~605개의 C² 마스터 가이드를 생성해 64k 렌더 모발과 정밀 바인딩하며, 양갈래 땋기·관자놀이 함몰·두개골 관통 문제를 해결했습니다.',
      },
      {
        badge: '룩뎁',
        title: 'Blender Huang 헤어 BSDF 및 페더 무광 두피 캡 추가',
        desc: 'Principled Hair BSDF의 CHIANG / HUANG 모델 전환, 측지 페더링 두피 캡, Cycles 24 바운스 투과 프리뷰를 지원합니다.',
      },
      {
        badge: 'WEB UI',
        title: '가로형 모드 탭 전환 및 독립 @baitouwuya/webgpu-xpbd 패키지',
        desc: '드롭다운 대신 GPU 탄성 슬라이드 탭(헤어 / 수염 / 카드 Beta)과 부드러운 패널 높이 전환을 적용하고 XPBD 물리 패키지를 분리했습니다.',
      },
      {
        badge: '카드',
        title: 'Beta 헤어 카드 파이프라인, 공유 프리셋 및 평가 도구',
        desc: 'Beta 헤어 카드(.glb 및 아틀라스 PNG 내보내기)와 Addon/CLI 공유 프리셋, anyhair-mcp 및 모발 품질 평가 도구를 함께 제공합니다.',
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
    summary: 'Web 端已升级至 v1.3.1：稀疏主引导线与编发/接缝/防穿模求解升级，全新横向模式栏与独立 WebGPU XPBD 包',
    closeAria: '关闭 Web 更新提示',
  },
  en: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web updated to v1.3.1: Macro Master Guides, braid/seam/head-clearance solver fixes, animated mode dock & @baitouwuya/webgpu-xpbd',
    closeAria: 'Dismiss web update notice',
  },
  ja: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web 版を v1.3.1 へ更新：Macro Master Guides、編み込み・貫通改善、横並びモードタブ、独立 WebGPU XPBD 対応',
    closeAria: 'Web 更新通知を閉じる',
  },
  ko: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web v1.3.1 업데이트: Macro Master Guides, 땋은 머리·관통 개선, 가로형 모드 탭 및 독립 WebGPU XPBD 적용',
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
