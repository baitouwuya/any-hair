import { getLang, onLangChange, type Lang } from './i18n';

/**
 * Native C++ / DLL core & Blender add-on version.
 * Bumping CORE_VERSION opens the full release-notes modal for returning users.
 */
export const CORE_VERSION = '1.4.3';

/**
 * WebGPU Studio frontend version using date-time (YYYY.MM.DD-HHmm).
 * Bumping WEB_VERSION alone (while CORE_VERSION stays unchanged) shows a brief
 * auto-dismissing frosted capsule at the top instead of blocking with a full modal.
 */
export const WEB_VERSION = '2026.12.27-1825';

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
    subtitle: '本次小版本重点升级 Beta 版发片流程与 WebGPU 发片物理，同时清零引导线三维重叠与发梢回勾缺陷：',
    items: [
      {
        badge: '发片 Beta',
        title: 'Realistic Hair Cards v2（Beta）立体层次、编发绳结与刘海重做',
        desc: '为长波浪补齐中层与内层立体交错层次，恢复丸子头斜向麻花编发、8 节垂辫立体绳结与齐眉内扣刘海，压低发片穿插率（最高 9.94%），发片流程仍保持 Beta 持续打磨。',
      },
      {
        badge: '物理',
        title: 'WebGPU 发片宏引导线 XPBD 重拟合 & 聚焦写实发片界面',
        desc: '新增发片 128 宏引导线重拟合与内衬跟随绑定（相邻耦合度升至 78%–86%、零冻结内衬顶点），精简发片面板聚焦写实分层发片体验。',
      },
      {
        badge: '导发',
        title: '引导线与 Maya XGen 像素级精修（重叠 / 回勾 / 异常走向清零）',
        desc: '从 C++ 原生求解器到 Python/Web XGen 导出器彻查并清零三维长段严重重叠、发梢 150°–180° 鱼钩回折、穿入面部下巴回绕线及头顶悬空飞弧。',
      },
      {
        badge: '全端',
        title: '延续 v1.4.2 原生 D3D11 GPU 加速与 Maya 四模式缩放导出',
        desc: '完整保留 6 阶段 D3D11 GPU 加速、Cycles GPU 自动启用、Maya 四种导出比例模式与中/英/日/韩四语界面。',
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
    subtitle: 'v1.4.3 upgrades the Beta Hair Cards v2 pipeline and WebGPU cards XPBD motion, and eliminates 3D guide overlaps and tip fishhooks:',
    items: [
      {
        badge: 'CARDS BETA',
        title: 'Realistic Hair Cards v2 (Beta) Layering, Braid Knots & Curved Bangs',
        desc: 'Adds volumetric mid/inner wavy layers, restores diagonal crown braids, segmented hanging braid knots, and curved forehead bangs with lower interpenetration (<=9.94%) — remaining in Beta.',
      },
      {
        badge: 'MOTION',
        title: 'WebGPU Cards Macro-Guide XPBD Refit & Streamlined Realistic UI',
        desc: 'Rebuilds curved card centerlines into <=128 macro guides with smooth root release and zero frozen lining vertices (neighbor coupling 78%–86%), focusing the Web cards UI on realistic layered cards.',
      },
      {
        badge: 'GUIDES',
        title: 'Pixel-Level Guide & Maya XGen Cleanup (Zero Overlaps / Fishhooks)',
        desc: 'Eliminates long 3D guide-shaft overlaps, 150°–180° tip fishhooks, chin-looping stray strands, and floating crown arcs across native C++, Blender, CLI, and Web XGen exports.',
      },
      {
        badge: 'CORE',
        title: 'Includes v1.4.2 6-Stage D3D11 GPU Accel & 4-Mode Maya Scale',
        desc: 'Carries forward native D3D11 GPU acceleration, auto Cycles GPU selection, Maya 4-mode export scaling, and 4-language Studio UI.',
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
    subtitle: 'v1.4.3 では Beta 版ヘアカード v2 と WebGPU 物理連携を刷新し、ガイドの 3D 重複・毛先折り返しを徹底修正しました：',
    items: [
      {
        badge: 'カード BETA',
        title: 'Realistic Hair Cards v2（Beta）立体レイヤー・編み込み・前髪刷新',
        desc: 'ウェーブ中層/内層の立体ボリューム、斜め編み込み・8 節垂れ三つ編み・眉ライン内巻き前髪を再現し貫通率を低減（最大 9.94%）。引き続き Beta として提供します。',
      },
      {
        badge: '物理',
        title: 'WebGPU ヘアカード XPBD 再フィット & 写実カード UI 簡素化',
        desc: '最大 128 本のマクロガイドへ再フィットし内張り固定頂点をゼロ化（近傍連動 78%–86%）。Web カード UI を写実多層カードへ集約しました。',
      },
      {
        badge: 'ガイド',
        title: 'ガイド & Maya XGen の 3D 重複・毛先フック・逸脱軌道を根絶',
        desc: 'C++ コアから Python / Web XGen 出力まで一貫して長区間 3D 重複、150°–180° 毛先フック、顔面回り込み線、頭頂浮遊アークを解消しました。',
      },
      {
        badge: 'コア',
        title: 'v1.4.2 の D3D11 GPU 6 段階高速化と Maya 4 種倍率を維持',
        desc: 'ネイティブ D3D11 GPU 高速化、Cycles GPU 自動選択、Maya 4 種書き出し倍率、4 言語 UI をそのまま継承します。',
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
    subtitle: 'v1.4.3은 Beta 헤어 카드 v2와 WebGPU 카드 XPBD 물리를 업그레이드하고 가이드 3D 겹침·끝단 꺾임을 제거했습니다:',
    items: [
      {
        badge: '카드 BETA',
        title: 'Realistic Hair Cards v2(Beta) 입체 레이어·땋은 매듭·앞머리 개선',
        desc: '웨이브 중/내층 입체 볼륨, 사선 땋은 머리·8마디 브레이드 매듭·자연스러운 앞머리를 복원하고 관통률을 낮췄습니다(최대 9.94%, Beta 유지).',
      },
      {
        badge: '물리',
        title: 'WebGPU 카드 매크로 가이드 XPBD 리핏 및 실사 카드 UI 간소화',
        desc: '최대 128개 매크로 가이드로 재바인딩해 고정 라이닝 정점을 0으로 줄이고(이웃 연동 78%–86%), Web 카드 UI를 실사 다층 카드에 집중했습니다.',
      },
      {
        badge: '가이드',
        title: '가이드 및 Maya XGen 3D 겹침·끝단 고리·이탈 궤적 제거',
        desc: 'C++ 솔버부터 Python/Web XGen 내보내기까지 3D 장구간 겹침, 150°–180° 끝단 되꺾임, 안면 침투선 및 정수리 부유 아크를 정리했습니다.',
      },
      {
        badge: '코어',
        title: 'v1.4.2 D3D11 GPU 6단계 가속 및 Maya 4가지 배율 유지',
        desc: '네이티브 D3D11 GPU 가속, Cycles GPU 자동 활성화, Maya 4가지 배율 및 4개 언어 인터페이스를 그대로 제공합니다.',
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
    summary: 'Web 端已升级至 v1.4.3：发片流程（Beta）立体层次与 XPBD 宏引导线物理升级，并清零引导线三维重叠与发梢回勾',
    closeAria: '关闭 Web 更新提示',
  },
  en: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web updated to v1.4.3: Beta Hair Cards v2 layering & XPBD macro-guide motion upgrade, plus zero 3D guide overlaps & tip fishhooks',
    closeAria: 'Dismiss web update notice',
  },
  ja: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web 版を v1.4.3 へ更新：Beta ヘアカード v2 の立体レイヤー＆XPBD 物理刷新、ガイド 3D 重複・毛先フック解消',
    closeAria: 'Web 更新通知を閉じる',
  },
  ko: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web v1.4.3 업데이트: Beta 헤어 카드 v2 입체 레이어·XPBD 매크로 가이드 물리 업그레이드 및 가이드 3D 겹침·끝단 고리 제거',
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
