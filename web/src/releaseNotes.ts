import { getLang, onLangChange, type Lang } from './i18n';

/**
 * Native C++ / DLL core & Blender add-on version.
 * Bumping CORE_VERSION opens the full release-notes modal for returning users.
 */
export const CORE_VERSION = '1.2.0';

/**
 * WebGPU Studio frontend version using date-time (YYYY.MM.DD-HHmm).
 * Bumping WEB_VERSION alone (while CORE_VERSION stays unchanged) shows a brief
 * auto-dismissing frosted capsule at the top instead of blocking with a full modal.
 */
export const WEB_VERSION = '2026.12.18-1630';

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
};

const CHANGELOG_COPY: Record<Lang, ReleaseCopy> = {
  zh: {
    kicker: `核心更新 · v${CORE_VERSION}`,
    title: `AnyHair 核心已更新至 v${CORE_VERSION}`,
    subtitle: '本次重大升级新增原生面部毛发/胡须求解器、头发风格预设、实时 Look-dev 调参与多部件 GLB 选择：',
    items: [
      {
        badge: '胡须',
        title: '新增面部毛发 / 胡须模式（Facial Hair）与 SCRUFFY 重胡茬预设',
        desc: '原生 C++20/WASM 新增胡须与胡茬求解器，支持宏观发簇粗犷度、浮雕沟壑雕刻、脸颊斑驳羽化过渡与实时面部毛发 Look-dev 调节。',
      },
      {
        badge: '预设',
        title: '新增头发风格预设与实时 Look-dev 精修控件',
        desc: '支持 Default / Realistic Fine / Tousled 头发风格预设，并可 60 FPS 实时微调发梢锥度、毛躁波动、根部阴影、对比度与发簇色彩变化。',
      },
      {
        badge: '网格',
        title: '新增多部件 GLB 选择器与显式头皮生根增强',
        desc: '支持在包含头模、头发与胡须的单个 .glb 中直接选择目标部件及绑定基底，并进一步优化显式头皮贴合与悬垂区生根质量。',
      },
      {
        badge: '内核',
        title: '同步 v1.2.0 C++20/WASM64 内核与显存预算化打包',
        desc: '集成最新 WASM64/WASM32 求解内核、预算化 GPU 预览打包与可编辑 Maya XGen / UE 5 µm 精确三次 Bézier .abc 导出。',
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
    subtitle: 'This release adds the native facial hair / beard solver, head-hair style presets, real-time look-dev controls, and multi-part GLB selection:',
    items: [
      {
        badge: 'BEARD',
        title: 'Facial Hair / Beard Mode & SCRUFFY Heavy-Stubble Preset',
        desc: 'New native C++20/WASM facial solver with macro-lock ruggedness, relief valley carving, patchy cheek feathering, and real-time facial look-dev controls.',
      },
      {
        badge: 'STYLE',
        title: 'Head-Hair Style Presets & Live Look-Dev Sliders',
        desc: 'Switch Default / Realistic Fine / Tousled presets and tune tip taper, frizz wave, root shadow, contrast, saturation, and lock variation at 60 FPS.',
      },
      {
        badge: 'GLB',
        title: 'Multi-Part GLB Selector & Explicit-Scalp Rooting Fixes',
        desc: 'Pick individual hair, beard, and head meshes from multi-part .glb files directly in browser, backed by upgraded explicit-scalp rooting accuracy.',
      },
      {
        badge: 'CORE',
        title: 'v1.2.0 C++20/WASM64 Core & Budgeted WebGPU Preview',
        desc: 'Updated WASM64/WASM32 solver bundles with budgeted GPU preview packing and exact UE .abc / editable Maya XGen export.',
      },
    ],
    noticeLabel: 'Note',
    noticeText:
      'Because browser WebGPU, VRAM, and WASM sandboxes have hardware limits, if you hit startup errors or incomplete/fragmented strands, we recommend solving with the native Blender add-on:',
    noticeLinkText: 'Get Blender Add-on ↗',
    cta: 'Got It',
    closeAria: 'Close release notes dialog',
  },
};

const WEB_UPDATE_COPY: Record<Lang, WebUpdatePillCopy> = {
  zh: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web 端已升级至 v1.2.0：新增面部毛发/胡须模式、头发预设实时微调与多部件 GLB 选择',
    closeAria: '关闭 Web 更新提示',
  },
  en: {
    badge: `Web ${WEB_VERSION}`,
    summary: 'Web updated to v1.2.0: facial hair mode, head-hair style presets & multi-part GLB selector',
    closeAria: 'Dismiss web update notice',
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
