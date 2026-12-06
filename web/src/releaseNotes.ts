import { getLang, onLangChange, type Lang } from './i18n';

/** Bump this version string whenever a new release ships to trigger the changelog modal for returning users. */
export const APP_VERSION = '1.0.0';
export const VERSION_STORAGE_KEY = 'anyhair_seen_version';

export type ReleaseModalMode = 'welcome' | 'changelog';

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

const GITHUB_URL = 'https://github.com/baitouwuya/any-hair';

const WELCOME_COPY: Record<Lang, ReleaseCopy> = {
  zh: {
    kicker: `AnyHair · v${APP_VERSION}`,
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
        desc: '支持 60 FPS 调节子发密度、粗细、聚束、碎发与 PBR 发丝着色，并内置 XPBD 甩头惯性晃动预览。',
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
    kicker: `AnyHair · v${APP_VERSION}`,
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
        desc: 'Tune children, density, clumping, flyaways, and physical hair shading at 60 FPS, plus interactive XPBD inertial head-shake physics.',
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
    kicker: `更新日志 · v${APP_VERSION}`,
    title: `AnyHair 已更新至 v${APP_VERSION}`,
    subtitle: '本次更新带来原生 BVH4 SIMD128 提速、Maya XGen 一键导出及上传模型自动修复：',
    items: [
      {
        badge: '加速',
        title: '原生内核升级 · BVH4 SIMD128 提速约 35%',
        desc: '同步最新 C++20 求解内核并开启 4 路 WASM SIMD128 加速，471 万面 H3.5 模型解算由 ~19s 缩短至 ~12s。',
      },
      {
        badge: '导出',
        title: '新增 Maya XGen 一键导出 (.zip)',
        desc: '导出面板新增 XGen 导发与交互毛发包，自动打包 Maya Y-up 厘米 .abc、绑定头皮 .abc 及一键绑定脚本 .py。',
      },
      {
        badge: '修复',
        title: '上传模型自动修复与薄发片诊断',
        desc: '自动焊接微缝顶点、统一翻面法线与 Alpha 透明黑边，新增一键 ↻90° 朝向修正；检测到零厚度发片时主动提示。',
      },
      {
        badge: '体验',
        title: '视角正脸兜底、双语切换与 Tripo 入口',
        desc: '对称模型自动按当前视角正脸重试不再报错；新增中/英文切换、WebGPU 驱动多级降级及主页/顶部 Tripo 入口。',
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
    kicker: `What's New · v${APP_VERSION}`,
    title: `Updated to AnyHair v${APP_VERSION}`,
    subtitle: 'This release brings native BVH4 SIMD128 acceleration, Maya XGen export, and automatic mesh repair:',
    items: [
      {
        badge: 'FAST',
        title: 'BVH4 SIMD128 Solver Acceleration (~35% Faster)',
        desc: 'Synced the latest C++20 solver core with 4-wide WASM SIMD128 acceleration, cutting 4.71M-tri H3.5 solves from ~19s down to ~12s.',
      },
      {
        badge: 'XGEN',
        title: 'Maya XGen Export Bundles (.zip)',
        desc: 'Export Classic XGen Guides or Interactive Groom bundles with Maya Y-up cm .abc curves, binding scalp PolyMesh, and one-click Maya loader .py.',
      },
      {
        badge: 'FIX',
        title: 'Auto-Repair & Diagnostics for User Uploads',
        desc: 'Automatically welds split UV/Draco seams, fixes mixed/inverted winding and alpha-black textures, adds ↻90° up-axis rotation, and flags thin hair cards.',
      },
      {
        badge: 'UX',
        title: 'Camera-Front Recovery, i18n & Tripo Shortcut',
        desc: 'Symmetric meshes auto-retry using your current view front; added EN/ZH switching, WebGPU fallback handling, and Tripo shortcuts.',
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

function readStoredVersion(): string | null {
  try {
    return localStorage.getItem(VERSION_STORAGE_KEY);
  } catch {
    return null;
  }
}

function writeStoredVersion(version: string): void {
  try {
    localStorage.setItem(VERSION_STORAGE_KEY, version);
  } catch {
    // ignore storage quota/privacy mode errors
  }
}

export function initReleaseModal(): void {
  const overlay = document.getElementById('release-modal');
  const kickerEl = document.getElementById('release-kicker');
  const titleEl = document.getElementById('release-title');
  const subtitleEl = document.getElementById('release-subtitle');
  const listEl = document.getElementById('release-list');
  const noticeEl = document.getElementById('release-notice');
  const ctaBtn = document.getElementById('release-cta') as HTMLButtonElement | null;
  const closeBtn = document.getElementById('release-close') as HTMLButtonElement | null;
  if (!overlay || !kickerEl || !titleEl || !subtitleEl || !listEl || !ctaBtn || !closeBtn) return;

  let previewOverride: ReleaseModalMode | null = null;
  try {
    const p = new URLSearchParams(window.location.search).get('modal');
    if (p === 'welcome' || p === 'changelog') previewOverride = p;
  } catch {
    // ignore URL errors
  }

  const stored = readStoredVersion();
  let mode: ReleaseModalMode | null = previewOverride;
  let fromVersion: string | null = null;

  if (!mode) {
    if (!stored) {
      mode = 'welcome';
    } else if (stored !== APP_VERSION) {
      mode = 'changelog';
      fromVersion = stored;
    }
  } else if (mode === 'changelog') {
    fromVersion = stored && stored !== APP_VERSION ? stored : '0.9.0';
  }

  if (!mode) return;

  const activeMode: ReleaseModalMode = mode;

  const render = () => {
    const lang = getLang();
    const copy = activeMode === 'welcome' ? WELCOME_COPY[lang] : CHANGELOG_COPY[lang];
    kickerEl.textContent =
      activeMode === 'changelog' && fromVersion
        ? `${copy.kicker} (${fromVersion} → ${APP_VERSION})`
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
      writeStoredVersion(APP_VERSION);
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
