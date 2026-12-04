import { t } from './i18n';

export interface SampleItem {
  id: string;
  tag: 'P2.0' | 'H3.5';
  model: string;
  thumb: string;
}

const GITHUB_REPO_URL = 'https://github.com/baitouwuya/any-hair';
const TRIPO_INVITE_URL =
  'https://studio.tripo3d.ai/?utm_source=creator_invite&utm_medium=linkcopy&utm_campaign=referral_landing_page&invite_code=5G0XIM&uid=78607';
const GITHUB_OCTOCAT_PATH =
  'M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0 1 12 6.844a9.59 9.59 0 0 1 2.504.337c1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.02 10.02 0 0 0 22 12.017C22 6.484 17.522 2 12 2Z';
const TRIPO_GOLD_PATH =
  'M12.661 4.752a.04.04 0 00-.013-.055.038.038 0 00-.02-.005H6.496a.19.19 0 01-.165-.092L4.245 1.052a.034.034 0 01.014-.047A.038.038 0 014.275 1c5.492 0 10.733 0 15.721.002 2.089 0 3.699 1.54 4.003 3.598.008.062-.019.092-.08.092h-6.67a.204.204 0 00-.174.1c-1.414 2.41-2.82 4.803-4.218 7.178-.28.472-.92.62-1.373.342-.19-.116-.357-.304-.502-.561a37.917 37.917 0 00-.882-1.489c-.222-.356-.234-.707-.035-1.052a661.77 661.77 0 012.597-4.46v.002z';
const TRIPO_BODY_PATH =
  'M10.772 16.986c.57.972 1.935.916 2.489-.028L19 7.164a.127.127 0 01.116-.067h4.23c.017 0 .03.014.028.03 0 .005-.001.01-.003.013-2.605 4.432-5.232 8.906-7.88 13.42-1.283 2.191-4.278 2.517-6.179.947-.308-.254-.665-.727-1.069-1.417-2.525-4.324-5.098-8.71-7.72-13.162-1.063-1.803-.424-3.947 1.19-5.2.053-.041.095-.033.129.023 2.905 4.95 5.882 10.029 8.93 15.236z';

const SPRITE_SHADOW_PAD = 24;
const DEG2RAD = Math.PI / 180;

interface FloatingBody {
  id: string;
  tag: 'P2.0' | 'H3.5' | 'GH' | 'TRIPO';
  sample: SampleItem | null;
  href?: string;
  img: HTMLImageElement | null;
  imgReady: boolean;
  sprite: HTMLCanvasElement | null;
  spriteSize: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  radius: number;
  rot: number;
  vrot: number;
  rotAmp: number;
  rotFreq: number;
  phase: number;
  dragging: boolean;
  opacity: number;
  scale: number;
}

export interface LandingStageCallbacks {
  onSelectSample: (sample: SampleItem) => Promise<void> | void;
  onPrefetchSample?: (sample: SampleItem) => void;
  onSelectLocalFile: (file: File) => Promise<void> | void;
  onRequestFileDialog: () => void;
  onStageChange?: (stage: 'landing' | 'studio') => void;
}

function drawRoundedRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number): void {
  const rad = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

/**
 * Interactive Single-Canvas Liquid-Glass Start Screen:
 * - Renders all 28 floating frosted-glass blocks + water-droplet convergence on ONE hardware 2D canvas
 *   using pre-baked HiDPI tile sprites (0 DOM mutations/frame, 0 CSS parses/frame, locked 120-240 FPS!)
 * - Billiard-smooth 4-pass iterative elastic collision solver with clamped velocity & angular momentum
 * - Full pointer drag-and-fling + click-to-select + drag-into-"+" selection + trackpad swirl
 * - Frees canvas backing GPU memory (width=0, height=0) whenever hidden in Studio!
 */
export class LiquidLandingStage {
  private root: HTMLElement;
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private hub: HTMLElement;
  private hubPreview: HTMLImageElement | null;
  private liquidLayer: HTMLElement;
  private callbacks: LandingStageCallbacks;
  private ghPath: Path2D | null = null;
  private tripoGoldPath: Path2D | null = null;
  private tripoBodyPath: Path2D | null = null;

  private bodies: FloatingBody[] = [];
  private active = true;
  private transitioning = false;
  private rafId = 0;
  private lastTs = 0;
  private lastW = window.innerWidth;
  private lastH = window.innerHeight;
  private dpr = Math.min(window.devicePixelRatio || 1, 2);
  private cachedHubR = 88;

  private hovered: FloatingBody | null = null;
  private dragged: FloatingBody | null = null;
  private dragPointerId = -1;
  private hubHot = false;
  private dragOffsetX = 0;
  private dragOffsetY = 0;
  private dragDownX = 0;
  private dragDownY = 0;
  private dragDownTime = 0;
  private dragLastX = 0;
  private dragLastY = 0;
  private dragLastTime = 0;
  private dragVelX = 0;
  private dragVelY = 0;

  constructor(
    root: HTMLElement,
    _field: HTMLElement,
    hub: HTMLElement,
    liquidLayer: HTMLElement,
    callbacks: LandingStageCallbacks,
  ) {
    this.root = root;
    const c = root.querySelector<HTMLCanvasElement>('#landing-canvas');
    if (!c) throw new Error('Missing #landing-canvas');
    const ctx = c.getContext('2d', { alpha: true });
    if (!ctx) throw new Error('Failed to create 2D context for #landing-canvas');
    this.canvas = c;
    this.ctx = ctx;
    this.hub = hub;
    this.hubPreview = hub.querySelector<HTMLImageElement>('#landing-hub-preview');
    this.liquidLayer = liquidLayer;
    this.callbacks = callbacks;
    if (typeof Path2D !== 'undefined') {
      this.ghPath = new Path2D(GITHUB_OCTOCAT_PATH);
      this.tripoGoldPath = new Path2D(TRIPO_GOLD_PATH);
      this.tripoBodyPath = new Path2D(TRIPO_BODY_PATH);
    }
    this.resizeCanvas(true);
    this.bindGlobalEvents();
  }

  private resizeCanvas(force = false): void {
    const W = window.innerWidth;
    const H = window.innerHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pw = Math.max(1, Math.round(W * dpr));
    const ph = Math.max(1, Math.round(H * dpr));
    if (!force && this.canvas.width === pw && this.canvas.height === ph && this.dpr === dpr) return;
    this.lastW = W;
    this.lastH = H;
    this.dpr = dpr;
    this.canvas.width = pw;
    this.canvas.height = ph;
  }

  private releaseCanvasBacking(): void {
    this.canvas.width = 0;
    this.canvas.height = 0;
  }

  private tileSize(count: number): number {
    const n = Math.max(1, count || 28);
    const W = this.lastW;
    const H = this.lastH;
    const hubR = this.hubRadius();
    const availArea = Math.max(120000, W * H - Math.PI * hubR * hubR * 1.6);
    const ideal = Math.sqrt((availArea * 0.22) / n);
    const maxByShortEdge = Math.min(W, H) * 0.145;
    return Math.round(Math.max(72, Math.min(180, maxByShortEdge, ideal)));
  }

  private refreshHubRadius(): number {
    const rect = this.hub.getBoundingClientRect();
    this.cachedHubR = rect.width > 10 ? rect.width * 0.58 : 88;
    return this.cachedHubR;
  }

  private hubRadius(): number {
    return this.cachedHubR;
  }

  /** Pre-bake one HiDPI frosted tile sprite (card + shadow + specular + badge + image/Octocat). */
  private bakeTileSprite(b: FloatingBody): void {
    const size = b.size;
    const pad = SPRITE_SHADOW_PAD;
    const total = size + pad * 2;
    const dpr = this.dpr;
    const pw = Math.ceil(total * dpr);
    const ph = Math.ceil(total * dpr);

    let spr = b.sprite;
    if (!spr) {
      spr = document.createElement('canvas');
      b.sprite = spr;
    }
    if (spr.width !== pw || spr.height !== ph) {
      spr.width = pw;
      spr.height = ph;
    }
    b.spriteSize = total;

    const g = spr.getContext('2d');
    if (!g) return;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, total, total);

    const x = pad;
    const y = pad;
    const r = Math.min(26, size * 0.21);

    // 1. Frosted crystal glass tile fill + soft studio elevation shadow
    g.save();
    g.shadowColor = 'rgba(15, 20, 32, 0.24)';
    g.shadowBlur = 18;
    g.shadowOffsetX = 0;
    g.shadowOffsetY = 9;
    const bg = g.createLinearGradient(x, y, x + size, y + size);
    if (b.tag === 'GH') {
      bg.addColorStop(0, 'rgba(248, 250, 255, 0.90)');
      bg.addColorStop(0.58, 'rgba(226, 232, 244, 0.78)');
      bg.addColorStop(1, 'rgba(204, 213, 229, 0.72)');
    } else if (b.tag === 'TRIPO') {
      bg.addColorStop(0, 'rgba(255, 253, 244, 0.92)');
      bg.addColorStop(0.58, 'rgba(235, 238, 246, 0.80)');
      bg.addColorStop(1, 'rgba(216, 222, 234, 0.74)');
    } else {
      bg.addColorStop(0, 'rgba(246, 249, 254, 0.84)');
      bg.addColorStop(0.55, 'rgba(226, 232, 244, 0.68)');
      bg.addColorStop(1, 'rgba(208, 216, 232, 0.62)');
    }
    drawRoundedRect(g, x, y, size, size, r);
    g.fillStyle = bg;
    g.fill();
    g.restore();

    // 2. Diagonal glass sheen + inner top highlight clipped to rounded rect
    g.save();
    drawRoundedRect(g, x, y, size, size, r);
    g.clip();
    const sheen = g.createLinearGradient(x, y, x + size * 0.92, y + size);
    sheen.addColorStop(0, 'rgba(255, 255, 255, 0.56)');
    sheen.addColorStop(0.44, 'rgba(255, 255, 255, 0.06)');
    sheen.addColorStop(0.68, 'rgba(255, 255, 255, 0.0)');
    sheen.addColorStop(1, 'rgba(210, 226, 255, 0.20)');
    g.fillStyle = sheen;
    g.fillRect(x, y, size, size);

    // 3. Thumbnail image or crisp GitHub / Tripo vector mark
    if (b.tag === 'GH' && this.ghPath) {
      const iconSize = size * 0.52;
      const scale = iconSize / 24;
      g.save();
      g.translate(x + (size - iconSize) * 0.5, y + (size - iconSize) * 0.5 + 3);
      g.scale(scale, scale);
      g.fillStyle = '#1c2432';
      g.fill(this.ghPath);
      g.restore();
    } else if (b.tag === 'TRIPO' && this.tripoGoldPath && this.tripoBodyPath) {
      const iconSize = size * 0.50;
      const scale = iconSize / 24;
      g.save();
      g.translate(x + (size - iconSize) * 0.5, y + (size - iconSize) * 0.5 + 4);
      g.scale(scale, scale);
      g.fillStyle = '#1c2432';
      g.fill(this.tripoBodyPath);
      g.fillStyle = '#F6D85A';
      g.fill(this.tripoGoldPath);
      g.restore();
    } else if (b.img && b.imgReady && b.img.naturalWidth > 0) {
      const innerPad = 7;
      const avail = size - innerPad * 2;
      const iw = b.img.naturalWidth;
      const ih = b.img.naturalHeight;
      const fit = Math.min(avail / iw, avail / ih);
      const dw = iw * fit;
      const dh = ih * fit;
      g.drawImage(b.img, x + (size - dw) * 0.5, y + (size - dh) * 0.5, dw, dh);
    }

    // 4. Top-left crisp pill badge (P2.0 / H3.5 / GH ↗ / Tripo ↗)
    const label = b.tag === 'GH' ? 'GH ↗' : b.tag === 'TRIPO' ? 'Tripo ↗' : b.tag;
    g.font = '800 9px system-ui, -apple-system, "Segoe UI", sans-serif';
    const textW = g.measureText(label).width;
    const bw = Math.ceil(textW + 11);
    const bh = 15;
    const bx = x + 6;
    const by = y + 6;
    drawRoundedRect(g, bx, by, bw, bh, 5.5);
    g.fillStyle =
      b.tag === 'H3.5'
        ? 'rgba(124, 58, 237, 0.92)'
        : b.tag === 'GH' || b.tag === 'TRIPO'
          ? 'rgba(24, 30, 42, 0.90)'
          : 'rgba(37, 99, 235, 0.92)';
    g.fill();
    g.lineWidth = 1;
    g.strokeStyle = b.tag === 'TRIPO' ? 'rgba(246, 216, 90, 0.85)' : 'rgba(255, 255, 255, 0.72)';
    g.stroke();
    g.fillStyle = b.tag === 'TRIPO' ? '#F6D85A' : '#ffffff';
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    g.fillText(label, bx + bw * 0.5, by + bh * 0.52);

    g.restore();

    // 5. Outer crystal glass rim
    drawRoundedRect(g, x + 0.5, y + 0.5, size - 1, size - 1, r);
    const borderGrad = g.createLinearGradient(x, y, x, y + size);
    borderGrad.addColorStop(0, 'rgba(255, 255, 255, 0.92)');
    borderGrad.addColorStop(1, 'rgba(255, 255, 255, 0.44)');
    g.lineWidth = 1.1;
    g.strokeStyle = borderGrad;
    g.stroke();
  }

  setSamples(samples: SampleItem[]): void {
    this.bodies = [];
    this.resizeCanvas(true);
    const W = this.lastW;
    const H = this.lastH;
    this.refreshHubRadius();
    const cx = W * 0.5;
    const cy = H * 0.5;

    const poolEntries: Array<{ sample: SampleItem | null; id?: string; tag?: 'GH' | 'TRIPO'; href?: string }> =
      samples.map((sample) => ({ sample }));
    const tripoInsertIdx = Math.min(1, poolEntries.length);
    poolEntries.splice(tripoInsertIdx, 0, {
      sample: null,
      id: 'tripo-invite',
      tag: 'TRIPO',
      href: TRIPO_INVITE_URL,
    });
    const ghInsertIdx = Math.min(5, poolEntries.length);
    poolEntries.splice(ghInsertIdx, 0, {
      sample: null,
      id: 'github-repo',
      tag: 'GH',
      href: GITHUB_REPO_URL,
    });

    const count = poolEntries.length;
    const size = this.tileSize(count);
    const rad = size * 0.59;
    const hubClear = this.hubRadius() + rad + 26;
    const pad = rad + 16;

    const golden = Math.PI * (3 - Math.sqrt(5));
    const maxRx = Math.max(hubClear + 40, W * 0.45 - pad);
    const maxRy = Math.max(hubClear + 30, H * 0.44 - pad);

    poolEntries.forEach((entry, i) => {
      const frac = (i + 0.5) / Math.max(1, count);
      const ang = i * golden + 0.35;
      const ring = Math.sqrt(frac);
      let x = cx + Math.cos(ang) * (hubClear + ring * (maxRx - hubClear));
      let y = cy + Math.sin(ang) * (hubClear * 0.92 + ring * (maxRy - hubClear * 0.92));
      x = Math.max(pad, Math.min(W - pad, x));
      y = Math.max(pad, Math.min(H - pad, y));

      const rotAmp = 6.5 + (i % 5) * 1.6;
      const rotFreq = 0.45 + (i % 6) * 0.11;
      const phase = i * 0.9;
      const body: FloatingBody = {
        id: entry.sample ? entry.sample.id : (entry.id ?? 'github-repo'),
        tag: entry.sample ? entry.sample.tag : (entry.tag ?? 'GH'),
        sample: entry.sample,
        href: entry.href,
        img: null,
        imgReady: false,
        sprite: null,
        spriteSize: size + SPRITE_SHADOW_PAD * 2,
        x,
        y,
        vx: Math.cos(ang + 1.4) * (18 + (i % 5) * 6),
        vy: Math.sin(ang + 1.4) * (18 + ((i * 3) % 5) * 6),
        size,
        radius: rad,
        rot: Math.sin(phase) * rotAmp,
        vrot: (i % 2 === 0 ? 1 : -1) * (2.2 + (i % 4) * 0.9),
        rotAmp,
        rotFreq,
        phase,
        dragging: false,
        opacity: 1,
        scale: 1,
      };

      this.bakeTileSprite(body);
      if (entry.sample) {
        const img = new Image();
        img.decoding = 'async';
        body.img = img;
        img.onload = () => {
          body.imgReady = true;
          this.bakeTileSprite(body);
        };
        img.src = entry.sample.thumb;
      }
      this.bodies.push(body);
    });

    for (let iter = 0; iter < 30; iter++) {
      this.resolveOverlapsOnly(W, H, cx, cy, hubClear);
    }
    this.drawCanvas();
    this.startLoop();
  }

  private hitTestBody(px: number, py: number): FloatingBody | null {
    // Check dragged block first, then reverse paint order
    if (this.dragged) {
      const b = this.dragged;
      const half = b.size * 0.56;
      if (Math.abs(px - b.x) <= half && Math.abs(py - b.y) <= half) return b;
    }
    for (let i = this.bodies.length - 1; i >= 0; i--) {
      const b = this.bodies[i];
      if (b.opacity < 0.1) continue;
      const dx = px - b.x;
      const dy = py - b.y;
      const rad = b.size * 0.52;
      if (dx * dx + dy * dy <= rad * rad) return b;
    }
    return null;
  }

  private resolveOverlapsOnly(W: number, H: number, cx: number, cy: number, hubClear: number): void {
    const n = this.bodies.length;
    for (let i = 0; i < n; i++) {
      const a = this.bodies[i];
      const pad = a.radius + 14;
      a.x = Math.max(pad, Math.min(W - pad, a.x));
      a.y = Math.max(pad, Math.min(H - pad, a.y));
      const hdx = a.x - cx;
      const hdy = a.y - cy;
      const hd = Math.hypot(hdx, hdy);
      if (hd < hubClear) {
        const nx = hd > 1e-4 ? hdx / hd : Math.cos(i);
        const ny = hd > 1e-4 ? hdy / hd : Math.sin(i);
        a.x = cx + nx * hubClear;
        a.y = cy + ny * hubClear;
      }
      for (let j = i + 1; j < n; j++) {
        const b = this.bodies[j];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const minDist = a.radius + b.radius + 10;
        const dist = Math.hypot(dx, dy);
        if (dist < minDist) {
          const nx = dist > 1e-4 ? dx / dist : 1;
          const ny = dist > 1e-4 ? dy / dist : 0;
          const push = (minDist - dist) * 0.52;
          a.x -= nx * push;
          a.y -= ny * push;
          b.x += nx * push;
          b.y += ny * push;
        }
      }
    }
  }

  private bindGlobalEvents(): void {
    this.canvas.addEventListener('pointerdown', (e) => {
      if (!this.active || this.transitioning || e.button !== 0) return;
      const hit = this.hitTestBody(e.clientX, e.clientY);
      if (!hit) return;
      e.preventDefault();
      this.onBlockPointerDown(e, hit);
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (!this.active || this.transitioning || this.dragged) return;
      const hit = this.hitTestBody(e.clientX, e.clientY);
      if (hit !== this.hovered) {
        this.hovered = hit;
        this.canvas.style.cursor = hit ? 'grab' : 'default';
        this.canvas.title =
          hit?.tag === 'GH'
            ? t('landing.githubTitle')
            : hit?.tag === 'TRIPO'
              ? t('landing.tripoTitle')
              : '';
      }
    }, { passive: true });

    this.canvas.addEventListener('pointerleave', () => {
      if (!this.dragged && this.hovered) {
        this.hovered = null;
        this.canvas.style.cursor = 'default';
        this.canvas.title = '';
      }
    });

    window.addEventListener('pointermove', (e) => this.onPointerMove(e), { passive: true });
    window.addEventListener('pointerup', (e) => this.onPointerUp(e));
    window.addEventListener('pointercancel', (e) => this.onPointerUp(e));

    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        this.stopLoop();
      } else if (this.active && !this.transitioning) {
        this.startLoop();
      }
    });

    window.addEventListener('resize', () => {
      const prevW = this.lastW;
      const prevH = this.lastH;
      const W = window.innerWidth;
      const H = window.innerHeight;
      const sx = prevW > 10 ? W / prevW : 1;
      const sy = prevH > 10 ? H / prevH : 1;
      if (!this.active || this.transitioning) {
        this.lastW = W;
        this.lastH = H;
        return;
      }
      this.resizeCanvas(true);
      this.refreshHubRadius();
      const size = this.tileSize(this.bodies.length);
      const rad = size * 0.59;
      for (const b of this.bodies) {
        b.x *= sx;
        b.y *= sy;
        b.size = size;
        b.radius = rad;
        this.bakeTileSprite(b);
      }
      const hubClear = this.hubRadius() + rad + 26;
      for (let iter = 0; iter < 10; iter++) {
        this.resolveOverlapsOnly(W, H, W * 0.5, H * 0.5, hubClear);
      }
      this.drawCanvas();
    });

    // Trackpad two-finger swipe ripples nearby blocks
    this.root.addEventListener(
      'wheel',
      (e) => {
        if (!this.active || this.transitioning) return;
        e.preventDefault();
        if (e.ctrlKey || e.metaKey) return;
        const fx = -Math.max(-60, Math.min(60, e.deltaX));
        const fy = -Math.max(-60, Math.min(60, e.deltaY));
        const px = e.clientX || this.lastW * 0.5;
        const py = e.clientY || this.lastH * 0.5;
        for (const b of this.bodies) {
          if (b.dragging) continue;
          const dist = Math.hypot(b.x - px, b.y - py);
          const falloff = Math.max(0.18, 1 - dist / 460);
          b.vx = Math.max(-720, Math.min(720, b.vx + fx * 3.4 * falloff));
          b.vy = Math.max(-720, Math.min(720, b.vy + fy * 3.4 * falloff));
          b.vrot = Math.max(-24, Math.min(24, b.vrot + fx * 0.08 * falloff));
        }
      },
      { passive: false },
    );

    this.hub.addEventListener('click', () => {
      if (!this.active || this.transitioning) return;
      this.callbacks.onRequestFileDialog();
    });
  }

  private onBlockPointerDown(e: PointerEvent, body: FloatingBody): void {
    body.dragging = true;
    body.scale = 1.08;
    this.dragged = body;
    this.hovered = body;
    this.dragPointerId = e.pointerId;
    this.canvas.style.cursor = 'grabbing';
    try {
      this.canvas.setPointerCapture(e.pointerId);
    } catch {
      // ignore synthetic events
    }
    this.dragOffsetX = body.x - e.clientX;
    this.dragOffsetY = body.y - e.clientY;
    this.dragDownX = e.clientX;
    this.dragDownY = e.clientY;
    this.dragDownTime = performance.now();
    this.dragLastX = e.clientX;
    this.dragLastY = e.clientY;
    this.dragLastTime = this.dragDownTime;
    this.dragVelX = 0;
    this.dragVelY = 0;
  }

  private onPointerMove(e: PointerEvent): void {
    if (!this.dragged || e.pointerId !== this.dragPointerId || !this.active || this.transitioning) return;
    const now = performance.now();
    const dt = Math.max(0.004, (now - this.dragLastTime) * 0.001);
    const nx = e.clientX + this.dragOffsetX;
    const ny = e.clientY + this.dragOffsetY;
    const ivx = (e.clientX - this.dragLastX) / dt;
    const ivy = (e.clientY - this.dragLastY) / dt;
    this.dragVelX = this.dragVelX * 0.55 + Math.max(-1200, Math.min(1200, ivx)) * 0.45;
    this.dragVelY = this.dragVelY * 0.55 + Math.max(-1200, Math.min(1200, ivy)) * 0.45;
    this.dragged.x = nx;
    this.dragged.y = ny;
    this.dragged.vx = this.dragVelX * 0.45;
    this.dragged.vy = this.dragVelY * 0.45;
    this.dragLastX = e.clientX;
    this.dragLastY = e.clientY;
    this.dragLastTime = now;

    const cx = this.lastW * 0.5;
    const cy = this.lastH * 0.5;
    const nearHub = Math.hypot(this.dragged.x - cx, this.dragged.y - cy) < this.hubRadius() + this.dragged.radius * 0.85;
    if (nearHub !== this.hubHot) {
      this.hubHot = nearHub;
      this.hub.classList.toggle('hub-hot', nearHub);
    }
  }

  private onPointerUp(e: PointerEvent): void {
    if (!this.dragged || e.pointerId !== this.dragPointerId) return;
    const body = this.dragged;
    this.dragged = null;
    this.dragPointerId = -1;
    body.dragging = false;
    body.scale = 1;
    this.canvas.style.cursor = this.hovered ? 'grab' : 'default';
    if (this.hubHot) {
      this.hubHot = false;
      this.hub.classList.remove('hub-hot');
    }

    const moved = Math.hypot(e.clientX - this.dragDownX, e.clientY - this.dragDownY);
    const heldMs = performance.now() - this.dragDownTime;
    const cx = this.lastW * 0.5;
    const cy = this.lastH * 0.5;
    const droppedOnHub = Math.hypot(body.x - cx, body.y - cy) < this.hubRadius() + body.radius * 0.92;
    const isClick = moved < 12 && heldMs < 420;

    if (isClick || droppedOnHub) {
      if (body.href) {
        window.open(body.href, '_blank', 'noopener,noreferrer');
        if (droppedOnHub) {
          const dx = body.x - cx;
          const dy = body.y - cy;
          const d = Math.max(1, Math.hypot(dx, dy));
          body.vx = (dx / d) * 260;
          body.vy = (dy / d) * 260;
        }
        return;
      }
      if (body.sample) {
        const pickedSample = body.sample;
        void this.triggerLiquidTransition(
          () => this.callbacks.onSelectSample(pickedSample),
          body,
          () => this.callbacks.onPrefetchSample?.(pickedSample),
        );
      }
    } else {
      body.vx = Math.max(-850, Math.min(850, this.dragVelX * 0.62));
      body.vy = Math.max(-850, Math.min(850, this.dragVelY * 0.62));
      body.vrot = Math.max(-35, Math.min(35, this.dragVelX * 0.022));
    }
  }

  async triggerFileTransition(file: File): Promise<void> {
    if (!this.active || this.transitioning) {
      await this.callbacks.onSelectLocalFile(file);
      return;
    }
    await this.triggerLiquidTransition(() => this.callbacks.onSelectLocalFile(file), null);
  }

  private async triggerLiquidTransition(
    loadAction: () => Promise<void> | void,
    picked: FloatingBody | null,
    prefetchAction?: () => void,
  ): Promise<void> {
    if (this.transitioning) return;
    this.transitioning = true;
    this.hovered = null;
    this.canvas.style.cursor = 'default';
    this.stopLoop();

    const cx = this.lastW * 0.5;
    const cy = this.lastH * 0.5;
    prefetchAction?.();

    this.root.classList.add('is-transitioning');
    this.liquidLayer.classList.remove('active');
    this.hub.classList.add('hub-absorbing');

    const drops = this.bodies.map((b, i) => {
      const dx = cx - b.x;
      const dy = cy - b.y;
      const dist = Math.hypot(dx, dy);
      const nx = dist > 1 ? -dy / dist : 0;
      const ny = dist > 1 ? dx / dist : 1;
      const curveSign = i % 2 === 0 ? 1 : -1;
      const curveMag = Math.min(110, dist * 0.22) * curveSign;
      return {
        body: b,
        sx: b.x,
        sy: b.y,
        ctrlX: (b.x + cx) * 0.5 + nx * curveMag,
        ctrlY: (b.y + cy) * 0.5 + ny * curveMag,
        size: b === picked ? 58 : 34 + (i % 4) * 7,
        delay: b === picked ? 0 : 25 + Math.min(180, (dist / Math.max(this.lastW, this.lastH)) * 220),
        picked: b === picked,
      };
    });

    const totalConvergeMs = 540;
    const startTs = performance.now();
    await new Promise<void>((resolve) => {
      const tick = (now: number) => {
        const elapsed = now - startTs;
        const ctx = this.ctx;
        const dpr = this.dpr;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, this.lastW, this.lastH);

        for (const d of drops) {
          const local = Math.max(0, Math.min(1, (elapsed - d.delay) / (totalConvergeMs - 110)));
          const u = local * local * (3 - 2 * local);
          const uFast = local * local * local;
          const inv = 1 - u;
          const px = inv * inv * d.sx + 2 * inv * u * d.ctrlX + u * u * cx;
          const py = inv * inv * d.sy + 2 * inv * u * d.ctrlY + u * u * cy;

          const tx = 2 * inv * (d.ctrlX - d.sx) + 2 * u * (cx - d.ctrlX);
          const ty = 2 * inv * (d.ctrlY - d.sy) + 2 * u * (cy - d.ctrlY);
          const ang = Math.atan2(ty, tx);

          // Shrinking tile sprite
          const b = d.body;
          const blockOpacity = Math.max(0, 1 - uFast * 1.45);
          if (blockOpacity > 0.01 && b.sprite) {
            const sc = Math.max(0.18, 1 - u * 0.82);
            const rotRad = (b.rot * (1 - u)) * DEG2RAD;
            const c = Math.cos(rotRad) * sc;
            const s = Math.sin(rotRad) * sc;
            const half = b.spriteSize * 0.5;
            ctx.save();
            ctx.globalAlpha = blockOpacity;
            ctx.setTransform(c * dpr, s * dpr, -s * dpr, c * dpr, px * dpr, py * dpr);
            ctx.drawImage(b.sprite, -half, -half, b.spriteSize, b.spriteSize);
            ctx.restore();
          }

          // Glistening liquid droplet streaking into "+" hub
          const dropOpacity = local < 0.08 ? local / 0.08 : (local > 0.92 ? (1 - local) / 0.08 : 1);
          if (dropOpacity > 0.01) {
            const stretch = 1 + Math.sin(u * Math.PI) * 1.35;
            const squash = 1 / Math.sqrt(stretch);
            const r = d.size * 0.5;
            ctx.save();
            ctx.globalAlpha = dropOpacity;
            ctx.translate(px, py);
            ctx.rotate(ang);
            ctx.scale(stretch * 1.05, squash * 0.92);
            const grad = ctx.createRadialGradient(-r * 0.28, -r * 0.28, r * 0.08, 0, 0, r);
            if (d.picked) {
              grad.addColorStop(0, 'rgba(255, 255, 255, 0.98)');
              grad.addColorStop(0.46, 'rgba(147, 197, 253, 0.88)');
              grad.addColorStop(0.78, 'rgba(59, 130, 246, 0.36)');
              grad.addColorStop(1, 'rgba(59, 130, 246, 0)');
            } else {
              grad.addColorStop(0, 'rgba(255, 255, 255, 0.96)');
              grad.addColorStop(0.48, 'rgba(220, 234, 255, 0.78)');
              grad.addColorStop(0.76, 'rgba(165, 198, 245, 0.34)');
              grad.addColorStop(1, 'rgba(165, 198, 245, 0)');
            }
            ctx.fillStyle = grad;
            ctx.beginPath();
            ctx.arc(0, 0, r, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
          }
        }

        if (elapsed < totalConvergeMs) {
          requestAnimationFrame(tick);
        } else {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, this.lastW, this.lastH);
          resolve();
        }
      };
      requestAnimationFrame(tick);
    });

    // Phase 2: Water-balloon swelling orb while GLB downloads/parses/uploads to WebGPU
    this.hub.classList.remove('hub-absorbing');
    if (this.hubPreview && picked?.sample?.thumb) {
      this.hubPreview.src = picked.sample.thumb;
      this.hub.classList.add('has-preview');
    } else {
      this.hub.classList.remove('has-preview');
    }
    this.hub.classList.add('hub-charging');

    const chargeStart = performance.now();
    await new Promise<void>((r) => window.setTimeout(r, 180));
    try {
      await Promise.resolve(loadAction());
    } catch {
      // loadSource surfaces error toast
    }
    const remCharge = 760 - (performance.now() - chargeStart);
    if (remCharge > 0) {
      await new Promise<void>((r) => window.setTimeout(r, remCharge));
    }

    // Phase 3: Squeeze anticipation -> Radial burst into Studio
    this.hub.classList.remove('hub-charging');
    this.hub.classList.add('hub-anticipation');
    await new Promise<void>((r) => window.setTimeout(r, 110));

    this.hub.classList.remove('hub-anticipation');
    this.hub.classList.add('hub-bursting');
    this.callbacks.onStageChange?.('studio');

    const app = document.getElementById('app');
    if (app) {
      app.dataset.stage = 'studio';
      app.dataset.entering = 'true';
    }

    await new Promise<void>((r) => window.setTimeout(r, 460));
    this.active = false;
    this.transitioning = false;
    this.root.classList.add('hidden');
    this.root.classList.remove('is-transitioning');
    this.hub.classList.remove('hub-bursting', 'hub-charging', 'hub-anticipation', 'has-preview');
    if (app) {
      app.dataset.entering = 'false';
    }
    // Release 2D canvas GPU backing texture completely while in WebGPU Studio!
    this.releaseCanvasBacking();
  }

  async show(): Promise<void> {
    if (this.transitioning) return;
    this.transitioning = true;
    const app = document.getElementById('app');

    if (app && app.dataset.stage === 'studio') {
      app.dataset.entering = 'false';
      app.dataset.leaving = 'true';
      await new Promise<void>((r) => window.setTimeout(r, 440));
    }

    if (app) {
      app.dataset.leaving = 'false';
      app.dataset.stage = 'landing';
    }
    this.callbacks.onStageChange?.('landing');
    this.root.classList.remove('hidden', 'is-transitioning');
    this.hub.classList.remove('hub-absorbing', 'hub-charging', 'hub-anticipation', 'hub-bursting', 'hub-hot', 'has-preview');
    this.hub.classList.add('hub-scattering');

    this.resizeCanvas(true);
    const W = this.lastW;
    const H = this.lastH;
    this.refreshHubRadius();
    const cx = W * 0.5;
    const cy = H * 0.5;
    const size = this.tileSize(this.bodies.length);
    const rad = size * 0.59;
    const hubClear = this.hubRadius() + rad + 26;
    const pad = rad + 16;
    const golden = Math.PI * (3 - Math.sqrt(5));
    const maxRx = Math.max(hubClear + 40, W * 0.45 - pad);
    const maxRy = Math.max(hubClear + 30, H * 0.44 - pad);

    const targets: Array<{ x: number; y: number }> = [];
    this.bodies.forEach((b, i) => {
      const sizeChanged = b.size !== size;
      b.size = size;
      b.radius = rad;
      if (sizeChanged || !b.sprite) this.bakeTileSprite(b);
      const frac = (i + 0.5) / Math.max(1, this.bodies.length);
      const ang = i * golden + 0.35;
      const ring = Math.sqrt(frac);
      b.x = Math.max(pad, Math.min(W - pad, cx + Math.cos(ang) * (hubClear + ring * (maxRx - hubClear))));
      b.y = Math.max(pad, Math.min(H - pad, cy + Math.sin(ang) * (hubClear * 0.92 + ring * (maxRy - hubClear * 0.92))));
      b.dragging = false;
      targets.push({ x: b.x, y: b.y });
    });
    for (let iter = 0; iter < 24; iter++) {
      this.resolveOverlapsOnly(W, H, cx, cy, hubClear);
    }
    this.bodies.forEach((b, i) => {
      targets[i].x = b.x;
      targets[i].y = b.y;
    });

    const scatterMs = 540;
    const t0 = performance.now();
    await new Promise<void>((resolve) => {
      const tick = (now: number) => {
        const elapsed = now - t0;
        for (let i = 0; i < this.bodies.length; i++) {
          const b = this.bodies[i];
          const tg = targets[i];
          const delay = (i % 6) * 20;
          const local = Math.max(0, Math.min(1, (elapsed - delay) / (scatterMs - 90)));
          const inv = 1 - local;
          const ease = 1 - inv * inv * inv;
          b.x = cx + (tg.x - cx) * ease;
          b.y = cy + (tg.y - cy) * ease;
          b.scale = 0.28 + 0.72 * ease;
          b.rot = Math.sin(b.phase) * b.rotAmp * ease;
          b.opacity = Math.min(1, local * 2.2);
        }
        this.drawCanvas();
        if (elapsed < scatterMs) {
          requestAnimationFrame(tick);
        } else {
          resolve();
        }
      };
      requestAnimationFrame(tick);
    });

    this.bodies.forEach((b, i) => {
      const tg = targets[i];
      b.x = tg.x;
      b.y = tg.y;
      const dx = tg.x - cx;
      const dy = tg.y - cy;
      const d = Math.max(1, Math.hypot(dx, dy));
      b.vx = (dx / d) * (36 + (i % 5) * 10);
      b.vy = (dy / d) * (36 + ((i * 3) % 5) * 10);
      b.rot = Math.sin(b.phase) * b.rotAmp;
      b.vrot = (i % 2 === 0 ? 1 : -1) * (4 + (i % 4) * 1.5);
      b.opacity = 1;
      b.scale = 1;
    });
    this.hub.classList.remove('hub-scattering');
    this.active = true;
    this.transitioning = false;
    this.drawCanvas();
    this.startLoop();
  }

  private startLoop(): void {
    if (this.rafId || document.hidden || !this.active || this.transitioning) return;
    this.lastTs = performance.now();
    const step = (now: number) => {
      if (!this.active || this.transitioning || document.hidden) {
        this.rafId = 0;
        return;
      }
      const rawDt = Math.min(0.032, Math.max(0.002, (now - this.lastTs) * 0.001));
      this.lastTs = now;
      const substeps = rawDt > 0.018 ? 2 : 1;
      const subDt = rawDt / substeps;
      const tSec = now * 0.001;
      for (let s = 0; s < substeps; s++) {
        this.stepPhysics(subDt, tSec);
      }
      this.drawCanvas();
      this.rafId = requestAnimationFrame(step);
    };
    this.rafId = requestAnimationFrame(step);
  }

  private stopLoop(): void {
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
  }

  private stepPhysics(dt: number, t: number): void {
    const W = this.lastW;
    const H = this.lastH;
    const cx = W * 0.5;
    const cy = H * 0.5;
    const hubR = this.cachedHubR;
    const n = this.bodies.length;
    const maxSpeed = 850;
    const maxSpeedSq = maxSpeed * maxSpeed;

    // 1. Integrate gentle ambient floating drift + soft damping
    for (let i = 0; i < n; i++) {
      const b = this.bodies[i];
      if (b.dragging) {
        b.rot *= 0.9;
        continue;
      }
      const ax = Math.cos(t * 0.48 + b.phase) * 14.0;
      const ay = Math.sin(t * 0.42 + b.phase * 1.3) * 14.0;
      b.vx += ax * dt;
      b.vy += ay * dt;

      const damp = Math.exp(-0.68 * dt);
      b.vx *= damp;
      b.vy *= damp;
      const spdSq = b.vx * b.vx + b.vy * b.vy;
      if (spdSq < 196) {
        const spd = Math.sqrt(spdSq);
        const boost = (14 - spd) * 0.35 * dt;
        const dirAng = b.phase + t * 0.3;
        b.vx += Math.cos(dirAng) * boost * 10;
        b.vy += Math.sin(dirAng) * boost * 10;
      } else if (spdSq > maxSpeedSq) {
        const s = maxSpeed / Math.sqrt(spdSq);
        b.vx *= s;
        b.vy *= s;
      }

      b.x += b.vx * dt;
      b.y += b.vy * dt;
      const targetRot = Math.sin(t * b.rotFreq + b.phase) * b.rotAmp;
      b.vrot = Math.max(-45, Math.min(45, b.vrot * Math.exp(-1.25 * dt) + (targetRot - b.rot) * 1.45 * dt));
      b.rot = Math.max(-24, Math.min(24, b.rot + b.vrot * dt));
    }

    // 2. Unified 4-pass iterative constraint solver with bounded impulses (zero runaway energy!)
    const restitution = 0.78;
    const slop = 0.4;
    for (let pass = 0; pass < 4; pass++) {
      for (let i = 0; i < n; i++) {
        const a = this.bodies[i];
        for (let j = i + 1; j < n; j++) {
          const b = this.bodies[j];
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const minDist = a.radius + b.radius + 8;
          const distSq = dx * dx + dy * dy;
          if (distSq >= minDist * minDist) continue;
          const dist = Math.sqrt(Math.max(distSq, 1e-4));
          const nx = dx / dist;
          const ny = dy / dist;
          const pen = minDist - dist;
          if (pen > slop) {
            const corr = (pen - slop) * 0.88;
            if (a.dragging && !b.dragging) {
              b.x += nx * corr;
              b.y += ny * corr;
            } else if (b.dragging && !a.dragging) {
              a.x -= nx * corr;
              a.y -= ny * corr;
            } else if (!a.dragging && !b.dragging) {
              a.x -= nx * corr * 0.5;
              a.y -= ny * corr * 0.5;
              b.x += nx * corr * 0.5;
              b.y += ny * corr * 0.5;
            }
          }

          if (pass === 0) {
            const rvx = b.vx - a.vx;
            const rvy = b.vy - a.vy;
            const vn = rvx * nx + rvy * ny;
            if (vn < 0) {
              const tang = nx * rvy - ny * rvx;
              if (a.dragging && !b.dragging) {
                b.vx -= (1 + restitution) * vn * nx;
                b.vy -= (1 + restitution) * vn * ny;
                b.vrot = Math.max(-45, Math.min(45, b.vrot + tang * 0.025));
              } else if (b.dragging && !a.dragging) {
                a.vx += (1 + restitution) * vn * nx;
                a.vy += (1 + restitution) * vn * ny;
                a.vrot = Math.max(-45, Math.min(45, a.vrot - tang * 0.025));
              } else if (!a.dragging && !b.dragging) {
                const imp = -(1 + restitution) * vn * 0.5;
                a.vx -= imp * nx;
                a.vy -= imp * ny;
                b.vx += imp * nx;
                b.vy += imp * ny;
                const spin = tang * 0.018;
                a.vrot = Math.max(-45, Math.min(45, a.vrot - spin));
                b.vrot = Math.max(-45, Math.min(45, b.vrot + spin));
              }
            }
          }
        }
      }

      // Clamp viewport boundaries & center "+" hub exclusion inside every pass
      for (let i = 0; i < n; i++) {
        const b = this.bodies[i];
        if (b.dragging) continue;
        const pad = b.radius + 14;
        if (b.x < pad) {
          b.x = pad;
          if (b.vx < 0) b.vx = -b.vx * 0.80;
        } else if (b.x > W - pad) {
          b.x = W - pad;
          if (b.vx > 0) b.vx = -b.vx * 0.80;
        }
        if (b.y < pad) {
          b.y = pad;
          if (b.vy < 0) b.vy = -b.vy * 0.80;
        } else if (b.y > H - pad) {
          b.y = H - pad;
          if (b.vy > 0) b.vy = -b.vy * 0.80;
        }

        const hdx = b.x - cx;
        const hdy = b.y - cy;
        const hMin = hubR + b.radius + 18;
        const hdSq = hdx * hdx + hdy * hdy;
        if (hdSq < hMin * hMin) {
          const hd = Math.sqrt(Math.max(hdSq, 1e-4));
          const nx = hd > 1e-4 ? hdx / hd : Math.cos(b.phase);
          const ny = hd > 1e-4 ? hdy / hd : Math.sin(b.phase);
          b.x = cx + nx * hMin;
          b.y = cy + ny * hMin;
          const vn = b.vx * nx + b.vy * ny;
          if (vn < 0) {
            b.vx -= 1.78 * vn * nx;
            b.vy -= 1.78 * vn * ny;
          }
        }

        // Clamp velocity post-collision so chain collisions stay silky & bounded
        const v2 = b.vx * b.vx + b.vy * b.vy;
        if (v2 > maxSpeedSq) {
          const s = maxSpeed / Math.sqrt(v2);
          b.vx *= s;
          b.vy *= s;
        }
      }
    }
  }

  private drawBody(b: FloatingBody, highlight: 'none' | 'hover' | 'drag'): void {
    if (!b.sprite || b.opacity <= 0.005) return;
    const ctx = this.ctx;
    const dpr = this.dpr;
    const sc = b.scale;
    const rad = b.rot * DEG2RAD;
    const c = Math.cos(rad) * sc;
    const s = Math.sin(rad) * sc;
    const half = b.spriteSize * 0.5;

    ctx.globalAlpha = b.opacity;
    ctx.setTransform(c * dpr, s * dpr, -s * dpr, c * dpr, b.x * dpr, b.y * dpr);
    ctx.drawImage(b.sprite, -half, -half, b.spriteSize, b.spriteSize);

    if (highlight !== 'none') {
      const sz = b.size;
      const r = Math.min(26, sz * 0.21);
      drawRoundedRect(ctx, -sz * 0.5, -sz * 0.5, sz, sz, r);
      if (highlight === 'drag') {
        ctx.lineWidth = 2.4;
        ctx.strokeStyle = 'rgba(37, 99, 235, 0.55)';
        ctx.stroke();
      } else {
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.96)';
        ctx.stroke();
      }
    }
  }

  private drawCanvas(): void {
    const ctx = this.ctx;
    const dpr = this.dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, this.lastW, this.lastH);

    const topBody = this.dragged ?? this.hovered;
    for (let i = 0; i < this.bodies.length; i++) {
      const b = this.bodies[i];
      if (b === topBody) continue;
      this.drawBody(b, 'none');
    }
    if (topBody) {
      this.drawBody(topBody, topBody === this.dragged ? 'drag' : 'hover');
    }
    ctx.globalAlpha = 1;
  }
}
