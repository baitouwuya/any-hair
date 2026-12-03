import { t } from './i18n';

export interface SampleItem {
  id: string;
  tag: 'P2.0' | 'H3.5';
  model: string;
  thumb: string;
}

const GITHUB_REPO_URL = 'https://github.com/baitouwuya/any-hair';
const GITHUB_OCTOCAT_SVG =
  '<svg class="landing-gh-logo" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">' +
  '<path fill-rule="evenodd" clip-rule="evenodd" d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0 1 12 6.844a9.59 9.59 0 0 1 2.504.337c1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.02 10.02 0 0 0 22 12.017C22 6.484 17.522 2 12 2Z" />' +
  '</svg>';

interface FloatingBody {
  sample: SampleItem | null;
  href?: string;
  el: HTMLDivElement;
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
}

export interface LandingStageCallbacks {
  onSelectSample: (sample: SampleItem) => Promise<void> | void;
  onPrefetchSample?: (sample: SampleItem) => void;
  onSelectLocalFile: (file: File) => Promise<void> | void;
  onRequestFileDialog: () => void;
  onStageChange?: (stage: 'landing' | 'studio') => void;
}

/**
 * Interactive Liquid-Glass Start Screen:
 * - Centered frosted-glass "+" hub with zero radial UI clutter
 * - Floating rounded frosted-glass sample blocks with real 2D elastic block-to-block,
 *   hub, and boundary collisions
 * - Full pointer drag-and-fling + click-to-select + drag-into-"+" selection
 * - Choreographed liquid water-droplet convergence into center "+" followed by
 *   radial burst into the Studio UI
 */
export class LiquidLandingStage {
  private root: HTMLElement;
  private field: HTMLElement;
  private hub: HTMLElement;
  private hubPreview: HTMLImageElement | null;
  private liquidLayer: HTMLElement;
  private callbacks: LandingStageCallbacks;

  private bodies: FloatingBody[] = [];
  private active = true;
  private transitioning = false;
  private rafId = 0;
  private lastTs = 0;
  private lastInteractionMs = performance.now();
  private lastW = window.innerWidth;
  private lastH = window.innerHeight;
  private cachedHubR = 88;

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
    field: HTMLElement,
    hub: HTMLElement,
    liquidLayer: HTMLElement,
    callbacks: LandingStageCallbacks,
  ) {
    this.root = root;
    this.field = field;
    this.hub = hub;
    this.hubPreview = hub.querySelector<HTMLImageElement>('#landing-hub-preview');
    this.liquidLayer = liquidLayer;
    this.callbacks = callbacks;
    this.bindGlobalEvents();
  }

  private tileSize(count: number): number {
    const n = Math.max(1, count || 27);
    const W = window.innerWidth;
    const H = window.innerHeight;
    const hubR = this.hubRadius();
    const availArea = Math.max(120000, W * H - Math.PI * hubR * hubR * 1.6);
    // Goldilocks ~22% coverage: big & crisp on every screen size (~126px @ 1080p, ~168px @ 1440p, ~84px @ 720p)
    // while preserving ~78% open space for lively drifting and elastic collisions!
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

  setSamples(samples: SampleItem[]): void {
    this.field.innerHTML = '';
    this.bodies = [];
    const W = window.innerWidth;
    const H = window.innerHeight;
    this.lastW = W;
    this.lastH = H;
    this.refreshHubRadius();
    const cx = W * 0.5;
    const cy = H * 0.5;
    // Mix 1 floating colliding GitHub logo tile right into the sample pool!
    const poolEntries: Array<{ sample: SampleItem | null; href?: string }> = samples.map((sample) => ({ sample }));
    const ghInsertIdx = Math.min(4, poolEntries.length);
    poolEntries.splice(ghInsertIdx, 0, { sample: null, href: GITHUB_REPO_URL });

    const count = poolEntries.length;
    const size = this.tileSize(count);
    const rad = size * 0.59;
    const hubClear = this.hubRadius() + rad + 26;
    const pad = rad + 16;

    // Place blocks along golden-angle spiral rings around the centered "+" hub without initial overlap
    const golden = Math.PI * (3 - Math.sqrt(5));
    const maxRx = Math.max(hubClear + 40, W * 0.45 - pad);
    const maxRy = Math.max(hubClear + 30, H * 0.44 - pad);

    const frag = document.createDocumentFragment();
    poolEntries.forEach((entry, i) => {
      const el = document.createElement('div');
      el.style.width = `${size}px`;
      el.style.height = `${size}px`;
      if (entry.sample) {
        el.className = 'landing-block';
        el.dataset.id = entry.sample.id;
        el.dataset.tag = entry.sample.tag;
        el.innerHTML =
          `<span class="sample-badge ${entry.sample.tag === 'H3.5' ? 'badge-h35' : 'badge-p2'}">${entry.sample.tag}</span>` +
          `<img src="${entry.sample.thumb}" alt="" draggable="false" decoding="async" loading="eager" />`;
      } else {
        el.className = 'landing-block landing-block-github';
        el.dataset.id = 'github-repo';
        el.dataset.tag = 'GH';
        el.dataset.i18nTitle = 'landing.githubTitle';
        el.dataset.i18nAria = 'landing.githubTitle';
        el.title = t('landing.githubTitle');
        el.setAttribute('aria-label', t('landing.githubTitle'));
        el.innerHTML = `<span class="sample-badge badge-gh">GH ↗</span>${GITHUB_OCTOCAT_SVG}`;
      }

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
        sample: entry.sample,
        href: entry.href,
        el,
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
      };

      el.addEventListener('pointerdown', (e) => this.onBlockPointerDown(e, body));
      frag.appendChild(el);
      this.bodies.push(body);
    });
    this.field.appendChild(frag);

    // Run 30 relaxation iterations so no two blocks start overlapping
    for (let iter = 0; iter < 30; iter++) {
      this.resolveOverlapsOnly(W, H, cx, cy, hubClear);
    }
    this.syncDomTransforms();
    this.startLoop();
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
    window.addEventListener('pointermove', (e) => {
      this.lastInteractionMs = performance.now();
      this.onPointerMove(e);
    }, { passive: true });
    window.addEventListener('pointerdown', () => {
      this.lastInteractionMs = performance.now();
    }, { passive: true });
    window.addEventListener('pointerup', (e) => this.onPointerUp(e));
    window.addEventListener('pointercancel', (e) => this.onPointerUp(e));
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        this.stopLoop();
      } else if (this.active && !this.transitioning) {
        this.lastInteractionMs = performance.now();
        this.startLoop();
      }
    });
    window.addEventListener('resize', () => {
      const W = window.innerWidth;
      const H = window.innerHeight;
      const sx = this.lastW > 10 ? W / this.lastW : 1;
      const sy = this.lastH > 10 ? H / this.lastH : 1;
      this.lastW = W;
      this.lastH = H;
      if (!this.active || this.transitioning) return;
      this.refreshHubRadius();
      const size = this.tileSize(this.bodies.length);
      const rad = size * 0.59;
      for (const b of this.bodies) {
        b.x *= sx;
        b.y *= sy;
        b.size = size;
        b.radius = rad;
        b.el.style.width = `${size}px`;
        b.el.style.height = `${size}px`;
      }
      const hubClear = this.hubRadius() + rad + 26;
      for (let iter = 0; iter < 10; iter++) {
        this.resolveOverlapsOnly(W, H, W * 0.5, H * 0.5, hubClear);
      }
      this.syncDomTransforms();
    });

    // Trackpad two-finger swipe on Start Screen gently ripples/swirls nearby glass blocks
    // and prevents accidental browser back/forward or page pinch-zoom navigation!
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

    // Clicking the centered "+" glass control opens local .glb/.obj picker
    this.hub.addEventListener('click', () => {
      if (!this.active || this.transitioning) return;
      this.callbacks.onRequestFileDialog();
    });
  }

  private onBlockPointerDown(e: PointerEvent, body: FloatingBody): void {
    if (!this.active || this.transitioning || e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    body.dragging = true;
    body.el.classList.add('is-dragging');
    this.field.classList.add('is-dragging-any');
    body.el.setPointerCapture(e.pointerId);
    this.dragged = body;
    this.dragPointerId = e.pointerId;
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
    this.dragVelX = this.dragVelX * 0.55 + Math.max(-1400, Math.min(1400, ivx)) * 0.45;
    this.dragVelY = this.dragVelY * 0.55 + Math.max(-1400, Math.min(1400, ivy)) * 0.45;
    this.dragged.x = nx;
    this.dragged.y = ny;
    this.dragged.vx = this.dragVelX * 0.5;
    this.dragged.vy = this.dragVelY * 0.5;
    this.dragLastX = e.clientX;
    this.dragLastY = e.clientY;
    this.dragLastTime = now;

    // Highlight centered "+" hub when dragging a sample block close to it (cached metrics, zero reflow)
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
    body.el.classList.remove('is-dragging');
    this.field.classList.remove('is-dragging-any');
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
        // Gently bounce off center hub if it was dropped onto "+"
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
      // Release with smooth momentum so it collides naturally with neighboring glass blocks
      body.vx = Math.max(-920, Math.min(920, this.dragVelX * 0.65));
      body.vy = Math.max(-920, Math.min(920, this.dragVelY * 0.65));
      body.vrot = Math.max(-35, Math.min(35, this.dragVelX * 0.025));
    }
  }

  /** External local file drop or "+" file selection uses the exact same liquid transition! */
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
    this.stopLoop();

    const cx = this.lastW * 0.5;
    const cy = this.lastH * 0.5;

    // Kick off pure async network fetch off-main-thread during liquid convergence;
    // defer CPU-heavy GLTF parsing + GPU buffer upload until the radial UI burst finishes
    // so the Start Screen -> Studio transition stays locked at 60–120 FPS with ZERO stutter!
    prefetchAction?.();

    // Build glistening liquid metaball droplets that stream from every block into the center "+" hub
    this.root.classList.add('is-transitioning');
    this.liquidLayer.innerHTML = '';
    this.liquidLayer.classList.add('active');
    this.hub.classList.add('hub-absorbing');

    const droplets: Array<{
      el: HTMLDivElement;
      sx: number;
      sy: number;
      ctrlX: number;
      ctrlY: number;
      delay: number;
      dur: number;
      size: number;
      isPicked: boolean;
    }> = [];

    // Batch all liquid droplets + hub core in a single DocumentFragment (1 DOM mutation)
    const dropFrag = document.createDocumentFragment();
    const hubCore = document.createElement('div');
    hubCore.className = 'liquid-hub-core';
    hubCore.style.left = `${cx}px`;
    hubCore.style.top = `${cy}px`;
    dropFrag.appendChild(hubCore);

    this.bodies.forEach((b, idx) => {
      const dx = cx - b.x;
      const dy = cy - b.y;
      const dist = Math.hypot(dx, dy);
      const isPicked = b === picked;
      const angle = Math.atan2(dy, dx);
      // Perpendicular swirl control point for organic water-stream curve
      const perp = (idx % 2 === 0 ? 1 : -1) * Math.min(85, dist * 0.16);
      const ctrlX = (b.x + cx) * 0.5 - Math.sin(angle) * perp;
      const ctrlY = (b.y + cy) * 0.5 + Math.cos(angle) * perp;
      const delay = isPicked ? 0 : Math.min(120, (dist / Math.max(this.lastW, 800)) * 140);
      const dur = isPicked ? 330 : 390 + (idx % 4) * 26;

      // Turn the DOM tile itself into a stretching, dissolving glass droplet
      b.el.classList.add('is-converging');
      if (isPicked) b.el.classList.add('is-picked');

      // Accompanying glossy translucent water droplet
      const drop = document.createElement('div');
      drop.className = isPicked ? 'liquid-drop liquid-drop-picked' : 'liquid-drop';
      const dSize = isPicked ? b.size * 1.08 : b.size * 0.86;
      drop.style.width = `${dSize}px`;
      drop.style.height = `${dSize}px`;
      dropFrag.appendChild(drop);

      droplets.push({ el: drop, sx: b.x, sy: b.y, ctrlX, ctrlY, delay, dur, size: dSize, isPicked });
    });
    this.liquidLayer.appendChild(dropFrag);

    const totalConvergeMs = 440;
    const t0 = performance.now();

    await new Promise<void>((resolve) => {
      const tick = (now: number) => {
        const elapsed = now - t0;
        const pGlobal = Math.min(1, elapsed / totalConvergeMs);

        // Animate hub core swelling smoothly as liquid merges in
        const hubScale = 0.78 + 0.42 * Math.sin(pGlobal * Math.PI * 0.85);
        hubCore.style.transform = `translate(-50%, -50%) scale(${hubScale.toFixed(3)})`;

        for (let i = 0; i < this.bodies.length; i++) {
          const b = this.bodies[i];
          const d = droplets[i];
          const local = Math.max(0, Math.min(1, (elapsed - d.delay) / d.dur));
          // Accelerate like water sucked into a vortex
          const ease = local * local * (2.2 - 1.2 * local);
          const inv = 1 - ease;
          const px = inv * inv * d.sx + 2 * inv * ease * d.ctrlX + ease * ease * cx;
          const py = inv * inv * d.sy + 2 * inv * ease * d.ctrlY + ease * ease * cy;

          // Tangent velocity vector for liquid elongation stretch
          const tx = 2 * inv * (d.ctrlX - d.sx) + 2 * ease * (cx - d.ctrlX);
          const ty = 2 * inv * (d.ctrlY - d.sy) + 2 * ease * (cy - d.ctrlY);
          const angDeg = Math.atan2(ty, tx) * (180 / Math.PI);
          const stretch = 1 + Math.sin(local * Math.PI) * (d.isPicked ? 0.35 : 0.88);
          const squash = 1 / Math.sqrt(stretch);
          const fadeScale = Math.max(0.18, 1 - ease * 0.72);

          // Move real card (fades into liquid as it accelerates)
          const cardOpacity = Math.max(0, 1 - Math.pow(local, 1.55) * 1.15);
          b.el.style.opacity = cardOpacity.toFixed(3);
          b.el.style.transform =
            `translate3d(${(px - b.size * 0.5).toFixed(1)}px, ${(py - b.size * 0.5).toFixed(1)}px, 0) ` +
            `rotate(${angDeg.toFixed(1)}deg) scale(${(stretch * fadeScale).toFixed(3)}, ${(squash * fadeScale).toFixed(3)})`;

          // Move gooey water droplet
          const dropOpacity = local < 0.08 ? local / 0.08 : (local > 0.92 ? (1 - local) / 0.08 : 1);
          d.el.style.opacity = dropOpacity.toFixed(3);
          d.el.style.transform =
            `translate3d(${(px - d.size * 0.5).toFixed(1)}px, ${(py - d.size * 0.5).toFixed(1)}px, 0) ` +
            `rotate(${angDeg.toFixed(1)}deg) scale(${(stretch * 1.05).toFixed(3)}, ${(squash * 0.92).toFixed(3)})`;
        }

        if (elapsed < totalConvergeMs) {
          requestAnimationFrame(tick);
        } else {
          resolve();
        }
      };
      requestAnimationFrame(tick);
    });

    // Phase 2: Pressurized Swelling Water-Balloon Loading State!
    // Show the selected sample's 3D preview inside the center orb and continuously bulge/ripple
    // until BOTH download + GLB parse + WebGPU upload finish cleanly.
    this.liquidLayer.classList.remove('active');
    this.liquidLayer.innerHTML = '';
    for (const b of this.bodies) {
      b.el.style.opacity = '0';
    }
    this.hub.classList.remove('hub-absorbing');
    if (this.hubPreview && picked?.sample?.thumb) {
      this.hubPreview.src = picked.sample.thumb;
      this.hub.classList.add('has-preview');
    } else {
      this.hub.classList.remove('has-preview');
    }
    this.hub.classList.add('hub-charging');

    const chargeStart = performance.now();
    // Give the water-balloon bulge a clean start before running GLB parse & GPU upload
    await new Promise<void>((r) => window.setTimeout(r, 180));
    try {
      await Promise.resolve(loadAction());
    } catch {
      // loadSource already surfaces error toast
    }
    // Ensure at least ~760ms of rhythmic water-balloon bulging even on cached models
    const minChargeMs = 760;
    const remCharge = minChargeMs - (performance.now() - chargeStart);
    if (remCharge > 0) {
      await new Promise<void>((r) => window.setTimeout(r, remCharge));
    }

    // Phase 3: Quick elastic squeeze (anticipation) -> Pressurized Radial Burst into Studio!
    // Because the 3D mesh is ALREADY uploaded on the GPU, the radial burst runs at locked 60–120 FPS!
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
  }

  /**
   * Reverse Choreographed Transition (Return to Start Screen):
   * 1. All Studio radial UI controls + center 3D model gather smoothly into screen center
   * 2. Center frosted-glass "+" hub pulses with liquid energy
   * 3. All floating sample glass blocks scatter radially outward from center into live collision physics!
   */
  async show(): Promise<void> {
    if (this.transitioning) return;
    this.transitioning = true;
    const app = document.getElementById('app');

    // Phase 1: Pull ALL Studio controls + center 3D model inward to screen center!
    if (app && app.dataset.stage === 'studio') {
      app.dataset.entering = 'false';
      app.dataset.leaving = 'true';
      await new Promise<void>((r) => window.setTimeout(r, 440));
    }

    // Phase 2: Switch to Landing Stage & spawn center hub + scatter all sample blocks outward from center!
    if (app) {
      app.dataset.leaving = 'false';
      app.dataset.stage = 'landing';
    }
    this.callbacks.onStageChange?.('landing');
    this.root.classList.remove('hidden', 'is-transitioning');
    this.hub.classList.remove('hub-absorbing', 'hub-charging', 'hub-anticipation', 'hub-bursting', 'hub-hot', 'has-preview');
    this.hub.classList.add('hub-scattering');
    this.liquidLayer.classList.remove('active');
    this.liquidLayer.innerHTML = '';

    const W = window.innerWidth;
    const H = window.innerHeight;
    this.lastW = W;
    this.lastH = H;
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

    // Precompute clean non-overlapping target positions first
    const targets: Array<{ x: number; y: number; ang: number }> = [];
    this.bodies.forEach((b, i) => {
      b.size = size;
      b.radius = rad;
      b.el.style.width = `${size}px`;
      b.el.style.height = `${size}px`;
      const frac = (i + 0.5) / Math.max(1, this.bodies.length);
      const ang = i * golden + 0.35;
      const ring = Math.sqrt(frac);
      b.x = Math.max(pad, Math.min(W - pad, cx + Math.cos(ang) * (hubClear + ring * (maxRx - hubClear))));
      b.y = Math.max(pad, Math.min(H - pad, cy + Math.sin(ang) * (hubClear * 0.92 + ring * (maxRy - hubClear * 0.92))));
      targets.push({ x: b.x, y: b.y, ang });
    });
    for (let iter = 0; iter < 24; iter++) {
      this.resolveOverlapsOnly(W, H, cx, cy, hubClear);
    }
    this.bodies.forEach((b, i) => {
      targets[i].x = b.x;
      targets[i].y = b.y;
      b.el.classList.remove('is-converging', 'is-picked', 'is-dragging');
      b.el.style.opacity = '0';
      b.dragging = false;
    });

    // Scatter outward smoothly from center "+" to target constellation!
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
          // Springy cubic-out burst with slight overshoot
          const inv = 1 - local;
          const ease = 1 - inv * inv * inv;
          const px = cx + (tg.x - cx) * ease;
          const py = cy + (tg.y - cy) * ease;
          const sc = 0.28 + 0.72 * ease;
          const rot = Math.sin(b.phase) * b.rotAmp * ease;
          b.el.style.opacity = Math.min(1, local * 2.2).toFixed(3);
          b.el.style.transform =
            `translate3d(${(px - b.size * 0.5).toFixed(1)}px, ${(py - b.size * 0.5).toFixed(1)}px, 0) ` +
            `rotate(${rot.toFixed(2)}deg) scale(${sc.toFixed(3)})`;
        }
        if (elapsed < scatterMs) {
          requestAnimationFrame(tick);
        } else {
          resolve();
        }
      };
      requestAnimationFrame(tick);
    });

    // Hand off cleanly to live 2D collision physics with gentle outward residual velocity!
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
      b.el.style.opacity = '1';
    });
    this.hub.classList.remove('hub-scattering');
    this.active = true;
    this.transitioning = false;
    this.syncDomTransforms();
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
      // Split larger frame deltas into 2 crisp substeps so chain collisions stay rock-solid at any refresh rate
      const substeps = rawDt > 0.018 ? 2 : 1;
      const subDt = rawDt / substeps;
      const tSec = now * 0.001;
      for (let s = 0; s < substeps; s++) {
        this.stepPhysics(subDt, tSec);
      }
      this.syncDomTransforms();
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

      const damp = Math.exp(-0.62 * dt);
      b.vx *= damp;
      b.vy *= damp;
      const spd = Math.hypot(b.vx, b.vy);
      if (spd < 14) {
        const boost = (14 - spd) * 0.35 * dt;
        const dirAng = b.phase + t * 0.3;
        b.vx += Math.cos(dirAng) * boost * 10;
        b.vy += Math.sin(dirAng) * boost * 10;
      } else if (spd > 950) {
        const s = 950 / spd;
        b.vx *= s;
        b.vy *= s;
      }

      b.x += b.vx * dt;
      b.y += b.vy * dt;
      const targetRot = Math.sin(t * b.rotFreq + b.phase) * b.rotAmp;
      b.vrot = b.vrot * Math.exp(-1.15 * dt) + (targetRot - b.rot) * 1.45 * dt;
      b.rot = Math.max(-24, Math.min(24, b.rot + b.vrot * dt));
    }

    // 2. Unified iterative constraint solver (4 passes):
    //    Resolve block-to-block + hub + viewport boundaries TOGETHER in every pass
    //    so chain pushes against walls or the center hub never jitter or snap!
    const restitution = 0.88;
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
          const overlap = (minDist - dist) * 0.92;

          if (a.dragging && !b.dragging) {
            b.x += nx * overlap;
            b.y += ny * overlap;
          } else if (b.dragging && !a.dragging) {
            a.x -= nx * overlap;
            a.y -= ny * overlap;
          } else if (!a.dragging && !b.dragging) {
            a.x -= nx * overlap * 0.5;
            a.y -= ny * overlap * 0.5;
            b.x += nx * overlap * 0.5;
            b.y += ny * overlap * 0.5;
          }

          const rvx = b.vx - a.vx;
          const rvy = b.vy - a.vy;
          const vn = rvx * nx + rvy * ny;
          if (vn < 0) {
            if (a.dragging && !b.dragging) {
              b.vx -= (1 + restitution) * vn * nx;
              b.vy -= (1 + restitution) * vn * ny;
              b.vrot += (nx * rvy - ny * rvx) * 0.032;
            } else if (b.dragging && !a.dragging) {
              a.vx += (1 + restitution) * vn * nx;
              a.vy += (1 + restitution) * vn * ny;
              a.vrot -= (nx * rvy - ny * rvx) * 0.032;
            } else if (!a.dragging && !b.dragging) {
              const imp = -(1 + restitution) * vn * 0.5;
              a.vx -= imp * nx;
              a.vy -= imp * ny;
              b.vx += imp * nx;
              b.vy += imp * ny;
              const spin = (nx * rvy - ny * rvx) * 0.022;
              a.vrot -= spin;
              b.vrot += spin;
            }
          }
        }
      }

      // Enforce viewport walls & center "+" hub exclusion inside every pass
      for (let i = 0; i < n; i++) {
        const b = this.bodies[i];
        if (b.dragging) continue;
        const pad = b.radius + 14;
        if (b.x < pad) {
          b.x = pad;
          if (b.vx < 0) b.vx = -b.vx * 0.84;
        } else if (b.x > W - pad) {
          b.x = W - pad;
          if (b.vx > 0) b.vx = -b.vx * 0.84;
        }
        if (b.y < pad) {
          b.y = pad;
          if (b.vy < 0) b.vy = -b.vy * 0.84;
        } else if (b.y > H - pad) {
          b.y = H - pad;
          if (b.vy > 0) b.vy = -b.vy * 0.84;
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
            b.vx -= 1.84 * vn * nx;
            b.vy -= 1.84 * vn * ny;
          }
        }
      }
    }
  }

  private syncDomTransforms(): void {
    for (const b of this.bodies) {
      const half = b.size * 0.5;
      const scale = b.dragging ? 1.09 : 1.0;
      b.el.style.transform =
        `translate3d(${(b.x - half).toFixed(1)}px, ${(b.y - half).toFixed(1)}px, 0) ` +
        `rotate(${b.rot.toFixed(2)}deg) scale(${scale})`;
    }
  }
}
