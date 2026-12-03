/* Cross-Origin Isolation Service Worker for static hosts without custom COOP/COEP headers (e.g. GitHub Pages).
 * Automatically no-ops when the server already provides crossOriginIsolated (localhost, Garden). */
if (typeof window === 'undefined') {
  self.addEventListener('install', () => self.skipWaiting());
  self.addEventListener('activate', (event) => event.waitUntil(self.clients.claim()));

  self.addEventListener('fetch', (event) => {
    const req = event.request;
    if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
    event.respondWith(
      fetch(req)
        .then((res) => {
          if (res.status === 0) return res;
          const headers = new Headers(res.headers);
          headers.set('Cross-Origin-Embedder-Policy', 'credentialless');
          headers.set('Cross-Origin-Opener-Policy', 'same-origin');
          headers.set('Cross-Origin-Resource-Policy', 'cross-origin');
          return new Response(res.body, {
            status: res.status,
            statusText: res.statusText,
            headers,
          });
        })
        .catch((err) => {
          console.error('[coi-sw]', err);
          throw err;
        }),
    );
  });
} else {
  (() => {
    if (window.crossOriginIsolated) return;
    if (!window.isSecureContext || !('serviceWorker' in navigator)) return;
    const reloadedKey = 'anyhair_coi_reloaded';
    navigator.serviceWorker
      .register(new URL('./coi-serviceworker.js', window.location.href).href)
      .then((reg) => {
        const triggerReload = () => {
          if (window.crossOriginIsolated) return;
          if (sessionStorage.getItem(reloadedKey) === '1') return;
          sessionStorage.setItem(reloadedKey, '1');
          window.location.reload();
        };
        if (reg.active && !navigator.serviceWorker.controller) {
          triggerReload();
        } else {
          reg.addEventListener('updatefound', () => {
            const worker = reg.installing;
            if (!worker) return;
            worker.addEventListener('statechange', () => {
              if (worker.state === 'activated') triggerReload();
            });
          });
        }
      })
      .catch((err) => console.warn('[coi-sw] register failed:', err));
  })();
}
