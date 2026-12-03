import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DIST_DIR = path.join(__dirname, 'dist');
const PORT = Number(process.env.PORT || 8000);
const HOST = '127.0.0.1';

const ASSETS_PUBLIC_BASE = (
  process.env.GARDEN_ASSETS_PUBLIC_BASE ||
  `https://garden-assets.tripolabs.com/projects/${process.env.GARDEN_PROJECT || 'anyhair'}/public/`
).replace(/\/+$/, '') + '/';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.glb': 'model/gltf-binary',
  '.gltf': 'model/gltf+json',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
};

function setIsolationHeaders(res) {
  res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
  res.setHeader('Cross-Origin-Embedder-Policy', 'credentialless');
  res.setHeader('Cross-Origin-Resource-Policy', 'cross-origin');
}

function safeResolve(relPath) {
  const cleaned = path.posix.normalize('/' + relPath).replace(/^\/+/, '');
  const full = path.join(DIST_DIR, cleaned);
  if (!full.startsWith(DIST_DIR)) return null;
  return { cleaned, full };
}

const server = http.createServer(async (req, res) => {
  try {
    setIsolationHeaders(res);
    const reqUrl = new URL(req.url || '/', `http://${HOST}:${PORT}`);
    let pathname = decodeURIComponent(reqUrl.pathname);
    if (pathname === '/' || pathname === '') pathname = '/index.html';

    const resolved = safeResolve(pathname);
    if (!resolved) {
      res.writeHead(400);
      res.end('Bad Request');
      return;
    }

    let filePath = resolved.full;
    if (fs.existsSync(filePath) && fs.statSync(filePath).isDirectory()) {
      filePath = path.join(filePath, 'index.html');
    }

    if (fs.existsSync(filePath) && fs.statSync(filePath).isFile()) {
      const ext = path.extname(filePath).toLowerCase();
      res.setHeader('Content-Type', MIME[ext] || 'application/octet-stream');
      if (ext === '.html' || resolved.cleaned.startsWith('wasm/')) {
        res.setHeader('Cache-Control', 'no-cache');
      } else if (resolved.cleaned.startsWith('assets/')) {
        res.setHeader('Cache-Control', 'public, max-age=31536000, immutable');
      } else {
        res.setHeader('Cache-Control', 'public, max-age=3600');
      }
      const stat = fs.statSync(filePath);
      res.setHeader('Content-Length', stat.size);
      res.writeHead(200);
      if (req.method === 'HEAD') {
        res.end();
        return;
      }
      fs.createReadStream(filePath).pipe(res);
      return;
    }

    // Samples live in Garden Object Storage + Global CDN (public/samples/*)
    if (resolved.cleaned.startsWith('samples/')) {
      const cdnUrl = ASSETS_PUBLIC_BASE + resolved.cleaned;
      const upstream = await fetch(cdnUrl, { method: req.method === 'HEAD' ? 'HEAD' : 'GET' });
      if (upstream.ok) {
        const ext = path.extname(resolved.cleaned).toLowerCase();
        const ct = upstream.headers.get('content-type') || MIME[ext] || 'application/octet-stream';
        const cl = upstream.headers.get('content-length');
        const encoding = upstream.headers.get('content-encoding');
        res.setHeader('Content-Type', ct);
        // Node fetch automatically decodes compressed bodies, so only forward Content-Length when uncompressed
        if (cl && !encoding) res.setHeader('Content-Length', cl);
        res.setHeader('Cache-Control', ext === '.json' ? 'public, max-age=300' : 'public, max-age=86400');
        res.writeHead(200);
        if (req.method === 'HEAD' || !upstream.body) {
          res.end();
          return;
        }
        const reader = upstream.body.getReader();
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (!res.write(value)) {
            await new Promise((r) => res.once('drain', r));
          }
        }
        res.end();
        return;
      }
      res.writeHead(upstream.status);
      res.end('Asset not found');
      return;
    }

    // Fallback to index.html for SPA/subpath root
    const indexPath = path.join(DIST_DIR, 'index.html');
    if (fs.existsSync(indexPath)) {
      res.setHeader('Content-Type', 'text/html; charset=utf-8');
      res.setHeader('Cache-Control', 'no-cache');
      res.writeHead(200);
      fs.createReadStream(indexPath).pipe(res);
      return;
    }

    res.writeHead(404);
    res.end('Not Found');
  } catch (err) {
    console.error('[AnyHair server error]', err);
    if (!res.headersSent) {
      res.writeHead(500);
      res.end('Internal Server Error');
    } else {
      res.end();
    }
  }
});

server.listen(PORT, HOST, () => {
  console.log(`AnyHair WebGPU Studio listening on http://${HOST}:${PORT} (assets=${ASSETS_PUBLIC_BASE})`);
});
