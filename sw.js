'use strict';
// Offline-Betrieb: sofort aus dem Cache laden, im Hintergrund für den nächsten Start aktualisieren.
// Bei jeder Änderung an den Dateien hochzählen, damit Updates sicher ankommen.
const SHELL = 'app-v2';
const SHARED = 'geteilt';
const FILES = ['./', 'index.html', 'manifest.json', 'icon-192.png', 'icon-512.png', 'icon-maskable-512.png'];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(SHELL).then(c => c.addAll(FILES.map(f => new Request(f, { cache: 'reload' })))).then(() => self.skipWaiting()));
});

self.addEventListener('activate', e => {
  e.waitUntil((async () => {
    for (const key of await caches.keys()) {
      if (key.startsWith('app-') && key !== SHELL) await caches.delete(key);
    }
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', e => {
  const url = new URL(e.request.url);
  if (url.origin !== location.origin) return;
  if (e.request.method === 'POST' && url.pathname.endsWith('/share-target')) {
    e.respondWith(receiveShare(e.request));
  } else if (e.request.method === 'GET') {
    const cached = caches.open(SHELL).then(c => c.match(e.request, { ignoreSearch: true }));
    const fresh = fetch(e.request).then(async res => {
      if (res.ok && await cached) await (await caches.open(SHELL)).put(url.origin + url.pathname, res.clone());
      return res;
    });
    e.waitUntil(fresh.catch(() => {}));
    e.respondWith(cached.then(hit => hit || fresh));
  }
});

// Fotos aus „Teilen“ kurz zwischenlagern; die App holt sie ab und löscht sie sofort.
async function receiveShare(request) {
  const files = (await request.formData()).getAll('fotos').filter(f => f instanceof File);
  const cache = await caches.open(SHARED);
  const stamp = Date.now();
  for (const [i, f] of files.entries()) {
    await cache.put(`geteilt/${stamp}-${String(i).padStart(4, '0')}`, new Response(f, {
      headers: { 'Content-Type': f.type || 'application/octet-stream', 'X-Name': encodeURIComponent(f.name) },
    }));
  }
  return Response.redirect('./?geteilt=1', 303);
}
