const CACHE_NAME = "nova-ai-shell-v4";
const APP_SHELL = ["./", "./index.html", "./styles.css", "./app.js", "./config.js", "./manifest.webmanifest", "./assets/nova-icon.svg"];
const APP_SHELL_PATHS = new Set(APP_SHELL.map(asset => new URL(asset, self.registration.scope).pathname));

self.addEventListener("install", event => {
  self.skipWaiting();
  event.waitUntil(caches.open(CACHE_NAME).then(cache => cache.addAll(APP_SHELL)));
});

self.addEventListener("activate", event => {
  event.waitUntil(Promise.all([
    self.clients.claim(),
    caches.keys().then(keys => Promise.all(
      keys.filter(key => key.startsWith("nova-ai-shell-") && key !== CACHE_NAME).map(key => caches.delete(key))
    ))
  ]));
});

self.addEventListener("fetch", event => {
  if (event.request.method !== "GET") return;

  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin) return;

  // Never cache API responses, including private account, memory or document data.
  if (url.pathname.split("/").includes("api")) return;

  // Cache only the explicit static app shell. All other requests remain network-only.
  if (!APP_SHELL_PATHS.has(url.pathname)) return;

  event.respondWith((async () => {
    const cache = await caches.open(CACHE_NAME);
    const cached = await cache.match(event.request);
    if (cached) return cached;

    const response = await fetch(event.request);
    if (response.ok && response.type === "basic") {
      await cache.put(event.request, response.clone());
    }
    return response;
  })());
});
