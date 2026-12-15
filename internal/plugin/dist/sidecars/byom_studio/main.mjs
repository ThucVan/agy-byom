import { readFileSync, statSync } from 'node:fs';
import { SidecarApp, Response } from 'sidecar_sdk';

const GATEWAY = (process.env.AGY_BYOM_URL || 'http://127.0.0.1:24180').replace(/\/+$/, '');

async function proxyGateway(path, opts = {}, timeoutMs = 20000) {
  try {
    const res = await fetch(`${GATEWAY}${path}`, {
      ...opts,
      headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) },
      signal: AbortSignal.timeout(timeoutMs),
    });
    const text = await res.text();
    let data;
    try {
      data = JSON.parse(text);
    } catch {
      data = { raw: text };
    }
    return new Response(JSON.stringify(data), {
      status: res.status,
      contentType: 'application/json; charset=utf-8',
    });
  } catch (err) {
    return new Response(JSON.stringify({ offline: true, error: String(err?.message || err) }), {
      status: 503,
      contentType: 'application/json; charset=utf-8',
    });
  }
}

const HTML_PATH = new URL('./ui.html', import.meta.url);
let htmlCache = { mtimeMs: -1, html: null };

function loadHTML() {
  try {
    const mtimeMs = statSync(HTML_PATH).mtimeMs;
    if (htmlCache.html === null || mtimeMs !== htmlCache.mtimeMs) {
      htmlCache = { mtimeMs, html: readFileSync(HTML_PATH, 'utf8') };
    }
  } catch (err) {
    if (htmlCache.html === null) throw err;
  }
  return htmlCache.html;
}

const app = new SidecarApp();

app.page('/', () => new Response(loadHTML(), { contentType: 'text/html; charset=utf-8' }));

app.api('/api/overview', () => proxyGateway('/api/v1/overview'), 'GET');
app.api('/api/presets', () => proxyGateway('/api/v1/presets'), 'GET');
app.api('/api/config/export', () => proxyGateway('/api/v1/config/export?format=json'), 'GET');
app.api('/api/config/export/base64', () => proxyGateway('/api/v1/config/export?format=base64'), 'GET');
app.api('/api/config/import', (data) => proxyGateway('/api/v1/config/import', { method: 'POST', body: JSON.stringify(data || {}) }), 'POST');
app.api('/api/config', () => proxyGateway('/api/v1/config'), 'GET');
app.api('/api/config', (data) => proxyGateway('/api/v1/config?sync=1', { method: 'PUT', body: JSON.stringify(data || {}) }), 'PUT');
app.api('/api/test', (data) => proxyGateway('/api/v1/providers/test', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}, 50000), 'POST');
app.api('/api/test-tools', (data) => proxyGateway('/api/v1/providers/test-tools', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}, 30000), 'POST');
app.api('/api/models', (data) => proxyGateway('/api/v1/providers/models', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}, 50000), 'POST');
app.api('/api/detect-local', () => proxyGateway('/api/v1/providers/detect-local'), 'GET');
app.api('/api/kiro/signin', (data) => proxyGateway('/api/v1/kiro/signin', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}, 30000), 'POST');
app.api('/api/kiro/signin/status', () => proxyGateway('/api/v1/kiro/signin/status'), 'GET');
app.api('/api/kiro/signin/cancel', (data) => proxyGateway('/api/v1/kiro/signin/cancel', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}), 'POST');
app.api('/api/kiro/usage', () => proxyGateway('/api/v1/kiro/usage'), 'GET');
app.api('/api/kiro/usage', (data) => proxyGateway('/api/v1/kiro/usage', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}, 30000), 'POST');
app.api('/api/kiro/signout', (data) => proxyGateway('/api/v1/kiro/signout', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}), 'POST');
app.api('/api/anthropic/signin', (data) => proxyGateway('/api/v1/anthropic/signin', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}), 'POST');
app.api('/api/anthropic/signin/status', () => proxyGateway('/api/v1/anthropic/signin/status'), 'GET');
app.api('/api/anthropic/signin/code', (data) => proxyGateway('/api/v1/anthropic/signin/code', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}, 55000), 'POST');
app.api('/api/anthropic/signin/cancel', (data) => proxyGateway('/api/v1/anthropic/signin/cancel', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}), 'POST');
app.api('/api/anthropic/signout', (data) => proxyGateway('/api/v1/anthropic/signout', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}), 'POST');
app.api('/api/anthropic/models', (data) => proxyGateway('/api/v1/anthropic/models', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}, 30000), 'POST');
app.api('/api/chatgpt/accounts', () => proxyGateway('/api/v1/chatgpt/accounts'), 'GET');
app.api('/api/chatgpt/signin', (data) => proxyGateway('/api/v1/chatgpt/signin', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}, 30000), 'POST');
app.api('/api/chatgpt/signin/status', () => proxyGateway('/api/v1/chatgpt/signin/status'), 'GET');
app.api('/api/chatgpt/cancel', (data) => proxyGateway('/api/v1/chatgpt/cancel', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}), 'POST');
app.api('/api/chatgpt/import-codex', (data) => proxyGateway('/api/v1/chatgpt/import-codex', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}), 'POST');
app.api('/api/chatgpt/activate', (data) => proxyGateway('/api/v1/chatgpt/activate', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}), 'POST');
app.api('/api/chatgpt/remove', (data) => proxyGateway('/api/v1/chatgpt/remove', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}), 'POST');
app.api('/api/chatgpt/models', (data) => proxyGateway('/api/v1/chatgpt/models', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}, 55000), 'POST');
app.api('/api/chatgpt/pool', (data) => proxyGateway('/api/v1/chatgpt/pool', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}), 'POST');
app.api('/api/chatgpt/toggle', (data) => proxyGateway('/api/v1/chatgpt/toggle', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}), 'POST');
app.api('/api/chatgpt/reorder', (data) => proxyGateway('/api/v1/chatgpt/reorder', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}), 'POST');
app.api('/api/chatgpt/reset-cooldown', (data) => proxyGateway('/api/v1/chatgpt/reset-cooldown', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}), 'POST');
app.api('/api/chatgpt/usage', () => proxyGateway('/api/v1/chatgpt/usage', {}, 18000), 'GET');
app.api('/api/chatgpt/usage', (data) => proxyGateway('/api/v1/chatgpt/usage', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}, 18000), 'POST');
app.api('/api/antigravity/sync', (data) => proxyGateway('/api/v1/antigravity/sync', { method: 'POST', body: JSON.stringify(data || {}) }), 'POST');
app.api('/api/metrics/reset', () => proxyGateway('/api/v1/metrics/reset', { method: 'POST', body: '{}' }), 'POST');
app.api('/api/breaker/reset', () => proxyGateway('/api/v1/breaker/reset', { method: 'POST', body: '{}' }), 'POST');
app.api('/api/update/status', () => proxyGateway('/api/v1/update/status'), 'GET');
app.api('/api/update/check', () => proxyGateway('/api/v1/update/check', { method: 'POST', body: '{}' }, 20000), 'POST');
app.api('/api/update/apply', (data) => proxyGateway('/api/v1/update/apply', {
  method: 'POST',
  body: JSON.stringify(data || {}),
}, 120000), 'POST');

app.run();
