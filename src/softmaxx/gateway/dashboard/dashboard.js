// Reads /stats every few seconds and draws it. Every value goes in as text or as
// a number, never as markup: tenant names are chosen by clients.
'use strict';

const EVERY_MS = 3000;
const KEEP = 100; // samples in the chart: five minutes
const TOP_TENANTS = 20;
const KEY = 'softmaxx-dashboard-key';
const SAVED = ['hit', 'semantic', 'coalesced'];
const PAID = ['miss', 'bypass'];
const OUTCOMES = {
  hit: 'Asked before, served from the cache',
  semantic: 'Close enough to an earlier question',
  coalesced: 'Joined the same question already running',
  miss: 'Sent to the model',
  bypass: 'Sent to the model, not cacheable',
  throttled: 'Refused, tenant over its limit',
  shed: 'Refused, queue full or too late',
  upstream_error: 'The model server failed',
};

const $ = (id) => document.getElementById(id);
const whole = (n) => Math.round(n).toLocaleString('en-US');
const short = (n) => n < 1e5 ? whole(n)
  : new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 }).format(n);
const percent = (part, all) => {
  if (!all) return '–';
  const p = 100 * part / all;
  // Never round a few failures away to 0%, or nearly everything up to 100%.
  if (p > 0 && p < 1) return '<1%';
  if (p > 99 && p < 100) return '>99%';
  return `${Math.round(p)}%`;
};
const dollars = (n) => n > 0 && n < 0.01 ? '<$0.01'
  : `$${n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
const time = (s) => s === undefined ? '–' : s >= 1 ? `${+s.toFixed(1)} s`
  : s >= 0.01 ? `${Math.round(s * 1000)} ms` : `${+(s * 1000).toFixed(1)} ms`;
const rate = (n) => n >= 10 || n === 0 ? whole(n) : n.toFixed(1);
const total = (of, names) => names.reduce((sum, k) => sum + (of[k] || 0), 0);

function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}

// Rows are lists of cells: text, or a node.
function table(id, head, rows) {
  const heads = el('tr');
  for (const h of head) { const th = el('th', h); th.scope = 'col'; heads.append(th); }
  const body = el('tbody');
  for (const row of rows) {
    const tr = el('tr');
    for (const cell of row) {
      const td = el('td');
      td.append(cell);
      tr.append(td);
    }
    if (row.length) tr.firstChild.title = tr.firstChild.textContent;
    body.append(tr);
  }
  const thead = el('thead');
  thead.append(heads);
  $(id).replaceChildren(...head.length ? [thead, body] : [body]);
}

function share(part, all, cls) {
  const cell = el('span');
  const bar = el('span', undefined, 'bar-cell');
  const fill = el('i', undefined, cls);
  fill.style.width = `${all ? 100 * part / all : 0}%`;
  if (part) bar.append(fill);
  cell.append(bar, el('span', percent(part, all), 'part'));
  return cell;
}

let samples = []; // {at, seconds, saved, paid}: counts within one interval
let last = null;
let paused = false;
let timer;

function sample(g) {
  const now = { at: Date.now(), requests: g.requests, saved: 0, paid: 0 };
  now.saved = total(g, SAVED.map((k) => `requests_${k}`));
  now.paid = total(g, PAID.map((k) => `requests_${k}`));
  if (last && (now.saved < last.saved || now.paid < last.paid)) { samples = []; last = null; } // restarted
  // After a pause or a hidden tab the first interval is long: its average would
  // draw one column for minutes of traffic, so the chart starts over.
  if (last && now.at - last.at > 4 * EVERY_MS) { samples = []; last = null; }
  if (last) {
    const seconds = (now.at - last.at) / 1000;
    samples.push({ at: now.at, saved: (now.saved - last.saved) / seconds, paid: (now.paid - last.paid) / seconds });
    samples = samples.slice(-KEEP);
  }
  last = now;
}

function svg(tag, attributes, text) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

function niceTop(n) {
  if (n <= 1) return 1;
  const unit = 10 ** Math.floor(Math.log10(n));
  return [1, 2, 4, 5, 10].map((m) => m * unit).find((top) => top >= n);
}

function drawChart() {
  const chart = $('chart');
  const { width, height } = chart.getBoundingClientRect();
  if (!width) return;
  const left = 40, bottom = 24, headroom = 8;
  const columns = width < 620 ? KEEP / 2 : KEEP;
  const step = (width - left) / columns;
  const shown = samples.slice(-columns);
  const top = niceTop(Math.max(...shown.map((s) => s.saved + s.paid), 0));
  const floor = height - bottom;
  const y = (v) => floor - (floor - headroom) * v / top;
  const parts = [];
  for (const v of [0, top / 2, top]) {
    parts.push(svg('line', { x1: left, x2: width, y1: y(v), y2: y(v) }),
      svg('text', { x: left - 8, y: y(v) + 4, 'text-anchor': 'end' }, +v.toFixed(1)));
  }
  const minutes = columns * EVERY_MS / 60000;
  parts.push(svg('text', { x: left, y: height - 4 }, `${minutes} min ago`),
    svg('text', { x: width, y: height - 4, 'text-anchor': 'end' }, 'now'));
  shown.forEach((s, i) => {
    const x = width - (shown.length - i) * step;
    const w = Math.max(step - 2, 1);
    const paid = floor - y(s.paid), saved = floor - y(s.saved);
    const gap = paid && saved > 2 ? 2 : 0;
    if (paid) parts.push(svg('rect', { class: 'paid', x, width: w, y: floor - paid, height: paid }));
    if (saved) parts.push(svg('rect', { class: 'saved', x, width: w, y: floor - paid - saved, height: saved - gap }));
  });
  chart.replaceChildren(...parts);
  chart.aim = { left, step, width, shown, floor };
}

function aim(event) {
  const a = $('chart').aim;
  const tip = $('tip');
  $('chart').querySelector('.aim')?.remove();
  tip.hidden = true;
  if (!a || !event) return;
  const x = event.clientX - $('chart').getBoundingClientRect().left;
  const i = a.shown.length - 1 - Math.floor((a.width - x) / a.step);
  const s = a.shown[i];
  if (!s) return;
  const at = a.width - (a.shown.length - i) * a.step;
  $('chart').prepend(svg('rect', { class: 'aim', x: at - 1, y: 0, width: a.step, height: a.floor }));
  tip.textContent = `${clock(s.at)}\n${rate(s.saved)}/s without the model\n${rate(s.paid)}/s from the model`;
  tip.hidden = false;
  tip.style.left = `${Math.min(Math.max(at - tip.offsetWidth / 2, 0), a.width - tip.offsetWidth)}px`;
}

const clock = (ms) => new Date(ms).toLocaleTimeString([], { hour12: false });

function drawAlerts(s, g, answered) {
  const list = [];
  const down = (s.router?.replicas || []).filter((r) => !r.healthy).length;
  if (s.drain?.draining) list.push(['This gateway is shutting down and finishing the requests it has.']);
  if (s.shared_cache && !s.shared_cache.available) list.push(['The shared cache does not answer. This gateway goes on with its own memory.']);
  if (down) list.push([`${down} of ${s.router.replicas.length} model servers ${down === 1 ? 'is' : 'are'} out of rotation after failing.`]);
  if (g.requests_upstream_error) list.push([`${whole(g.requests_upstream_error)} requests failed because the model server did.`]);
  if (answered >= 20 && g.requests_bypass / answered > 0.2) {
    list.push([`${percent(g.requests_bypass, answered)} of answers could not be cached. Only requests with temperature 0 that ask for one answer can be.`, 'hint']);
  }
  const now = list.map(([text]) => text).join();
  if ($('alerts').dataset.now === now) return; // or a screen reader says it every time
  $('alerts').dataset.now = now;
  $('alerts').replaceChildren(...list.map(([text, cls]) => el('li', text, cls)));
}

function drawTotals(s, g, saved, paid) {
  const answered = saved + paid;
  // Without --price-per-mtok the gateway's own total is zero; a ledger with
  // model prices still knows.
  const ledger = ledgerRows(s).reduce((sum, [, t]) => sum + t.saved_dollars, 0);
  const own = g.saved_dollars > 0;
  $('rate').textContent = percent(saved, answered);
  $('dollars').textContent = own ? dollars(g.saved_dollars) : ledger > 0 ? dollars(ledger) : '–';
  $('dollars-note').textContent = own ? 'an estimate, at your --price-per-mtok' : ledger > 0 ? 'from the usage ledger'
    : g.saved_tokens ? 'set --price-per-mtok to see this' : '';
  $('tokens').textContent = short(g.saved_tokens);
  $('requests').textContent = short(total(g, Object.keys(OUTCOMES).map((k) => `requests_${k}`)));
  $('requests-note').textContent = `${whole(s.drain?.in_flight || 0)} running now`;
  $('lane-saved').style.flexGrow = saved;
  $('lane-paid').style.flexGrow = paid;
  $('lane-saved').hidden = !saved;
  $('lane-paid').hidden = !paid;
  $('lane-saved-text').textContent = `${whole(saved)} without the model`;
  $('lane-paid-text').textContent = `${whole(paid)} from the model`;
}

function drawOutcomes(g) {
  const all = total(g, Object.keys(OUTCOMES).map((k) => `requests_${k}`));
  const rows = Object.entries(OUTCOMES).filter(([k]) => g[`requests_${k}`]).map(([k, name]) => {
    const n = g[`requests_${k}`];
    const mean = g.mean_latency_s[k];
    const within = (q) => mean === undefined ? '–' : g.latency_within_s[k][q] === null ? 'over 30 s' : time(g.latency_within_s[k][q]);
    const cls = SAVED.includes(k) ? 'saved' : PAID.includes(k) ? 'paid' : '';
    return [name, whole(n), share(n, all, cls), time(mean), within('p50'), within('p95')];
  });
  table('outcomes', ['Outcome', 'Requests', 'Share', 'Average', 'Half within', '95% within'], rows);
}

function drawQueue(q) {
  if (!q) {
    $('queue').replaceChildren(el('p', 'No limit is set, so nothing waits here. --max-concurrency holds requests back when the model server is full.', 'soft'));
    return;
  }
  if (!$('queue-table')) {
    const t = el('table');
    t.id = 'queue-table';
    $('queue').replaceChildren(t);
  }
  table('queue-table', [], [
    ['Model calls running', `${q.active} of ${q.max_concurrency}`],
    ['Requests waiting', whole(q.queue_depth + q.batch_queue_depth)],
    ['Oldest batch request has waited', q.batch_queue_depth ? time(q.batch_oldest_wait_seconds) : '–'],
    ['Longest the queue has been', whole(q.max_queue_depth)],
    ['Average wait of those that waited', q.queued ? time(q.queue_wait_seconds / q.queued) : '–'],
    ['Refused, queue full', whole(q.shed_queue_full)],
    ['Refused, too late to answer in time', whole(q.shed_deadline)],
  ]);
}

function drawCaches(s) {
  const rows = [['Exact answers', whole(s.cache.entries), whole(s.cache.hits)]];
  if (s.semantic) rows.push(['Similar questions', whole(s.semantic.entries), whole(s.semantic.hits)]);
  for (const [k, name] of [['embeddings', 'Embeddings'], ['rerank', 'Reranking']]) {
    if (s[k]?.requests) rows.push([name, whole(s[k].entries), whole(s[k].hits)]);
  }
  table('caches', ['Cache', 'Stored', 'Hits'], rows);
}

function drawReplicas(router) {
  $('replicas-card').hidden = !router;
  if (!router) return;
  const all = router.replicas.reduce((sum, r) => sum + r.requests, 0);
  $('policy').textContent = `Routing: ${router.policy.replaceAll('_', ' ')}`;
  table('replicas', ['Server', 'State', 'Running', 'Requests', 'Share', 'Failures', 'Prompt reused'], router.replicas.map((r, i) => [
    r.url || `Server ${i + 1}`, r.healthy ? 'Up' : el('span', 'Out of rotation', 'bad'), whole(r.in_flight), whole(r.requests),
    share(r.requests, all), whole(r.failures),
    r.cached_tokens === null ? 'not reported' : percent(r.cached_tokens, r.prompt_tokens),
  ]));
}

// The ledger keeps "refused", a count, beside its tenants.
const ledgerRows = (s) => Object.entries(s.ledger || {}).filter(([, t]) => typeof t === 'object');

function drawTenants(s) {
  const limits = s.tenants || {};
  const spend = Object.fromEntries(ledgerRows(s));
  const names = [...new Set([...Object.keys(limits), ...Object.keys(spend)])];
  $('tenants-card').hidden = !names.length;
  const requests = (n) => (limits[n] || spend[n]).requests;
  names.sort((a, b) => requests(b) - requests(a));
  const more = names.length - TOP_TENANTS;
  $('tenants-note').textContent = [
    more > 0 ? `The ${TOP_TENANTS} busiest of ${names.length}; all are in /stats.` : '',
    s.ledger ? 'Dollars are from the usage ledger, which may reach back before this start.' : '',
  ].filter(Boolean).join(' ');
  const head = ['Tenant', 'Requests', 'Without the model', 'Tokens saved', 'Over limit'];
  if (s.ledger) head.push('Spent', 'Saved', 'Spent today');
  table('tenants', head, names.slice(0, TOP_TENANTS).map((n) => {
    const t = limits[n] || spend[n];
    const by = t.by_outcome || t.outcomes;
    const saved = total(by, SAVED);
    const row = [n, whole(t.requests), percent(saved, saved + total(by, PAID)), short(t.saved_tokens), whole(limits[n]?.throttled || 0)];
    if (s.ledger) {
      const l = spend[n];
      const cap = l?.budget.cap_dollars;
      const today = l ? dollars(l.budget.spent_dollars) + (cap == null ? '' : ` of ${dollars(cap)}`) : '–';
      row.push(l ? dollars(l.billed_dollars) : '–', l ? dollars(l.saved_dollars) : '–',
        cap != null && l.budget.spent_dollars >= cap ? el('span', today, 'bad') : today);
    }
    return row;
  }));
}

function drawSamples() {
  table('samples', ['Time', 'Without the model, per second', 'From the model, per second'],
    samples.slice(-20).reverse().map((s) => [clock(s.at), rate(s.saved), rate(s.paid)]));
}

function draw(s) {
  const g = s.gateway;
  const saved = total(g, SAVED.map((k) => `requests_${k}`));
  const paid = total(g, PAID.map((k) => `requests_${k}`));
  sample(g);
  $('version').textContent = s.version;
  $('totals').hidden = $('board').hidden = $('pause').hidden = false;
  $('key-form').hidden = true;
  const quiet = !Object.keys(OUTCOMES).some((k) => g[`requests_${k}`]);
  $('empty').hidden = !quiet;
  $('traffic').hidden = $('outcomes-card').hidden = quiet;
  drawTotals(s, g, saved, paid);
  drawAlerts(s, g, saved + paid);
  drawChart();
  drawSamples();
  drawOutcomes(g);
  drawQueue(s.scheduler);
  drawCaches(s);
  drawReplicas(s.router);
  drawTenants(s);
}

function state(text, cls) {
  if ($('state').textContent !== text) $('state').textContent = text;
  $('state').className = `mono state ${cls || ''}`;
}

function askForKey(refused) {
  sessionStorage.removeItem(KEY);
  $('key-form').hidden = false;
  $('totals').hidden = $('board').hidden = $('pause').hidden = $('forget').hidden = true;
  $('key-problem').textContent = refused ? 'That key may not read this page.' : '';
  state('Locked');
  $('key').focus();
}

async function read() {
  clearTimeout(timer);
  if (paused || document.hidden) return;
  const key = sessionStorage.getItem(KEY);
  try {
    const reply = await fetch('stats', {
      headers: key ? { Authorization: `Bearer ${key}` } : {}, cache: 'no-store', signal: AbortSignal.timeout(10000),
    });
    if (reply.status === 401) return askForKey(Boolean(key));
    if (!reply.ok) throw new Error(`HTTP ${reply.status}`);
    const stats = await reply.json();
    if (paused || key !== sessionStorage.getItem(KEY)) return; // asked before that press
    showExample(key);
    draw(stats);
    $('forget').hidden = !key;
    state('Live', 'live');
  } catch (error) {
    console.error(error);
    state(last ? `No answer, numbers are from ${clock(last.at)}` : 'No answer from the gateway', 'lost');
  }
  clearTimeout(timer);
  timer = setTimeout(read, EVERY_MS);
}

function showExample(key) {
  $('example').textContent = `curl ${new URL('v1/chat/completions', location.href)} \\${key ? `
  -H 'Authorization: Bearer YOUR_KEY' \\` : ''}
  -H 'Content-Type: application/json' \\
  -d '{"model": "YOUR_MODEL", "temperature": 0, "messages": [{"role": "user", "content": "Hello"}]}'`;
}
$('key-form').addEventListener('submit', (event) => {
  event.preventDefault();
  sessionStorage.setItem(KEY, $('key').value.trim());
  $('key').value = '';
  read();
});
$('forget').addEventListener('click', () => { clearTimeout(timer); samples = []; last = null; askForKey(false); });
$('pause').addEventListener('click', () => {
  paused = !paused;
  $('pause').textContent = paused ? 'Resume' : 'Pause';
  $('pause').setAttribute('aria-pressed', paused);
  if (paused) state(`Paused at ${clock(last.at)}`);
  else read();
});
$('chart').addEventListener('pointermove', aim);
$('chart').addEventListener('pointerleave', () => aim());
document.addEventListener('visibilitychange', read);
addEventListener('resize', drawChart);
read();
