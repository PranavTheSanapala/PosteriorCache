// Softmaxx page behaviour. Cache and traffic come from explainer-sim.js.
import recording from "./demo-log.js";
import { reveal } from "./brand/motion.js";

const $ = id => document.getElementById(id);
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const REPO = "https://github.com/PranavTheSanapala/softmaxx";
const escape = s => s.replace(/[&<>"]/g, c => `&#${c.charCodeAt(0)};`);

reveal();

// The nav takes the colour of the section under it.
const nav = document.querySelector(".nav");
const sections = [...document.querySelectorAll("main > section, footer")];
function tint() {
  const under = sections.findLast(s => s.getBoundingClientRect().top <= nav.offsetHeight) ?? sections[0];
  const dark = under.matches(".on-black");
  nav.classList.toggle("on-black", dark);
  nav.style.backgroundColor = dark ? "" : getComputedStyle(under).backgroundColor.replace("rgba(0, 0, 0, 0)", "#fff");
}
addEventListener("scroll", tint, { passive: true });
tint();

/** Calls tick every ms while the element is on screen and the button says so. */
function player(button, element, ms, tick) {
  let playing = !still, visible = false;
  setInterval(() => playing && visible && !document.hidden && tick(), ms);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(element);
  const set = on => { playing = on; button.textContent = on ? "Pause" : "Play"; };
  button.onclick = () => set(!playing);
  set(playing);
  return set;
}

// ---- Lanes: every line is one question of the recording, in order.
// A saved answer turns back at the gate. Only a miss goes on to the model.
const NS = "http://www.w3.org/2000/svg";
function startLanes() {
  const svg = $("lanes"), { rows } = recording;
  const speed = 0.42, dash = 64; // pixels per millisecond, pixels
  let lanes, at = 0, visible = false;

  const add = (d, className) => {
    const path = document.createElementNS(NS, "path");
    path.setAttribute("d", d);
    path.setAttribute("class", className);
    return svg.appendChild(path);
  };
  function draw() {
    const w = svg.clientWidth, h = svg.clientHeight, small = w < 700;
    if (svg.getAttribute("viewBox") === `0 0 ${w} ${h}`) return;
    const count = small ? 5 : 8, pitch = (h - 44) / count, r = pitch / 4;
    const gate = Math.round(w * (small ? 0.6 : 0.64)), end = small ? w - 34 : w - Math.max(90, (w - 1232) / 2 + 40), middle = h / 2 + 8;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.replaceChildren();
    lanes = Array.from({ length: count }, (_, i) => {
      const y = 34 + i * pitch, bend = (end - gate) * 0.55;
      return {
        in: `M0 ${y}H${gate}`,
        back: `M${gate} ${y}a${r} ${r} 0 0 1 0 ${2 * r}H0`,
        on: `M${gate} ${y}C${gate + bend} ${y} ${end - bend} ${middle} ${end} ${middle}`,
      };
    });
    for (const lane of lanes) for (const d of Object.values(lane)) add(d, "lane");
    svg.insertAdjacentHTML("beforeend", `<path class="gate" d="M${gate} 26V${h - 6}"/><circle class="model" cx="${end}" cy="${middle}" r="${small ? 9 : 13}"/>
      <text x="${small ? 16 : Math.max(40, (w - 1232) / 2)}" y="14">${small ? `${rows.length} questions` : `${rows.length} recorded questions, ${recording.backend_calls} reach the model`}</text>
      <text x="${gate}" y="14" text-anchor="middle">Softmaxx</text><text x="${end}" y="${middle - 26}" text-anchor="middle">Model</text>`);
  }
  function run(d, className, delay) {
    const path = add(d, className), length = path.getTotalLength();
    path.style.strokeDasharray = `${dash} ${length + dash}`;
    path.style.strokeDashoffset = dash;
    path.animate({ strokeDashoffset: [dash, -length] }, { delay, duration: (length + dash) / speed, fill: "both" }).onfinish = () => path.remove();
    return delay + length / speed;
  }
  function send(delay = 0) {
    const lane = lanes[(at * 3) % lanes.length], model = rows[at].how === "miss";
    at = (at + 1) % rows.length;
    const turned = run(lane.in, "ask", delay);
    run(model ? lane.on : lane.back, model ? "ask paid" : "ask saved", turned);
  }
  new ResizeObserver(draw).observe(svg);
  draw();
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(svg);
  if (still) return;
  // Start in mid-flow: these questions set out before the page opened.
  for (let k = 24; k > 0; k--) send(-k * 210);
  setInterval(() => visible && !document.hidden && send(), 210);
}
startLanes();

// ---- Request log: a recording made by benchmarks/record_demo.py
const by = { hit: "Memory", semantic: "Close match", miss: "Model" };
const story = {
  hit: "Asked before, so the saved answer went straight back. The model never saw it.",
  semantic: "Worded differently from a question already answered, and close enough to share its answer.",
  miss: "New to the gateway, so the model answered. The reply was then offered to memory.",
};
const time = ms => (ms < 10 ? ms.toFixed(1) : Math.round(ms)) + " ms";

function startLog() {
  const { rows } = recording;
  const slow = Math.max(...rows.map(r => r.ms));
  const shown = 8;
  let at = 64, picked = null, set;

  const row = (r, i) => `<li><button data-i="${i}" aria-pressed="${i === picked}"><span class="mono soft n">${i + 1}</span><span class="q">${escape(r.q)}</span><span class="tag mono ${r.how}">${by[r.how]}</span><span class="ms mono"><i class="slats ${r.how === "miss" ? "" : "fast"}" style="width:${r.ms / slow * 100}%"></i>${time(r.ms)}</span><span class="mono r tok">${r.billed ?? "stream"}</span></button></li>`;

  function look(i) {
    const r = rows[i], model = r.how === "miss";
    $("look").innerHTML = `<p class="mono soft">Request ${i + 1}</p><h3>${escape(r.q)}</h3>
      <div class="path mono" role="img" aria-label="${model ? "App to Softmaxx to model" : "App to Softmaxx, model skipped"}"><span>App</span><i></i><span class="${model ? "" : "on"}">Softmaxx</span><i class="${model ? "" : "skip"}"></i><span class="${model ? "" : "skip"}">Model</span></div>
      <p class="small">${story[r.how]}</p>
      <p class="mono head-code">X-Softmaxx: ${r.how}${r.billed === null ? "" : `<br>X-Softmaxx-Billed-Tokens: ${r.billed}<br>X-Softmaxx-Saved-Tokens: ${r.saved}`}</p>`;
  }
  function stats() {
    const done = rows.slice(0, at), calls = done.filter(r => r.how === "miss").length;
    const mid = how => { const v = done.filter(r => r.how === how).map(r => r.ms).sort((a, b) => a - b); return v[v.length >> 1]; };
    $("stats").innerHTML = [["Questions", at], ["Model calls", calls], ["Answered from memory", Math.round((1 - calls / at) * 100) + "%"], ["Typical wait: memory, model", `${mid("hit").toFixed(1)} / ${Math.round(mid("miss"))} ms`]]
      .map(([k, v]) => `<div><p class="mono soft">${k}</p><p class="num">${v}</p></div>`).join("");
  }
  function draw() {
    $("rows").innerHTML = Array.from({ length: shown }, (_, k) => at - 1 - k).map(i => row(rows[i], i)).join("");
    stats();
    look(picked ?? at - 1);
  }
  $("rows").onclick = e => {
    const button = e.target.closest("button");
    if (!button) return;
    picked = +button.dataset.i;
    set(false);
    $("rows").querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b === button));
    look(picked);
  };
  draw();
  set = player($("play-log"), $("log"), 1500, () => {
    // Rows must not move away from someone about to choose one.
    if ($("rows").matches(":hover, :focus-within")) return;
    picked = null;
    at = at === rows.length ? shown * 2 : at + 1;
    draw();
    $("rows").firstElementChild.classList.add("enter");
  });
}
startLog();

// ---- What it keeps: the same traffic through two memories
const chance = p => (p < 0.01 ? "under 1" : Math.round(p * 100)) + "%";
const said = {
  hit: () => "Already in memory. No model call.",
  stored: () => "Called the model and kept the answer.",
  skipped: p => `Called the model, kept nothing: ${chance(p)} chance of a repeat.`,
};
let caches, slots, next, seen;

function advance() {
  const q = next();
  seen += 1;
  return caches.map((cache, i) => {
    const what = cache.request(q);
    // Each answer keeps its place on screen for as long as it is stored.
    slots[i] = slots[i].map(k => (cache.entries.has(k) ? k : null));
    if (what === "stored") slots[i][slots[i].indexOf(null)] = q.key;
    return { q, what, text: said[what](cache.model.probability(q.key, q.category)) };
  });
}
function drawMemory(last) {
  caches.forEach((cache, i) => {
    $("s" + i).innerHTML = slots[i].map(k => k
      ? `<span class="${cache.entries.get(k)} ${k === last[i].q.key && last[i].what === "hit" ? "hit" : ""}">${k}</span>`
      : `<span class="empty"></span>`).join("");
    $("c" + i).textContent = cache.calls;
    $("l" + i).textContent = `${last[i].q.key}: ${last[i].text}`;
  });
  const [a, b] = caches.map(c => c.calls), cut = Math.round((1 - b / a) * 100);
  $("verdict").textContent = `After ${seen} questions, ` + (cut > 0
    ? `Softmaxx has made ${cut}% fewer model calls with the same memory.`
    : "it's a tie. With so few one-offs there is nothing to filter out.");
}
function resetMemory() {
  const size = +$("size").value, oneOff = +$("oneoff").value;
  $("sizev").textContent = `Room for ${size} answers`;
  $("oneoffv").textContent = `${oneOff}% one-off questions`;
  caches = [new Cache(size, false), new Cache(size, true)];
  slots = caches.map(() => Array(size).fill(null));
  next = traffic(oneOff / 100, 3);
  seen = 0;
  let last;
  for (let i = 0; i < 300; i++) last = advance();
  drawMemory(last);
}
$("size").oninput = $("oneoff").oninput = resetMemory;
resetMemory();
player($("play-mem"), $("mem"), 1300, () => drawMemory(advance()));

const views = { log: "softmaxx-demo, recorded run", mem: "keep-or-skip rule, live" };
function view(name) {
  for (const v in views) $(v).hidden = v !== name;
  $("what").textContent = views[name];
}
document.querySelectorAll("[name=view]").forEach(r => { r.onchange = () => view(r.value); if (r.checked) view(r.value); });

// ---- One-line change
const dim = s => `<span class="dim">${s}</span>`, hl = s => `<span class="hl">${s}</span>`;
const code = [
  `from openai import OpenAI

client = OpenAI(
${hl('    base_url="http://localhost:8080/v1",')}    api_key="sk-team-a",
)
client.chat.completions.create(
    model="my-model", temperature=0,
    messages=[{"role": "user", "content": "What is KV caching?"}],
)`,
  `import anthropic

client = anthropic.Anthropic(
${hl('    base_url="http://localhost:8080",')}    api_key="sk-team-a",
)
client.messages.create(
    model="my-model", max_tokens=256,
    messages=[{"role": "user", "content": "What is KV caching?"}],
)`,
  `${dim("# in front of your model server")}
softmaxx-gateway --upstream http://localhost:8000/v1 \\
${hl("    --admission-threshold 0.3")}
${dim("# or with a stand-in model, no GPU needed")}
softmaxx-gateway --upstream mock`,
];
document.querySelectorAll("[name=code]").forEach(r => {
  r.onchange = () => { $("code").innerHTML = code[r.value]; };
  if (r.checked) r.onchange();
});

// ---- Learning chart: the belief after each of the first 300 questions
const beliefs = (() => {
  const cache = new Cache(6, true), ask = traffic(0.4, 3), out = { popular: [0.5], oneoff: [0.5] };
  for (let i = 0; i < 300; i++) {
    cache.request(ask());
    for (const c in out) out[c].push(cache.model.categoryMean(c));
  }
  return out;
})();
function chart() {
  const svg = $("chart"), w = svg.clientWidth, h = 340, L = 44, R = w - 8, T = 26, B = h - 40;
  const x = i => L + i / 300 * (R - L), y = p => B - p * (B - T);
  const path = v => "M" + v.map((p, i) => `${x(i).toFixed(1)} ${y(p).toFixed(1)}`).join("L");
  svg.innerHTML = [0, 0.5, 1].map(p => `<path d="M${L} ${y(p)}H${R}" stroke="var(--line)"/><text x="${L - 8}" y="${y(p) + 4}" text-anchor="end">${p * 100}%</text>`).join("")
    + (w < 480 ? [0, 150, 300] : [0, 100, 200, 300]).map(i => `<text x="${x(i)}" y="${B + 24}" text-anchor="${i === 300 ? "end" : i ? "middle" : "start"}">${i === 300 ? "300 questions" : i}</text>`).join("")
    + `<path d="M${L} ${y(0.3)}H${R}" stroke="var(--ink)" stroke-dasharray="3 4"/><text x="${R}" y="${y(0.3) - 8}" text-anchor="end" style="fill:var(--ink)">cutoff 30%</text>
      <g class="run" fill="none" stroke-width="2.5"><path d="${path(beliefs.popular)}" stroke="var(--work)"/><path d="${path(beliefs.oneoff)}" stroke="#a58a3f"/></g>
      <text x="${R}" y="${y(beliefs.popular[300]) - 12}" text-anchor="end" style="fill:var(--work)">Popular ${chance(beliefs.popular[300])}</text>
      <text x="${R}" y="${y(beliefs.oneoff[300]) - 12}" text-anchor="end">One-off ${chance(beliefs.oneoff[300])}</text>`;
}
new ResizeObserver(chart).observe($("chart"));

/** Runs fn once, when the element first scrolls into view. */
const arrive = (el, fn) => new IntersectionObserver((es, o) => es.forEach(e => {
  if (e.isIntersecting) { fn(el); o.disconnect(); }
}), { threshold: 0.25 }).observe(el);
arrive($("chart"), el => el.classList.add("on"));

// ---- Results
$("res").innerHTML = JSON.parse($("data").textContent).map(r => `<tr><td><h3>${r.title}</h3><p class="small soft">${r.note}</p></td>
  <td>${r.rows.map(([name, v], i) => `<div class="cmp ${i === r.rows.length - 1 ? "new" : ""}"><span>${name}</span><i class="slats bar" data-w="${v / r.max * 100}"></i><b class="mono">${v.toLocaleString("en-US")}${r.unit}</b></div>`).join("")}</td>
  <td class="small soft">${r.how}</td><td><a class="link small" href="${r.anchor ? REPO + r.anchor : `${REPO}/blob/main/${r.src}`}" aria-label="Source: ${r.title}">Source</a></td></tr>`).join("");
document.querySelectorAll("#res tr").forEach(tr => arrive(tr, () => tr.querySelectorAll(".bar").forEach(b => { b.style.width = b.dataset.w + "%"; })));

// ---- Softmax, by hand
const scores = [0.4, 1.1, 0.2, 0.9, 1.6, 0.5, 1.2, 2.1, 3, 1.9, 0.7, 1.4, 0.3, 1.7, 0.8, 0.1, 1.0, 0.6];
$("temp").innerHTML = "<i></i>".repeat(scores.length);
function heat() {
  const t = +$("heat").value, e = scores.map(s => (t ? Math.exp((s - 3) / t) : +(s === 3)));
  const sum = e.reduce((a, b) => a + b);
  [...$("temp").children].forEach((bar, i) => { bar.style.height = Math.max(1.5, e[i] / sum * 100) + "%"; });
  $("heatv").textContent = `temperature ${t.toFixed(1)}, top word picked ${Math.round(100 / sum)}% of the time`;
  $("heatsay").textContent = t
    ? "Other words sometimes win, so the answer changes from one try to the next. Slide to 0."
    : "The top word always wins, so the same question should get the same answer. That is what makes an answer safe to reuse.";
}
$("heat").oninput = heat;
heat();
