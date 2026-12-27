// The cache comparison behind docs/index.html.
//
// A port of the gateway's ResponseCache + ReuseModel (gateway/response_cache.py,
// cache/posterior.py). tests/test_explainer.py replays the same requests through
// the Python classes and fails if the two ever disagree.
"use strict";

const QUESTIONS = [
  "Reset password", "Refund policy", "Shipping time", "Cancel plan", "Change email", "Store hours",
  "Invoice copy", "Free trial", "Export data", "Add teammate", "Rate limits", "Delete account",
];
const THRESHOLD = 0.3; // store an answer only above this chance of a repeat
const HORIZON = 40; // a repeat counts if it comes within this many seconds
const PRIOR_STRENGTH = 4;

function rng(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// One request per second: popular questions (Zipf) mixed with one-offs nobody repeats.
function traffic(oneOff, seed) {
  const rand = rng(seed);
  const weights = QUESTIONS.map((_, i) => 1 / (i + 1) ** 1.1);
  const total = weights.reduce((a, b) => a + b);
  let now = 0;
  return () => {
    now += 1;
    if (rand() < oneOff) {
      return { key: `Order #${4000 + now}`, category: "oneoff", now };
    }
    let u = rand() * total;
    let i = 0;
    while (i < weights.length - 1 && (u -= weights[i]) > 0) i++;
    return { key: QUESTIONS[i], category: "popular", now };
  };
}

class ReuseModel {
  constructor() {
    this.categories = new Map(); // category -> [alpha, beta]
    this.keys = new Map(); // key -> [came back, did not]
    this.open = new Map(); // key -> [seen at, category]
    this.expiry = [];
  }
  observe(key, category, now) {
    while (this.expiry.length && now - this.expiry[0][0] > HORIZON) {
      const [seen, old] = this.expiry.shift();
      const opened = this.open.get(old);
      if (opened && opened[0] === seen) {
        this.open.delete(old);
        this.close(old, opened[1], false);
      }
    }
    const opened = this.open.get(key);
    if (opened) this.close(key, opened[1], now - opened[0] <= HORIZON);
    this.open.set(key, [now, category]);
    this.expiry.push([now, key]);
  }
  close(key, category, cameBack) {
    const side = cameBack ? 0 : 1;
    if (!this.categories.has(category)) this.categories.set(category, [1, 1]);
    if (!this.keys.has(key)) this.keys.set(key, [0, 0]);
    this.categories.get(category)[side] += 1;
    this.keys.get(key)[side] += 1;
  }
  categoryMean(category) {
    const [a, b] = this.categories.get(category) || [1, 1];
    return a / (a + b);
  }
  probability(key, category) {
    const [s, f] = this.keys.get(key) || [0, 0];
    return (PRIOR_STRENGTH * this.categoryMean(category) + s) / (PRIOR_STRENGTH + s + f);
  }
}

class Cache {
  constructor(size, learns) {
    this.size = size;
    this.learns = learns;
    this.model = new ReuseModel();
    this.entries = new Map(); // key -> category, least recently used first
    this.hits = this.calls = 0;
  }
  // "hit" (answered from memory), "stored" (model called, answer kept) or "skipped".
  request({ key, category, now }) {
    this.model.observe(key, category, now);
    if (this.entries.has(key)) {
      this.entries.delete(key);
      this.entries.set(key, category);
      this.hits += 1;
      return "hit";
    }
    this.calls += 1;
    if (this.learns && this.model.probability(key, category) < THRESHOLD) return "skipped";
    this.entries.set(key, category);
    if (this.entries.size > this.size) this.entries.delete(this.entries.keys().next().value);
    return "stored";
  }
}

if (typeof module !== "undefined") module.exports = { Cache, traffic, THRESHOLD, HORIZON };
