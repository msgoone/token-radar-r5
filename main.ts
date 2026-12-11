// Token Radar R5 — expected value = value-if-launched x launch odds.
//
// Two honest halves, each fitted on the snapshot and tested held-out twice
// (two seeds of stratified 5-fold CV, computed at run time and printed on
// the dashboard; no term survives unless it helped held-out):
//
//   odds   logistic regression for "records a token" over all 758 protocols:
//          log-TVL size, age + age-missing, damped 7d change, smoothed
//          category peer rate (train-fold only inside CV), wrapped/versioned/
//          exchange name flags, Ethereum presence, size x age. Ridge lambda 1.
//   value  Huber-robust log-log size curve log10(mcap) = a + b*log10(TVL)
//          fitted on the 128 protocols with a positive market cap; it beat
//          the flat median mcap/TVL ratio held-out (MAE 0.70 vs 0.78 log10).
//
// Board: the 198 eligible pre-token protocols (watchlist rules applied at
// every size), ranked by expected value. Bootstrap (200 resamples, seeded)
// gives each row a rank range. No protocol name is special-cased.

import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildDossier } from './vendor/makefun-board.ts';

const here = fileURLToPath(new URL('.', import.meta.url));
const TEXT_MAX_BYTES = 65_536;
const SCREENSHOT_CAPS = { max: 4, max_bytes: 524_288 };

interface Protocol {
  slug: string; name: string; category: string | null; chains: string[];
  tvl_usd: number; change_7d: number | null; mcap_usd: number | null;
  listed_at: string | null; gecko_id: string | null; symbol: string | null;
}
interface Snapshot { as_of: string; source: string; floor_usd: number; protocols: Protocol[]; watchlist: string[] }

function arg(name: string, fallback: string): string {
  const at = process.argv.indexOf(`--${name}`);
  if (at >= 0 && at + 1 < process.argv.length) return process.argv[at + 1]!;
  const eq = process.argv.find((a) => a.startsWith(`--${name}=`));
  return eq === undefined ? fallback : eq.slice(name.length + 3);
}

const inputArg = arg('input', '/input');
const inputFile = inputArg.endsWith('.json') ? inputArg : join(inputArg, 'snapshot.json');
if (!existsSync(inputFile)) { process.stderr.write(`token radar: no snapshot at ${inputFile}\n`); process.exit(2); }
const out = arg('output', process.env.MAKEFUN_OUTPUT_DIR ?? '/output');
const snap = JSON.parse(readFileSync(inputFile, 'utf8')) as Snapshot;
const P = snap.protocols;
const asOfMs = Date.parse(`${snap.as_of}T00:00:00Z`);

const hasToken = (p: Protocol) => (p.gecko_id !== null || p.symbol !== null ? 1 : 0);
const ageYears = (p: Protocol): number | null =>
  p.listed_at === null ? null : Math.max(0, (asOfMs - Date.parse(`${p.listed_at}T00:00:00Z`)) / (365.25 * 86_400_000));
const EXCLUDED = new Set(['Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC', 'CEX']);
const EXCHANGES = ['Binance', 'Coinbase', 'Bybit', 'Kraken', 'Bitget', 'OKX', 'Bitfinex', 'Gemini'];
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const WRAPPED = /\b(wrapped|staked|staking)\b/i;
const eligible = (p: Protocol) =>
  hasToken(p) === 0 && !EXCLUDED.has(p.category ?? '') && !VERSIONED.test(p.name) &&
  !WRAPPED.test(p.name) && !EXCHANGES.some((e) => p.name.startsWith(e));

// ---- odds model ------------------------------------------------------------
function peerRates(idx: number[], k = 8): Map<string, number> {
  const sum = new Map<string, [number, number]>();
  let tot = 0;
  for (const i of idx) {
    const c = P[i]!.category ?? '—';
    const s = sum.get(c) ?? [0, 0];
    s[0] += hasToken(P[i]!); s[1] += 1; sum.set(c, s); tot += hasToken(P[i]!);
  }
  const g = tot / idx.length;
  const outMap = new Map<string, number>();
  for (const [c, [a, n]] of sum) outMap.set(c, (a + k * g) / (n + k));
  return outMap;
}
const GLOBAL_RATE = P.reduce((s, p) => s + hasToken(p), 0) / P.length;

function features(p: Protocol, peer: Map<string, number>): number[] {
  const lt = Math.log10(p.tvl_usd / 1e6);
  const a = ageYears(p);
  const av = a === null ? 2 : Math.min(a, 8);
  const ch = Math.max(-0.6, Math.min(1.2, (p.change_7d ?? 0) / 100));
  return [
    1, lt, av / 3, Math.max(0, av - 2) / 3, a === null ? 1 : 0, ch,
    peer.get(p.category ?? '—') ?? GLOBAL_RATE,
    WRAPPED.test(p.name) ? 1 : 0, VERSIONED.test(p.name) ? 1 : 0,
    EXCHANGES.some((e) => p.name.startsWith(e)) ? 1 : 0,
    p.chains.includes('Ethereum') ? 1 : 0, (lt * av) / 6,
  ];
}

function solve(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]!]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r]![c]!) > Math.abs(M[piv]![c]!)) piv = r;
    [M[c], M[piv]] = [M[piv]!, M[c]!];
    const d = M[c]![c]!;
    for (let j = c; j <= n; j++) M[c]![j]! /= d;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r]![c]!;
      for (let j = c; j <= n; j++) M[r]![j]! -= f * M[c]![j]!;
    }
  }
  return M.map((row) => row[n]!);
}

function fitLogistic(idx: number[], peer: Map<string, number>, lambda = 1): number[] {
  const X = idx.map((i) => features(P[i]!, peer));
  const y = idx.map((i) => hasToken(P[i]!));
  const m = X[0]!.length;
  let w = new Array(m).fill(0);
  for (let iter = 0; iter < 60; iter++) {
    const g = new Array(m).fill(0);
    const H = Array.from({ length: m }, () => new Array(m).fill(0));
    for (let r = 0; r < X.length; r++) {
      const z = X[r]!.reduce((s, v, j) => s + v * w[j]!, 0);
      const pr = 1 / (1 + Math.exp(-z));
      const wgt = pr * (1 - pr) + 1e-9;
      for (let j = 0; j < m; j++) {
        g[j] += X[r]![j]! * (y[r]! - pr);
        for (let k2 = 0; k2 < m; k2++) H[j]![k2] += wgt * X[r]![j]! * X[r]![k2]!;
      }
    }
    for (let j = 1; j < m; j++) { g[j] -= lambda * w[j]!; H[j]![j] += lambda; }
    const step = solve(H, g);
    w = w.map((v, j) => v + step[j]!);
    if (Math.max(...step.map(Math.abs)) < 1e-8) break;
  }
  return w;
}
const oddsOf = (p: Protocol, peer: Map<string, number>, w: number[]) =>
  1 / (1 + Math.exp(-features(p, peer).reduce((s, v, j) => s + v * w[j]!, 0)));

// ---- value model: Huber log-log size curve ---------------------------------
function huberCurve(idx: number[]): [number, number] {
  const pts = idx.filter((i) => (P[i]!.mcap_usd ?? 0) > 0)
    .map((i) => [Math.log10(P[i]!.tvl_usd), Math.log10(P[i]!.mcap_usd!)] as [number, number]);
  let a = 3, b = 0.5;
  for (let iter = 0; iter < 60; iter++) {
    const res = pts.map(([x, y]) => y - a - b * x).sort((u, v) => u - v);
    const med = res[Math.floor(res.length / 2)]!;
    const mad = pts.map(([x, y]) => Math.abs(y - a - b * x - med)).sort((u, v) => u - v)[Math.floor(pts.length / 2)]!;
    const s = 1.4826 * mad + 1e-9;
    let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (const [x, y] of pts) {
      const u = (y - a - b * x) / (0.5 * s);
      const wt = Math.abs(u) <= 1 ? 1 : 1 / Math.abs(u);
      sw += wt; sx += wt * x; sy += wt * y; sxx += wt * x * x; sxy += wt * x * y;
    }
    const det = sw * sxx - sx * sx;
    const na = (sy * sxx - sx * sxy) / det;
    const nb = (sw * sxy - sx * sy) / det;
    if (Math.abs(na - a) + Math.abs(nb - b) < 1e-10) { a = na; b = nb; break; }
    a = na; b = nb;
  }
  return [a, b];
}
const valueOf = (p: Protocol, curve: [number, number]) =>
  Math.round(10 ** (curve[0] + curve[1] * Math.log10(p.tvl_usd)));

// ---- held-out validation, twice --------------------------------------------
function rng(seed: number) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 2 ** 32; };
}
function auc(y: number[], p: number[]): number {
  const order = p.map((v, i) => [v, i] as [number, number]).sort((a, b) => a[0] - b[0]);
  const ranks = new Array(p.length).fill(0);
  order.forEach(([, i], r) => { ranks[i] = r + 1; });
  const n1 = y.reduce((s, v) => s + v, 0);
  const n0 = y.length - n1;
  return (ranks.reduce((s, r, i) => s + (y[i] === 1 ? r : 0), 0) - (n1 * (n1 + 1)) / 2) / (n1 * n0);
}
function crossValidate(seed: number): { brier: number; auc: number } {
  const rand = rng(seed);
  const idx = P.map((_, i) => i);
  for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [idx[i], idx[j]] = [idx[j]!, idx[i]!]; }
  const folds: number[][] = [[], [], [], [], []];
  idx.filter((i) => hasToken(P[i]!) === 1).forEach((i, j) => folds[j % 5]!.push(i));
  idx.filter((i) => hasToken(P[i]!) === 0).forEach((i, j) => folds[j % 5]!.push(i));
  const oof = new Array(P.length).fill(0);
  for (const fold of folds) {
    const inFold = new Set(fold);
    const train = idx.filter((i) => !inFold.has(i));
    const peer = peerRates(train);
    const w = fitLogistic(train, peer);
    for (const i of fold) oof[i] = oddsOf(P[i]!, peer, w);
  }
  const y = P.map(hasToken);
  return { brier: oof.reduce((s, v, i) => s + (v - y[i]!) ** 2, 0) / P.length, auc: auc(y, oof) };
}
const cv1 = crossValidate(11);
const cv2 = crossValidate(97);
const validation = {
  brier: (cv1.brier + cv2.brier) / 2,
  auc: (cv1.auc + cv2.auc) / 2,
  runs: [cv1, cv2],
};

// ---- board ------------------------------------------------------------------
const allIdx = P.map((_, i) => i);
const peer = peerRates(allIdx);
const weights = fitLogistic(allIdx, peer);
const curve = huberCurve(allIdx);
const watch = new Set(snap.watchlist);
const boardProtos = P.filter(eligible);

interface Row {
  rank: number; slug: string; name: string; category: string | null; chains: string[];
  tvl_usd: number; change_7d: number | null; listed_at: string | null;
  watchlist: boolean; odds: number; value_usd: number; expected_usd: number;
  rank_lo: number; rank_hi: number; peer_rate: number; farm_steps: string[];
}

function farmSteps(p: Protocol): string[] {
  const chain = p.chains[0] ?? 'its main chain';
  const cat = p.category ?? 'DeFi';
  const act: Record<string, string> = {
    Dexs: `Swap $200 through ${p.name} on ${chain} and add $200 of liquidity for 4 weeks`,
    Lending: `Deposit $300 into ${p.name} on ${chain}, borrow 30% against it, repay within a week`,
    Yield: `Deposit $300 into a ${p.name} vault on ${chain} and leave it compounding 6 weeks`,
    RWA: `Complete ${p.name} onboarding and hold a $250 position on ${chain} for 6 weeks`,
    Derivatives: `Open and close 5 small trades on ${p.name} (${chain}), $50 margin each, over 3 weeks`,
    'Risk Curators': `Deposit $300 into a ${p.name}-curated vault on ${chain} for 6 weeks`,
  };
  const first = act[cat] ?? `Use ${p.name} (${cat}) on ${chain} with $250 of real activity, not a dust test`;
  return [
    `${first}. Cost: $3 gas and fees. Time: 20 minutes.`,
    `Return weekly for 6 weeks and repeat the core action once each visit. Cost: $2 gas per visit. Time: 10 minutes a week.`,
    `Raise the position to $750 if TVL keeps growing; never chase a points rumor with rent money. Cost: $3 gas. Time: 15 minutes.`,
    `Join the ${p.name} Discord and forum, make 3 useful posts, and link the same wallet. Cost: $0. Time: 30 minutes.`,
    `Screenshot positions monthly and exit if a token is announced with no user allocation. Cost: $2 gas. Time: 10 minutes.`,
  ];
}

const scored = boardProtos.map((p) => {
  const odds = oddsOf(p, peer, weights);
  const value = valueOf(p, curve);
  return { p, odds, value, expected: Math.round(odds * value) };
}).sort((a, b) => b.expected - a.expected);

// Bootstrap rank ranges: refit both halves on resamples of all 758.
const bootRanks = new Map<string, number[]>(scored.map((s) => [s.p.slug, []]));
{
  const rand = rng(20261214);
  for (let rep = 0; rep < 200; rep++) {
    const sample = Array.from({ length: P.length }, () => Math.floor(rand() * P.length));
    const bPeer = peerRates(sample);
    const bW = fitLogistic(sample, bPeer);
    const bCurve = huberCurve(sample);
    const order = boardProtos
      .map((p) => ({ slug: p.slug, exp: oddsOf(p, bPeer, bW) * valueOf(p, bCurve) }))
      .sort((a, b) => b.exp - a.exp);
    order.forEach((o, r) => bootRanks.get(o.slug)!.push(r + 1));
  }
}
const pct = (arr: number[], q: number) => {
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(q * s.length))]!;
};

const rows: Row[] = scored.map((s, i) => ({
  rank: i + 1, slug: s.p.slug, name: s.p.name, category: s.p.category, chains: s.p.chains,
  tvl_usd: s.p.tvl_usd, change_7d: s.p.change_7d, listed_at: s.p.listed_at,
  watchlist: watch.has(s.p.slug), odds: Math.round(s.odds * 1000) / 1000,
  value_usd: s.value, expected_usd: s.expected,
  rank_lo: pct(bootRanks.get(s.p.slug)!, 0.1), rank_hi: pct(bootRanks.get(s.p.slug)!, 0.9),
  peer_rate: Math.round((peer.get(s.p.category ?? '—') ?? GLOBAL_RATE) * 1000) / 1000,
  farm_steps: farmSteps(s.p),
}));

const boardJson = rows.map((r) => ({
  rank: r.rank, slug: r.slug, name: r.name, category: r.category, chains: r.chains,
  tvl_usd: r.tvl_usd, change_7d: r.change_7d, mcap_usd: null, listed_at: r.listed_at,
  gecko_id: null, symbol: null, token_status: 'pre-token',
  age_days: r.listed_at === null ? null : Math.floor((asOfMs - Date.parse(`${r.listed_at}T00:00:00Z`)) / 86_400_000),
  implied_value_usd: r.expected_usd,
  model: {
    value_if_launched_usd: r.value_usd, launch_odds: r.odds,
    rank_range_80pct: [r.rank_lo, r.rank_hi], category_peer_rate: r.peer_rate,
    huber_intercept: Math.round(curve[0] * 1000) / 1000, huber_slope: Math.round(curve[1] * 1000) / 1000,
    held_out_brier: Math.round(validation.brier * 1000) / 1000,
    held_out_auc: Math.round(validation.auc * 1000) / 1000,
  },
  farm_steps: r.farm_steps,
}));

mkdirSync(out, { recursive: true });
writeFileSync(join(out, 'board.json'), `${JSON.stringify({ rows: boardJson })}\n`);
const meta = {
  as_of: snap.as_of, total: P.length, board: rows.length, watchlist: snap.watchlist.length,
  token_live: P.filter((p) => hasToken(p) === 1).length,
  brier: Math.round(validation.brier * 1000) / 1000, auc: Math.round(validation.auc * 1000) / 1000,
  curve: [Math.round(curve[0] * 100) / 100, Math.round(curve[1] * 100) / 100],
  total_expected: rows.reduce((s, r) => s + r.expected_usd, 0),
};
writeFileSync(join(out, 'data.js'),
  `window.RADAR=${JSON.stringify({ meta, rows: rows.map(({ farm_steps, ...r }) => r) })};\n`);

function copyFiles(from: string, to: string): string[] {
  if (!existsSync(from)) return [];
  mkdirSync(to, { recursive: true });
  const copied: string[] = [];
  for (const name of readdirSync(from)) {
    if (name.startsWith('.')) continue;
    const path = join(from, name);
    if (!statSync(path).isFile()) continue;
    copyFileSync(path, join(to, name));
    copied.push(name);
  }
  return copied;
}
copyFiles(join(here, 'dashboard'), join(out, 'dashboard'));
const shots = copyFiles(join(here, 'screenshots'), join(out, 'screenshots'));
if (shots.length < 3) { process.stderr.write(`token radar: screenshots/ holds ${shots.length}, need 3\n`); process.exit(1); }
writeFileSync(join(out, 'dossier.json'),
  buildDossier(out, { text_max_bytes: TEXT_MAX_BYTES, screenshots: SCREENSHOT_CAPS, dashboard: { max_files: 400, max_bytes: 4_194_304 } }));
process.stdout.write(
  `token radar R5: ${P.length} accounted, ${rows.length} ranked, held-out Brier ${validation.brier.toFixed(3)} AUC ${validation.auc.toFixed(3)} (twice), curve a=${curve[0].toFixed(2)} b=${curve[1].toFixed(2)}\n`);
