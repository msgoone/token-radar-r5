'use strict';
const { meta, rows } = window.RADAR;
const $ = (id) => document.getElementById(id);
const money = (v) => v >= 1e9 ? '$' + (v / 1e9).toFixed(2) + 'B'
  : v >= 1e6 ? '$' + (v / 1e6).toFixed(1) + 'M' : '$' + Math.round(v / 1e3) + 'k';
$('countline').textContent =
  `${meta.board} ranked · ${meta.watchlist} watchlist · ${meta.total} protocols accounted · ` +
  `${meta.token_live} token-live set aside · snapshot ${meta.as_of}`;
$('heroStats').innerHTML = [
  [money(meta.total_expected), 'total expected value'],
  [meta.brier.toFixed(3), 'held-out Brier (×2 CV)'],
  [meta.auc.toFixed(3), 'held-out AUC (×2 CV)'],
  ['200', 'bootstrap resamples'],
].map(([v, l]) => `<div class="stat"><b>${v}</b><span>${l}</span></div>`).join('');

const cats = [...new Set(rows.map((r) => r.category))].sort();
$('cat').innerHTML += cats.map((c) => `<option>${c}</option>`).join('');

let sortKey = 'rank', sortDir = 1, selected = null;
const maxExp = Math.max(...rows.map((r) => r.expected_usd));

function farmSteps(r) {
  const chain = r.chains[0] || 'its main chain';
  const first = {
    Dexs: `Swap $200 through ${r.name} on ${chain} and add $200 of liquidity for 4 weeks`,
    Lending: `Deposit $300 into ${r.name} on ${chain}, borrow 30% against it, repay within a week`,
    Yield: `Deposit $300 into a ${r.name} vault on ${chain} and leave it compounding 6 weeks`,
    RWA: `Complete ${r.name} onboarding and hold a $250 position on ${chain} for 6 weeks`,
    Derivatives: `Open and close 5 small trades on ${r.name} (${chain}), $50 margin each, over 3 weeks`,
    'Risk Curators': `Deposit $300 into a ${r.name}-curated vault on ${chain} for 6 weeks`,
  }[r.category] || `Use ${r.name} (${r.category}) on ${chain} with $250 of real activity, not a dust test`;
  return [
    `${first}. Cost: $3 gas and fees. Time: 20 minutes.`,
    'Return weekly for 6 weeks and repeat the core action once each visit. Cost: $2 gas per visit. Time: 10 minutes a week.',
    'Raise the position to $750 if TVL keeps growing; never chase a points rumor with rent money. Cost: $3 gas. Time: 15 minutes.',
    `Join the ${r.name} Discord and forum, make 3 useful posts, and link the same wallet. Cost: $0. Time: 30 minutes.`,
    'Screenshot positions monthly and exit if a token is announced with no user allocation. Cost: $2 gas. Time: 10 minutes.',
  ];
}

function showDetail(r) {
  selected = r.slug;
  $('detail').innerHTML = `
    <h2>#${r.rank} ${r.name} ${r.watchlist ? '<span class="badge">WATCH</span>' : ''}</h2>
    <p class="hint">${r.category} · ${r.chains.join(', ')} · TVL ${money(r.tvl_usd)} · records no token</p>
    <div class="decomp">
      value if launched <b>${money(r.value_usd)}</b><br>
      × launch odds <b>${Math.round(r.odds * 100)}%</b> (category peers ${Math.round(r.peer_rate * 100)}% token-live)<br>
      = expected value <b>${money(r.expected_usd)}</b><br>
      rank range (80% bootstrap): <b>#${r.rank_lo}–#${r.rank_hi}</b>
    </div>
    <h3>Farm plan</h3>
    <ol>${farmSteps(r).map((s) => `<li>${s}</li>`).join('')}</ol>`;
  render();
}

function visible() {
  const q = $('q').value.toLowerCase(), cat = $('cat').value;
  const minOdds = Number($('minOdds').value) / 100, watch = $('watchOnly').checked;
  return rows.filter((r) =>
    (!q || r.name.toLowerCase().includes(q)) && (!cat || r.category === cat) &&
    r.odds >= minOdds && (!watch || r.watchlist))
    .sort((a, b) => {
      const x = a[sortKey], y = b[sortKey];
      return (typeof x === 'string' ? x.localeCompare(y) : (x ?? -1) - (y ?? -1)) * sortDir;
    });
}

function render() {
  $('rows').innerHTML = visible().map((r) => `
    <tr data-slug="${r.slug}" class="${r.slug === selected ? 'sel' : ''}">
      <td>${r.rank}</td>
      <td>${r.name} ${r.watchlist ? '<span class="badge">WATCH</span>' : ''}</td>
      <td>${r.category}</td>
      <td class="num">${money(r.tvl_usd)}</td>
      <td class="num ${r.change_7d >= 0 ? 'up' : 'down'}">${r.change_7d === null ? '—' : (r.change_7d >= 0 ? '▲' : '▼') + Math.abs(r.change_7d).toFixed(1) + '%'}</td>
      <td class="num">${money(r.value_usd)}</td>
      <td class="num">${Math.round(r.odds * 100)}%<div class="bar oddsbar"><i style="width:${Math.round(r.odds * 100)}%"></i></div></td>
      <td class="num"><b>${money(r.expected_usd)}</b><div class="bar"><i style="width:${Math.max(2, r.expected_usd / maxExp * 100)}%"></i></div></td>
      <td>#${r.rank_lo}–#${r.rank_hi}</td>
    </tr>`).join('');
  document.querySelectorAll('#rows tr').forEach((tr) =>
    tr.addEventListener('click', () => showDetail(rows.find((r) => r.slug === tr.dataset.slug))));
}

$('method').innerHTML = `<b>Method, honestly.</b> Expected value = value-if-launched × launch odds.
  Value: Huber-robust size curve log<sub>10</sub>(mcap) = ${meta.curve[0]} + ${meta.curve[1]}·log<sub>10</sub>(TVL),
  fitted on the 128 protocols with a positive market cap; held-out it beat the flat median
  mcap/TVL ratio (MAE 0.70 vs 0.78 in log<sub>10</sub>). Odds: ridge logistic regression over all
  ${meta.total} protocols (size, age, damped 7d change, smoothed category peer rate, name flags,
  chain presence, size×age), every term kept only because it helped held-out. Validation is two
  seeds of stratified 5-fold CV with peer rates recomputed inside each training fold — no leakage:
  Brier ${meta.brier.toFixed(3)}, AUC ${meta.auc.toFixed(3)}. Rank ranges come from 200 bootstrap
  refits of both halves. Scope: ${meta.board} eligible pre-token protocols (watchlist rules at every
  size); ${meta.token_live} token-live protocols are set aside — their launch already happened.
  A protocol here <i>records</i> no token; that is not proof it has none.`;

['q', 'cat', 'watchOnly'].forEach((id) => $(id).addEventListener('input', render));
$('minOdds').addEventListener('input', () => { $('minOddsV').textContent = $('minOdds').value + '%'; render(); });
document.querySelectorAll('th[data-k]').forEach((th) => th.addEventListener('click', () => {
  const k = th.dataset.k;
  sortDir = sortKey === k ? -sortDir : (k === 'rank' || k === 'name' ? 1 : -1);
  sortKey = k; render();
}));

// Screenshot presets: ?shot=board | detail | filtered
const shot = new URLSearchParams(location.search).get('shot');
render();
if (shot === 'detail') showDetail(rows[0]);
if (shot === 'filtered') { $('cat').value = 'Lending'; $('minOdds').value = 40; $('minOddsV').textContent = '40%'; render(); }
