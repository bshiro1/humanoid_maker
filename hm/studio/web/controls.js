// The left side: sections, groups and one row per control, all made from the list of controls the server sends.
import { $, S, el, esc, change, hasThumb, lock, isLocked, options, run, doing, parts, toast } from './app.js';
import { act, thumb } from './net.js';
import { icon } from './icons.js';

const TITLES = { Output: 'Low poly' };
const COLOURS = {
  lips: '#b5615a #a8484a #c4576a #8f2f3a #b3161f #7a1626 #5c1224 #d98a86 #e08aa0 #c98d78 #9a5a48 #6b3a3f'.split(' '), eyes: '#c9a48c #b08860 #8a5a3c #5f3c2a #2b2023 #8c6f7d #b06a72 #c59b3c #6d7f8c #3a5a78 #4f6b4a #64308a'.split(' '),
  skin: '#f3d9c9 #ecc5ad #e0ae90 #d29a78 #c08560 #ac7050 #935a3c #7a482f #623824 #4b2a1c #38201a #2a1713'.split(' '), hair: '#0d0b0b #1d1512 #33221a #4a3023 #6b4630 #8c5f3c #b08455 #cfa873 #e2cfa4 #7a3018 #a8492a #b8b6b2'.split(' '),
  any: '#17181a #f2f1ec #808285 #1a2747 #3d5577 #2457a8 #2f7a3b #5a5c2c #b3161f #5c1224 #c59b3c #8a5f3c'.split(' '),
};
const near = (a, b) => (typeof a === 'number' && typeof b === 'number' ? Math.abs(a - b) < 1e-4 : JSON.stringify(a) === JSON.stringify(b));
export const changed = (id) => !near(S.values[id], S.base[id]);
const show = (p, v) => (p.kind === 'int' ? String(Math.round(v)) : Math.abs(p.max - p.min) > 20 ? (+v).toFixed(1).replace(/\.0$/, '') : (+v).toFixed(2));

export class Panel {
  constructor() {
    this.section = localStorage.getItem('hm-section') || 'Face';
    if (!S.sections.includes(this.section)) this.section = 'Face';
    this.open = new Set(JSON.parse(localStorage.getItem('hm-open') || '["Face/Face","Face/Nose","Body/Overall","Identity/Basics","Hair/Hairstyle","Skin/Tone","Makeup/Look","Eyes/Eye colour","Clothes/Outfit","Pose/Pose"]'));
    this.only = false; this.rows = new Map(); this.query = '';
    this.groups = {};
    for (const p of Object.values(S.P)) ((this.groups[p.section] ||= {})[p.group] ||= []).push(p.id);
    $('#tabs').innerHTML = S.sections.filter((s) => this.groups[s]).map((s) => `<button data-s="${s}" title="${s}">${icon(s, 21)}<span>${TITLES[s] || s}</span></button>`).join('');
    $('#tabs').onclick = (e) => { const b = e.target.closest('button'); if (b) { this.clear(); this.show(b.dataset.s); } };
    $('#panel').innerHTML = `<div class="find"><label>${icon('search', 16)}<input id="search" type="search" placeholder="Search: nose, older, red boots ..." aria-label="Search all controls and clothes" autocomplete="off" spellcheck="false"></label><button class="tb" id="only" title="Show only what was changed">${icon('filter')}</button></div><div class="head"></div><div class="list"></div>`;
    this.list = $('#panel .list'); this.head = $('#panel .head');
    const q = $('#search');
    q.oninput = () => { clearTimeout(this.timer); this.timer = setTimeout(() => this.find(q.value), 120); };
    q.onkeydown = (e) => { if (e.key === 'Escape') { this.clear(); q.blur(); } else if (e.key === 'Enter') { e.preventDefault(); (this.list.querySelector('.chip') || this.list.querySelector('.row input, .row button.pick'))?.focus(); } };
    $('#only').onclick = () => { this.only = !this.only; $('#only').classList.toggle('on', this.only); this.draw(); };
    this.draw();
  }

  clear() { $('#search').value = ''; this.query = ''; }
  keep() { localStorage.setItem('hm-open', JSON.stringify([...this.open])); localStorage.setItem('hm-section', this.section); }

  show(section, groups) {
    this.section = section; this.query = ''; $('#search').value = '';
    if (groups) for (const g of groups) this.open.add(`${section}/${g}`);
    this.keep(); this.draw();
    if (groups?.length) this.list.querySelector(`[data-g="${CSS.escape(groups[0])}"]`)?.scrollIntoView({ block: 'start' });
  }

  draw() {
    this.rows.clear(); this.list.textContent = '';
    for (const b of $('#tabs').children) { b.classList.toggle('on', !this.query && !this.only && b.dataset.s === this.section); }
    this.dots();
    if (this.query) return this.find(this.query);
    if (this.only) return this.onlyChanged();
    const G = this.groups[this.section];
    this.title(TITLES[this.section] || this.section, Object.values(G).flat());
    for (const [g, ids] of Object.entries(G)) this.group(g, ids);
  }

  title(text, ids) {
    this.head.innerHTML = `<h2>${esc(text)}</h2>`;
    if (!ids) return;
    const add = (ic, tip, go) => { const b = el(`<button class="tb" title="${tip}">${icon(ic, 16)}</button>`); b.onclick = go; this.head.append(b); };
    add('dice', `Random ${text.toLowerCase()}, everything else stays`, () => run(() => doing('random', { section: this.section, locked: [...S.locked] })));
    add('reset', `Reset ${text.toLowerCase()}`, () => this.reset(ids, `Reset ${text.toLowerCase()}`));
  }

  reset(ids, label) {
    const d = Object.fromEntries(ids.filter((i) => changed(i) && !isLocked(i)).map((i) => [i, S.base[i]]));
    if (Object.keys(d).length) run(() => doing('set', { params: d, label })); else toast('Nothing was changed here.');
  }

  group(g, ids) {
    const k = `${this.section}/${g}`, n = el(`<div class="group" data-g="${esc(g)}"><button aria-expanded="false">${icon('chev', 14)}<span>${esc(g)}</span><small></small></button><div class="body"></div></div>`);
    const fill = () => { const b = $('.body', n); if (!b.children.length) for (const i of ids) b.append(this.row(i)); };
    const set = (on) => { n.classList.toggle('open', on); n.firstElementChild.setAttribute('aria-expanded', on); if (on) fill(); };
    n.firstElementChild.onclick = () => { const on = !n.classList.contains('open'); set(on); on ? this.open.add(k) : this.open.delete(k); this.keep(); };
    n.sum = () => {
      const m = $('small', n), c = ids.filter(changed).length, item = ids.find((i) => i.endsWith('.item') || i === 'hair.style' || i === 'outfit.look');
      const v = item && S.values[item], l = item && !['auto', 'none', ''].includes(v) && options(item).find((o) => o[0] === v)?.[1];
      m.textContent = l || (c ? `${c} changed` : ''); m.className = c ? 'c' : '';
    };
    n.sum();
    set(this.open.has(k));
    this.list.append(n);
  }

  onlyChanged() {
    const ids = Object.keys(S.P).filter(changed);
    this.head.innerHTML = `<h2>${ids.length} changed</h2>`;
    if (!ids.length) { this.list.append(el('<div class="empty"><b>Nothing changed yet</b>Every control you move shows up here, so you can find it again.</div>')); return; }
    for (const i of ids) this.list.append(this.row(i, true));
  }

  find(q) {
    q = q.trim(); this.query = q;
    if (!q) return this.draw();
    const words = q.toLowerCase().split(/\s+/).filter((w) => w.length > 1 && !/^(a|an|the|make|her|him|his|it|more|and|with|of|to)$/.test(w)), ids = [];
    for (const p of Object.values(S.P)) {
      const l = `${p.label} ${p.group}`.toLowerCase(), all = `${l} ${p.id} ${p.section} ${(p.aliases || []).join(' ')} ${p.plus || ''} ${p.minus || ''}`.toLowerCase();
      if (words.length && words.every((w) => all.includes(w))) ids.push([words.every((w) => l.includes(w)) ? 0 : words.every((w) => `${p.id} ${(p.aliases || []).join(' ')}`.toLowerCase().includes(w)) ? 1 : 2, p.id]);
    }
    ids.sort((a, b) => a[0] - b[0]);
    this.results(ids.map((x) => x[1]), []);
    clearTimeout(this.ask);
    this.ask = setTimeout(async () => { // the server knows many more words
      try {
        const r = await act('find', { query: q });
        if (this.query !== q) return;
        const strong = ids.filter((x) => x[0] === 0).map((x) => x[1]);
        this.results([...new Set([...(r.meant || []), ...strong, ...r.controls, ...(r.meant?.length ? [] : ids.map((x) => x[1]))])], r.things || []);
      } catch (e) { console.warn(e); }
    }, 160);
  }

  results(ids, things) {
    const at = document.activeElement?.closest?.('.row');
    if (at && this.list.contains(at)) return; // somebody is already using a result
    this.rows.clear(); this.list.textContent = '';
    for (const b of $('#tabs').children) b.classList.remove('on');
    this.head.innerHTML = `<h2>${ids.length ? `${Math.min(ids.length, 60)} controls` : 'No control found'}</h2>`;
    if (things.length) {
      const t = el('<div class="things"></div>');
      for (const x of things) {
        const c = el(`<button class="chip" title="Use it">${esc(x.label)} <small>${esc(x.kind.replace('_', ' ').replace(/s$/, ''))}</small></button>`);
        c.onclick = () => (x.kind === 'presets' ? run(() => doing('open', { spec: x.id })) : run(() => doing('set', { params: x.set, label: x.label })));
        t.append(c);
      }
      this.list.append(t);
    }
    for (const i of ids.slice(0, 60)) if (S.P[i]) this.list.append(this.row(i, true));
    const say = el(`<div class="things"><button class="chip">${icon('check', 14)}Do it: &ldquo;${esc(this.query)}&rdquo;</button></div>`);
    say.title = 'Reads the words as a wish for this character';
    say.firstElementChild.onclick = () => run(() => doing('read', { text: this.query, onto: true })).then((r) => r && toast(r.changed?.length ? `${r.changed.length} controls changed` : 'These words did not change anything.'));
    this.list.append(say);
    if (!ids.length && !things.length) this.list.append(el('<div class="empty"><b>Nothing with these words</b>Try a part of the body, a piece of clothing or a colour.</div>'));
  }

  row(id, where = false) {
    const p = S.P[id], tip = [p.tip, p.plus || p.minus ? `More: ${p.plus || '-'}. Less: ${p.minus || '-'}.` : '', `Double-click resets. (${id})`].filter(Boolean).join('\n');
    const r = el(`<div class="row" data-id="${id}"><div class="t"><span title="${esc(tip)}">${esc(p.label)}${where ? ` <small class="where">${esc(p.group)}</small>` : ''}</span><button class="k rs" title="Reset" tabindex="-1">${icon('reset', 13)}</button><button class="k lk" title="Lock: random changes leave it alone" aria-pressed="false" tabindex="-1">${icon('unlock', 13)}</button></div></div>`), t = $('.t', r);
    $('.lk', r).onclick = () => lock([id], !isLocked(id));
    $('.rs', r).onclick = () => change({ [id]: S.base[id] });
    $('.t span', r).ondblclick = () => change({ [id]: S.base[id] });
    r.set = { slider: number, int: number, color: colour, choice: choice, toggle: toggle, text: text, list: text }[p.kind](p, r, t);
    this.rows.set(id, r);
    this.mark(r);
    return r;
  }

  mark(r) {
    const id = r.dataset.id, l = isLocked(id), b = $('.lk', r);
    r.classList.toggle('changed', changed(id)); r.classList.toggle('locked', l);
    if (b.getAttribute('aria-pressed') !== String(l)) { b.setAttribute('aria-pressed', l); b.innerHTML = icon(l ? 'lock' : 'unlock', 13); }
    r.set(S.values[id]);
  }

  dots() { for (const b of $('#tabs').children) { const on = Object.values(this.groups[b.dataset.s] || {}).flat().some(changed), i = $('i', b); if (on && !i) b.append(document.createElement('i')); else if (!on) i?.remove(); } }

  refresh(ids) {
    for (const [i, r] of this.rows) if (!ids || ids.includes(i)) this.mark(r);
    for (const g of this.list.children) g.sum?.();
    this.dots();
  }
}

// ---------------------------------------------------------------- one function per kind: builds the row, returns how to show a value
function number(p, r, t) {
  const n = el(`<input class="num" inputmode="decimal" aria-label="${esc(p.label)}, number">`), step = p.kind === 'int' ? 1 : (p.max - p.min) / 400;
  const s = el(`<input type="range" min="${p.min}" max="${p.max}" step="${step}" aria-label="${esc(p.label)}">`);
  t.append(n);
  r.append(s, el(`<div class="ends"><span>${esc(p.minus || '')}</span><span>${esc(p.plus || '')}</span></div>`));
  const at = (v) => (100 * (v - p.min)) / (p.max - p.min), zero = p.min < 0 && p.max > 0 ? at(0) : 0;
  const paint = (v) => { const x = at(v); s.style.setProperty('--a', `${Math.min(x, zero)}%`); s.style.setProperty('--b', `${Math.max(x, zero)}%`); };
  s.oninput = () => { const v = p.kind === 'int' ? Math.round(+s.value) : +(+s.value).toFixed(4); paint(v); n.value = show(p, v); s.busy = true; change({ [p.id]: v }, { done: false }); };
  s.onchange = () => { s.busy = false; change({ [p.id]: p.kind === 'int' ? Math.round(+s.value) : +(+s.value).toFixed(4) }); };
  s.ondblclick = () => { s.busy = false; change({ [p.id]: S.base[p.id] }); };
  s.onwheel = (e) => { if (document.activeElement === s) { e.preventDefault(); s.value = +s.value - Math.sign(e.deltaY) * step * 4; s.oninput(); s.onchange(); } };
  n.onfocus = () => n.select();
  n.onkeydown = (e) => { if (e.key === 'Enter') n.blur(); else if (e.key === 'Escape') { n.value = show(p, S.values[p.id]); n.blur(); } else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') { e.preventDefault(); const d = (e.key === 'ArrowUp' ? 1 : -1) * step * (e.shiftKey ? 20 : 4); change({ [p.id]: Math.min(p.max, Math.max(p.min, S.values[p.id] + d)) }); n.value = show(p, S.values[p.id]); } };
  n.onchange = () => { const v = parseFloat(n.value.replace(',', '.')); if (Number.isFinite(v)) change({ [p.id]: Math.min(p.max, Math.max(p.min, v)) }); n.value = show(p, S.values[p.id]); };
  return (v) => { if (s.busy) return; if (+s.value !== v) s.value = v; paint(v); if (document.activeElement !== n) n.value = show(p, v) + (p.unit && p.unit.length < 3 ? ` ${p.unit}` : ''); };
}

function colour(p, r) {
  const set = /lip/.test(p.id) ? COLOURS.lips : /eyeshadow|eyeliner|blush|lash/.test(p.id) ? COLOURS.eyes : /^skin/.test(p.id) ? COLOURS.skin : /hair|brow|beard/.test(p.id) ? COLOURS.hair : COLOURS.any;
  const c = el(`<div class="col"><div class="sw"><input type="color" aria-label="${esc(p.label)}"></div><input class="txt" aria-label="${esc(p.label)} as text" spellcheck="false" placeholder="automatic"><button class="tb" title="Back to automatic">Auto</button></div>`);
  const i = $('input[type=color]', c), x = $('.txt', c), sw = $('.sw', c), sws = el(`<div class="sws">${set.map((h) => `<button style="background:${h}" data-c="${h}" title="${h}" aria-label="${h}"></button>`).join('')}</div>`);
  r.append(c, sws);
  i.oninput = () => { sw.style.background = i.value; change({ [p.id]: i.value }, { done: false }); };
  i.onchange = () => change({ [p.id]: i.value });
  x.onchange = () => run(() => doing('set', { params: { [p.id]: x.value.trim() || p.default }, label: p.label }));
  x.onkeydown = (e) => { if (e.key === 'Enter') x.blur(); };
  $('.tb', c).onclick = () => change({ [p.id]: S.base[p.id] });
  sws.onclick = (e) => { const b = e.target.closest('button'); if (b) change({ [p.id]: b.dataset.c }); };
  return (v) => { sw.classList.toggle('auto', !v); sw.style.background = v || ''; if (v && i.value !== v) i.value = v; if (document.activeElement !== x) x.value = v || ''; };
}

export function labelOf(id, v = S.values[id]) { return options(id).find((c) => c[0] === v)?.[1] ?? String(v || 'None'); }

function choice(p, r) {
  const o = options(p.id);
  if (o.length <= 7 && !/\.(item|fabric|pattern|look|style|design)$/.test(p.id)) {
    const s = el(`<select aria-label="${esc(p.label)}">${o.map((c) => `<option value="${esc(c[0])}">${esc(c[1])}</option>`).join('')}</select>`);
    r.append(s);
    s.onchange = () => change({ [p.id]: s.value });
    return (v) => { s.value = v; };
  }
  const b = el(`<button class="pick"><span class="ph"></span><span></span>${icon('chev', 15)}</button>`);
  r.append(b);
  b.onclick = () => parts.side.gallery(p.id);
  let last;
  return (v) => {
    b.children[1].textContent = labelOf(p.id, v);
    if (v === last) return;
    last = v;
    b.classList.toggle('bare', !S.thumbs?.[p.id]);
    if (!hasThumb(p.id, v)) { if (b.firstElementChild.tagName === 'IMG') b.firstElementChild.replaceWith(el('<span class="ph"></span>')); return; }
    const im = new Image(); im.alt = '';
    im.onload = () => { if (last === v) b.firstElementChild.replaceWith(im); };
    im.onerror = () => { if (last === v && b.firstElementChild.tagName === 'IMG') b.firstElementChild.replaceWith(el('<span class="ph"></span>')); };
    im.src = thumb(p.id, v);
  };
}

function toggle(p, r, t) {
  const b = el(`<button class="sw2" role="switch" aria-label="${esc(p.label)}"></button>`);
  t.append(b);
  b.onclick = () => change({ [p.id]: !S.values[p.id] });
  return (v) => b.setAttribute('aria-checked', !!v);
}

function text(p, r) {
  const list = p.kind === 'list', x = list ? el(`<textarea class="txt" rows="2" spellcheck="false" aria-label="${esc(p.label)}" placeholder="[ ] a list as JSON, see the tip on the name"></textarea>`) : el(`<input class="txt" spellcheck="false" aria-label="${esc(p.label)}" placeholder="${esc((p.tip || '').slice(0, 60))}">`);
  r.append(x);
  x.onchange = () => { let v = x.value.trim(); if (list) { try { v = v ? JSON.parse(v) : []; } catch { toast('This is not a valid JSON list.', true); return; } } run(() => doing('set', { params: { [p.id]: v }, label: p.label })); };
  return (v) => { if (document.activeElement !== x) x.value = list ? (v?.length ? JSON.stringify(v) : '') : v ?? ''; };
}
