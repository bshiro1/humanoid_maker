// The studio page: holds the values, sends changes, listens for new parts.
import { View, SHOTS } from './view.js';
import { act, bytes, json, packet, Trouble } from './net.js';
import { icon } from './icons.js';
import { Panel } from './controls.js';
import { Side } from './gallery.js';
import * as talk from './dialogs.js';

export const $ = (q, el = document) => el.querySelector(q);
export const el = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };
export const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

export const S = { P: {}, lists: [], values: {}, base: {}, locked: new Set(JSON.parse(localStorage.getItem('hm-locks') || '[]')), rev: 0, steps: { undo: [], redo: [] }, name: '', busy: null, light: localStorage.getItem('hm-light') || 'studio', back: 'auto' };
let view, panel, side, lost = 0;

// ---------------------------------------------------------------- messages
export function toast(text, bad = false, ms = 3200) {
  const t = el(`<div class="toast${bad ? ' bad' : ''}"></div>`);
  t.textContent = text;
  $('#toasts').append(t);
  while ($('#toasts').children.length > 3) $('#toasts').firstChild.remove();
  setTimeout(() => t.remove(), bad ? 6500 : ms);
}
export const oops = (e) => { console.warn(e); toast(e instanceof Trouble ? e.message : 'The studio does not answer. Is its window still open?', true); };
export async function run(fn) { try { return await fn(); } catch (e) { oops(e); return null; } }

// ---------------------------------------------------------------- changes: only the newest counts, one request at a time
let waiting = {}, final = null, flying = false, ask = false, shown = null;
export function change(params, { done = true, label } = {}) {
  for (const [k, v] of Object.entries(params)) if (typeof v !== 'string' || !/^[+-]=?\d/.test(v)) S.values[k] = v;
  Object.assign(waiting, params);
  if (done) final = label || names(Object.keys(params));
  pump();
  panel.refresh(Object.keys(params)); side.refresh(Object.keys(params));
}
const names = (ids) => (ids.length === 1 ? S.P[ids[0]]?.label || 'Change' : `${S.P[ids[0]]?.group || 'Several'} (${ids.length})`);

async function pump() {
  if (flying || !(ask || final || Object.keys(waiting).length)) return;
  flying = true;
  const params = waiting, label = final, full = ask;
  waiting = {}; final = null; ask = false;
  try {
    const buf = await bytes('/api/live', { params, final: !!label, label, pose: full ? null : shown });
    shown = packet(buf).head.pose;
    flying = false; pump(); // the server works on the next one while this one is drawn
    const head = await view.take(buf);
    S.rev = head.rev; lost = 0;
    if (head.undo) steps(head.undo);
    const back = Object.entries(head.values || {}).filter(([k]) => !(k in waiting));
    for (const [k, v] of back) S.values[k] = v;
    if (back.length) { const ids = back.map((b) => b[0]); panel.refresh(ids); side.refresh(ids); }
    for (const n of head.notes || []) if (n.level !== 'info' && n.text) toast(n.text);
  } catch (e) { oops(e); shown = null; await new Promise((ok) => setTimeout(ok, 800)); flying = false; pump(); }
}
export const again = () => { ask = true; pump(); };
const quiet = async () => { while (flying || final || Object.keys(waiting).length) await new Promise((ok) => setTimeout(ok, 25)); };

export async function doing(op, body = {}, said = true) { // everything that replaces the character or many values
  await quiet();
  const st = await act(op, body);
  if (st.values) take(st);
  if (st.said && said) toast(st.said);
  for (const n of (st.notes || []).slice(0, 2)) if (n.text && n.level !== 'info') toast(n.text);
  return st;
}
export function take(st) {
  S.values = st.values; S.name = st.name; S.seed = st.seed; S.rev = st.rev; S.tier = st.tier;
  $('#name').value = st.name; document.title = `${st.name} - Humanoid Maker`;
  steps(st.steps); tierbar(); panel.refresh(); side.refresh(); again();
}
export const undo = () => run(() => doing('undo'));
export const redo = () => run(() => doing('redo'));

function steps(s) {
  S.steps = s;
  const u = $('#undo'), r = $('#redo');
  if (!u) return;
  u.disabled = !s.undo.length; r.disabled = !s.redo.length;
  u.title = s.undo.length ? `Undo: ${s.undo.at(-1)} (Ctrl+Z)` : 'Nothing to undo'; r.title = s.redo.length ? `Redo: ${s.redo.at(-1)} (Ctrl+Y)` : 'Nothing to redo';
}

// ---------------------------------------------------------------- news: parts that were made again
async function news() {
  for (;;) {
    try {
      const head = await view.take(await bytes('/api/news', { have: view.revs, rev: S.rev, busy: S.busy }));
      if (lost > 1) { toast('The studio is back.'); lost = 0; }
      S.busy = head.busy; working(head.busy);
      if (head.undo && !flying) steps(head.undo);
      facts();
      if (head.stale) again();
      if (head.rev > S.rev && !flying && !Object.keys(waiting).length) { const st = await json('/api/start'); if (st.rev > S.rev) take(st); }
      for (const p of head.parts) if (p.error) toast(`The ${p.name.replace('skin_', '')} could not be made: ${p.error}`, true);
    } catch (e) {
      if (e instanceof Trouble && /key/.test(e.message)) { cover('This page belongs to an older start of the studio. Open the link that its window shows now.', true); return; }
      lost++;
      if (lost === 2) { working(null); toast('The studio does not answer. Is its window still open? Your character is saved.', true); }
      await new Promise((ok) => setTimeout(ok, Math.min(800 * lost, 5000)));
    }
  }
}
let hide;
function working(b) {
  const w = $('#work');
  clearTimeout(hide);
  if (b) { $('span', w).textContent = `making ${b}`; hide = setTimeout(() => w.classList.add('on'), 220); } else hide = setTimeout(() => w.classList.remove('on'), 150);
}
const cover = (text, bad) => { $('#covertext').textContent = text; $('#cover').classList.toggle('bad', !!bad); $('#cover').classList.remove('off'); };

function facts() {
  const z = view.sizes;
  if (!z) return;
  const t = S.tiers.find((x) => x.id === S.tier), k = (n) => (n > 9999 ? Math.round(n / 1000) + 'k' : n.toLocaleString('en'));
  const parts = Object.entries(z.by_part).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([n, v]) => `${n} ${k(v)}`).join(' &middot; ');
  $('#facts').innerHTML = `<b>${k(z.triangles)} triangles</b> <span>${parts}</span><br><span>Textures ${z.texture >= 1024 ? z.texture / 1024 + 'K' : z.texture + ' px'} in files${z.texture > 1024 ? ', smaller in this view' : ''}</span>${S.tier === 1 ? '<span class="note">Tier 1 has every hair and pore and is made for film pictures. This live view shows tier 2.</span>' : ''}`;
  void t;
}

// ---------------------------------------------------------------- bars
function topbar() {
  $('#top').innerHTML = `<div class="brand"><img src="/web/icon.svg" alt="Humanoid Maker"></div><input id="name" maxlength="60" spellcheck="false" aria-label="Name of the character">
    <button class="tb" id="undo" aria-label="Undo">${icon('undo')}</button><button class="tb" id="redo" aria-label="Redo">${icon('redo')}</button><i class="sep"></i>
    <button class="tb" id="random" title="Random (R)">${icon('dice')}<span class="wide">Random</span></button><button class="tb" id="mix" title="Mix two people, or make a child">${icon('mix')}<span class="wide">Mix</span></button>
    <span class="gap"></span><div class="tiers" role="radiogroup" aria-label="Quality tier"></div><span class="gap"></span>
    <button class="tb" id="open" title="Open (Ctrl+O)">${icon('open')}<span class="wide">Open</span></button><button class="tb" id="save" title="Save (Ctrl+S)">${icon('save')}<span class="wide">Save</span></button><button class="tb" id="spec" title="Copy or paste the character as JSON">${icon('code')}</button><button class="tb" id="help" title="Help (?)">${icon('help')}</button><i class="sep"></i>
    <button class="tb line" id="film" title="A picture as good as it gets, made with Blender (P)">${icon('camera')}<span class="mid">Film picture</span></button><button class="tb line" id="move" title="Watch one of the animations on this character (M)">${icon('film')}<span class="mid">Animations</span></button><button class="tb main" id="export" title="Files for your game (Ctrl+E)">${icon('export')}Export</button>`;
  $('#undo').onclick = undo; $('#redo').onclick = redo;
  $('#name').onchange = (e) => run(() => doing('set', { name: e.target.value.trim() || 'Humanoid', label: 'Name' }));
  $('#name').onkeydown = (e) => { if (e.key === 'Enter') e.target.blur(); };
  $('#random').onclick = (e) => talk.randomMenu(e.currentTarget);
  $('#mix').onclick = () => talk.mix();
  $('#open').onclick = () => talk.open(); $('#save').onclick = save; $('#spec').onclick = () => talk.spec(); $('#help').onclick = () => talk.help();
  $('#film').onclick = () => talk.film(view); $('#move').onclick = () => talk.moving(); $('#export').onclick = () => talk.exporting();
}
export const save = () => run(() => doing('save', { name: $('#name').value.trim() || 'Humanoid' })).then(() => side.library());

const SHORT = { 1: 'Film', 2: 'Realistic', 3: 'Semi', 4: 'Medium', 5: 'Low poly' };
function tierbar() {
  const b = $('.tiers');
  b.innerHTML = S.tiers.map((t) => `<button role="radio" aria-checked="${t.id === S.tier}" class="${t.id === S.tier ? 'on' : ''}" data-t="${t.id}" title="Tier ${t.id}: ${t.name}"><b>${t.id}</b>${SHORT[t.id]}</button>`).join('');
  b.onclick = (e) => { const t = e.target.closest('button'); if (t && +t.dataset.t !== S.tier) { S.tier = +t.dataset.t; tierbar(); run(() => doing('tier', { tier: S.tier })); } };
}

function stagebar() {
  $('#tools').innerHTML = `<div class="float"><button class="tb" id="blight" title="Light">${icon('sun')}</button><button class="tb" id="bback" title="Background">${icon('back')}</button><button class="tb" id="bwire" title="Wireframe (W)">${icon('wire')}</button><button class="tb" id="bspin" title="Turntable (T)">${icon('turn')}</button><button class="tb" id="btest" title="Play expressions and poses">${icon('play')}</button><button class="tb" id="bsnap" title="Save what you see as a picture">${icon('picture')}</button></div>`;
  $('#blight').onclick = (e) => menu(e.currentTarget, S.lights.map((l) => ({ text: l.label, on: l.id === S.light, go: () => light(l.id) })));
  $('#bback').onclick = (e) => menu(e.currentTarget, [['auto', 'Fits the light'], ['dark', 'Dark'], ['light', 'Light'], ['green', 'Green screen'], ['photo', 'Surrounding']].map(([k, t]) => ({ text: t, on: S.back === k, go: () => { S.back = k; view.background(k); } })));
  $('#bwire').onclick = wire; $('#bspin').onclick = spin; $('#btest').onclick = play;
  $('#bsnap').onclick = async () => { const b = await view.snapshot(), a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = `${S.name}.jpg`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); };
  const main = ['body', 'portrait', 'face', 'eyes', 'mouth', 'profile', 'hands', 'shoes', 'back'];
  $('#shots').innerHTML = `<div class="float">${main.map((s, i) => `<button data-s="${s}" title="${s[0].toUpperCase() + s.slice(1)} (${i + 1})">${s[0].toUpperCase() + s.slice(1)}</button>`).join('')}</div>`;
  $('#shots').onclick = (e) => { const b = e.target.closest('button'); if (b) look(b.dataset.s); };
}
export function look(s) { view.look(s); mark(); }
const mark = () => { for (const b of document.querySelectorAll('#shots button')) b.classList.toggle('on', b.dataset.s === view.shot); };
const wire = () => { view.wireframe(!view.wire); $('#bwire').classList.toggle('on', view.wire); };
const spin = () => { view.spin = !view.spin; $('#bspin').classList.toggle('on', view.spin); view.dirty = true; if (!view.spin && view.shot) view.look(view.shot); };
async function light(id) { S.light = id; localStorage.setItem('hm-light', id); await run(() => view.light(id)); }

let playing = null;
async function play() { // walks through moods and poses without touching the history
  if (playing) { playing = null; return; }
  const me = playing = {}, keep = { 'expression.mood': S.values['expression.mood'], 'expression.strength': S.values['expression.strength'], 'pose.name': S.values['pose.name'] };
  $('#btest').innerHTML = icon('stop'); $('#btest').classList.add('on');
  const moods = options('expression.mood').map((c) => c[0]).filter((m) => m !== 'neutral' && m !== 'none'), poses = options('pose.name').map((c) => c[0]);
  const close = view.camera.position.distanceTo(view.controls.target) < 2.2, list = close ? moods.map((m) => ['expression.mood', m]) : poses.map((p) => ['pose.name', p]);
  for (const [k, v] of list) {
    if (playing !== me) break;
    toast(options(k).find((c) => c[0] === v)[1], false, 1000);
    change({ [k]: v }, { done: false });
    await new Promise((ok) => setTimeout(ok, 1150));
  }
  change(keep, { done: false });
  playing = playing === me ? null : playing;
  $('#btest').innerHTML = icon('play'); $('#btest').classList.remove('on');
}
export const options = (id) => (S.P[id]?.list !== undefined ? S.lists[S.P[id].list] : []);

export function menu(at, items) {
  $('.menu')?.remove();
  const m = el('<div class="menu" role="menu"></div>'), r = at.getBoundingClientRect();
  for (const i of items) {
    if (!i) { m.append(document.createElement('hr')); continue; }
    const b = el(`<button role="menuitem" class="${i.on ? 'on' : ''}">${i.icon ? icon(i.icon, 16) : ''}<span>${esc(i.text)}</span></button>`);
    b.onclick = () => { m.remove(); i.go(); };
    m.append(b);
  }
  document.body.append(m);
  m.style.top = `${Math.min(r.bottom + 5, innerHeight - m.offsetHeight - 8)}px`; m.style.left = `${Math.max(8, Math.min(r.left, innerWidth - m.offsetWidth - 8))}px`;
  m.querySelector('button')?.focus();
  const off = (e) => { if (!m.contains(e.target) || e.key === 'Escape') { m.remove(); removeEventListener('pointerdown', off, true); removeEventListener('keydown', key, true); } };
  const key = (e) => { const b = [...m.querySelectorAll('button')], i = b.indexOf(document.activeElement); if (e.key === 'Escape') { m.remove(); at.focus(); } else if (e.key === 'ArrowDown') b[(i + 1) % b.length].focus(); else if (e.key === 'ArrowUp') b[(i - 1 + b.length) % b.length].focus(); else return; e.preventDefault(); e.stopPropagation(); };
  setTimeout(() => { addEventListener('pointerdown', off, true); addEventListener('keydown', key, true); });
}

export const isLocked = (id) => S.locked.has(id);
export function lock(ids, on) { for (const i of ids) on ? S.locked.add(i) : S.locked.delete(i); localStorage.setItem('hm-locks', JSON.stringify([...S.locked])); panel.refresh(ids); }

// ---------------------------------------------------------------- mouse and keys
function pointer() {
  const c = $('#view'), hint = $('#hint');
  let down = null, last = 0;
  c.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY, e.button]; hint.style.opacity = 0; view.hover(null); });
  c.addEventListener('pointermove', (e) => {
    if (e.buttons) { mark(); return; }
    if (performance.now() - last < 70) return;
    last = performance.now();
    const h = view.pick(e.clientX, e.clientY), t = target(h);
    view.hover(h?.region ?? null);
    hint.style.opacity = t ? 1 : 0;
    if (t) { hint.textContent = t.label; hint.style.left = `${Math.min(e.offsetX, c.clientWidth - 130)}px`; hint.style.top = `${e.offsetY}px`; }
    c.style.cursor = t ? 'pointer' : 'grab';
  });
  c.addEventListener('pointerleave', () => { hint.style.opacity = 0; view.hover(null); });
  c.addEventListener('pointerup', (e) => {
    if (!down || down[2] !== 0 || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
    const t = target(view.pick(e.clientX, e.clientY));
    if (t) { panel.show(t.section, t.groups); if (t.control) side.gallery(t.control); }
  });
  c.addEventListener('dblclick', () => look('body'));
}
function target(h) {
  if (!h) return null;
  if (h.region !== null && h.region !== undefined) return S.regions[h.region];
  if (h.part === 'being') h = { ...h, part: h.slot ? 'outfit' : /^(eye|tear|cornea)/.test(h.name) ? 'eyes' : /^(gums|teeth|tongue)/.test(h.name) ? 'mouth' : /nail/.test(h.name) ? 'nails' : /^(fantasy|machine|claws|toe_claws)/.test(h.name) ? 'fantasy' : 'hair' };
  if (h.part === 'fantasy') return { label: 'Fantasy', section: 'Fantasy', groups: ['Race'], control: 'fantasy.race' };
  if (h.part === 'outfit') { const s = S.slots.find((x) => x.slot === h.slot), g = s && S.P[`${s.prefix}.item`]; return { label: h.label || 'Clothes', section: 'Clothes', groups: g ? [g.group] : [], control: g?.id }; }
  if (h.part === 'eyes') return { label: 'Eyes', section: 'Eyes', groups: ['Eye colour'], control: 'eyes.color' };
  if (h.part === 'mouth') return { label: 'Teeth', section: 'Face', groups: ['Teeth'] };
  if (h.part === 'nails') return { label: 'Nails', section: 'Makeup', groups: ['Finger nails'] };
  if (h.part === 'figure') return { label: 'Low-poly style', section: 'Output', groups: ['Low poly style'] };
  if (/brow/.test(h.name)) return { label: 'Eyebrows', section: 'Hair', groups: ['Eyebrows'], control: 'brows.style' };
  if (/lash/.test(h.name)) return { label: 'Eyelashes', section: 'Hair', groups: ['Eyelashes'], control: 'lashes.style' };
  if (/beard/.test(h.name)) return { label: 'Beard', section: 'Hair', groups: ['Beard'], control: 'beard.style' };
  if (h.part === 'hair') return { label: 'Hair', section: 'Hair', groups: ['Hairstyle', 'Cut and volume'], control: 'hair.style' };
  return null;
}
function keys() {
  addEventListener('keydown', (e) => {
    const c = e.ctrlKey || e.metaKey, k = e.key.toLowerCase(), typing = /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) && e.target.type !== 'range';
    if (c && k === 's') { e.preventDefault(); save(); } else if (c && k === 'o') { e.preventDefault(); talk.open(); } else if (c && k === 'e') { e.preventDefault(); talk.exporting(); } else if (c && k === 'f') { e.preventDefault(); $('#search').focus(); $('#search').select(); }
    else if (typing || document.querySelector('dialog[open]')) return;
    else if (c && (k === 'y' || (k === 'z' && e.shiftKey))) { e.preventDefault(); redo(); } else if (c && k === 'z') { e.preventDefault(); undo(); }
    else if (c || e.altKey) return;
    else if (k === '/') { e.preventDefault(); $('#search').focus(); } else if (k === '?') talk.help(); else if (k === 'w') wire(); else if (k === 't') spin(); else if (k === 'p') talk.film(view); else if (k === 'm') talk.moving(); else if (k === 'r') run(() => doing('random', { locked: [...S.locked] }));
    else if (/^[1-9]$/.test(k)) { const b = document.querySelectorAll('#shots button')[+k - 1]; if (b) look(b.dataset.s); }
  });
}

// ---------------------------------------------------------------- start
async function boot() {
  let st, ctl;
  try { [st, ctl] = await Promise.all([json('/api/start'), json('/api/controls')]); } catch (e) { cover(e.message, true); return; }
  Object.assign(S, { sections: st.sections, tiers: st.tiers, lights: st.lights, regions: st.regions, slots: st.slots, blender: st.blender, people: st.people, home: st.home, lists: ctl.lists });
  for (const p of ctl.params) { S.P[p.id] = p; S.base[p.id] = p.default; }
  await thumbs().catch(console.warn);
  topbar(); stagebar();
  try { view = new View($('#view')); } catch (e) { console.warn(e); cover('This browser cannot draw 3D pictures (WebGL is off). Please use a current Edge, Chrome or Firefox.', true); return; }
  window.studio = { view, S, change, doing }; // for tests and for AIs that drive the page
  view.onready = () => { $('#cover').classList.add('off'); mark(); if (!localStorage.getItem('hm-seen')) { localStorage.setItem('hm-seen', '1'); talk.help(true); } };
  view.onlost = () => cover('The graphics card dropped the picture. Reload the page: nothing is lost.', true);
  panel = new Panel(); side = new Side();
  take(st);
  pointer(); keys();
  if (st.note) toast(st.note);
  setInterval(() => { const a = view.anchors.eyes, on = !!a && view.camera.position.distanceTo(view.controls.target) < 1.5 && Math.abs(view.controls.target.y - a[1]) < .3; if (on !== S.near) { S.near = on; act('near', { on }).catch(() => { S.near = null; }); } }, 700);
  await light(S.lights.some((l) => l.id === S.light) ? S.light : 'studio');
  news();
}
export const hasThumb = (id, v) => !!S.thumbs?.[id]?.has(String(v));
const thumbs = async () => { const t = await act('thumbs'); S.thumbs = Object.fromEntries(Object.entries(t).map(([k, v]) => [k, new Set(v)])); };
export const parts = { get view() { return view; }, get panel() { return panel; }, get side() { return side; } };
export { SHOTS };
boot();
