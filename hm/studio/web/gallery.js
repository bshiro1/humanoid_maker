// The right side: pictures to choose from, people, and the film pictures and exports that were made.
import { $, S, el, esc, change, doing, hasThumb, options, run, toast, oops } from './app.js';
import { act, json, picture, thumb } from './net.js';
import { icon } from './icons.js';
import * as talk from './dialogs.js';

const HEX = /^#[0-9a-f]{6}$/i;

export class Side {
  constructor() {
    this.root = $('#side');
    this.root.innerHTML = `<div class="sidetabs" role="tablist"><button data-t="people" role="tab">People</button><button data-t="gallery" role="tab">Gallery</button><button data-t="made" role="tab">Made</button></div><div class="list"></div>`;
    this.list = $('.list', this.root); this.tab = 'people'; this.control = 'hair.style'; this.jobs = []; this.lib = null; this.q = ''; this.tag = '';
    $('.sidetabs', this.root).onclick = (e) => { const b = e.target.closest('button'); if (b) this.show(b.dataset.t); };
    this.show('people'); this.library(); this.watch();
  }

  show(tab) {
    this.tab = tab;
    for (const b of $('.sidetabs', this.root).children) b.classList.toggle('on', b.dataset.t === tab);
    this[tab]();
  }

  refresh(ids) { if (this.tab === 'gallery' && (!ids || ids.includes(this.control))) this.select(); }

  async library() { try { this.lib = await act('library'); } catch (e) { oops(e); return; } if (this.tab !== 'gallery') this[this.tab](); }

  // ---- people: a good place to start
  people() {
    const L = this.lib, l = this.list;
    l.innerHTML = `<div class="gh"><h3>Start from somebody</h3><p>Pick a person, then change anything on the left.</p></div>
      <div class="acts"><button class="tb" data-a="face">${icon('Face', 16)}New face</button><button class="tb" data-a="random">${icon('dice', 16)}Random person</button><button class="tb" data-a="mix">${icon('mix', 16)}Mix two</button><button class="tb" data-a="new">${icon('plus', 16)}Start fresh</button></div>`;
    l.onclick = (e) => {
      const a = e.target.closest('[data-a]')?.dataset.a;
      if (a === 'face') run(() => doing('set', { seed: Math.floor(Math.random() * 1e6), params: S.locked.has('identity.face_seed') ? {} : { 'identity.face_seed': 0 }, label: 'New face' }));
      else if (a === 'random') run(() => doing('random', { locked: [...S.locked] }));
      else if (a === 'mix') talk.mix(); else if (a === 'new') run(() => doing('new'));
    };
    if (!L) { l.append(el('<div class="empty">Reading the library&hellip;</div>')); return; }
    if (L.presets.length) {
      l.append(el('<div class="sub">Ready-made people</div>'));
      const g = el(`<div class="grid${S.thumbs?.preset ? '' : ' plain'}"></div>`);
      for (const p of L.presets) g.append(this.card(hasThumb('preset', p.id) && thumb('preset', p.id), p.label, () => run(() => doing('open', { spec: p.id, label: p.label })), p.about));
      l.append(g);
    }
    l.append(el('<div class="sub">Saved by you</div>'));
    if (!L.saved.length) l.append(el('<div class="empty"><b>Nothing saved yet</b>Press Ctrl+S to keep a character here. The one you are working on is kept anyway.</div>'));
    for (const p of L.saved) {
      const c = el(`<button class="chip" style="margin:0 0 6px 12px;border-radius:7px" title="${esc(p.file)}">${esc(p.name)} <small>${esc(p.changed)}</small></button>`), d = el(`<button class="tb" style="height:24px;display:inline-flex;vertical-align:top" title="Remove">${icon('trash', 14)}</button>`), w = el('<div></div>');
      c.onclick = () => run(() => doing('open', { spec: p.file, label: p.name })); d.onclick = () => run(async () => { toast((await act('delete', { name: p.name })).said); this.library(); });
      w.append(c, d); l.append(w);
    }
  }

  // ---- choices with pictures
  gallery(id) {
    if (id && id !== this.control) { this.control = id; this.q = ''; this.tag = ''; }
    if (this.tab !== 'gallery') { this.tab = 'gallery'; for (const b of $('.sidetabs', this.root).children) b.classList.toggle('on', b.dataset.t === 'gallery'); }
    const p = S.P[this.control], l = this.list, all = options(this.control);
    if (!p) { l.innerHTML = '<div class="empty"><b>Nothing to choose here</b></div>'; return; }
    l.onclick = null;
    l.innerHTML = `<div class="gh"><h3>${esc(p.section === 'Clothes' ? p.group : p.label)}</h3><p>${esc(p.section === 'Clothes' && !p.id.endsWith('.item') ? p.label : all.length + ' to choose from')}</p></div>`;
    const h = $('.gh', l);
    const near = p.section === 'Clothes' ? S.slots.filter((s) => S.P[`${s.prefix}.item`]).map((s) => [`${s.prefix}.item`, S.P[`${s.prefix}.item`].group]) : [['hair.style', 'Hair'], ['hair.color', 'Hair colour'], ['brows.style', 'Brows'], ['lashes.style', 'Lashes'], ['beard.style', 'Beard'], ['makeup.look', 'Make-up'], ['face_paint.design', 'Face paint'], ['eyes.color', 'Eyes'], ['skin.tone', 'Skin'], ['pose.name', 'Pose'], ['expression.mood', 'Mood']].filter((x) => S.P[x[0]]);
    const nav = el('<div class="chips"></div>');
    if (p.section === 'Clothes') near.unshift(['outfit.look', 'Outfits']);
    const seen = new Set();
    for (const [i, n] of near) { if (seen.has(i)) continue; seen.add(i); const c = el(`<button class="chip${i === p.id ? ' on' : ''}">${esc(n)}</button>`); c.onclick = () => this.gallery(i); nav.append(c); }
    h.append(nav);
    nav.querySelector('.on')?.scrollIntoView({ block: 'nearest', inline: 'center' });
    if (p.section === 'Clothes' && /\.(item|fabric|pattern)$/.test(p.id)) { // the same garment in another cloth
      const pre = p.id.split('.')[0], c = el('<div class="chips"></div>');
      for (const [k, n] of [['item', 'Piece'], ['fabric', 'Fabric'], ['pattern', 'Pattern']]) if (S.P[`${pre}.${k}`]) { const b = el(`<button class="chip${p.id === `${pre}.${k}` ? ' on' : ''}">${n}</button>`); b.onclick = () => this.gallery(`${pre}.${k}`); c.append(b); }
      h.append(c);
    }
    if (all.length > 14) {
      const f = el(`<div class="find"><label>${icon('search', 14)}<input type="search" placeholder="Filter" aria-label="Filter the gallery" value="${esc(this.q)}"></label></div>`);
      $('input', f).oninput = (e) => { this.q = e.target.value; this.fill(); };
      h.append(f);
      const count = {};
      for (const c of all) for (const t of c[2] || []) count[t] = (count[t] || 0) + 1;
      const tags = Object.entries(count).filter((x) => x[1] > 2 && x[1] < all.length * .8).sort((a, b) => b[1] - a[1]).slice(0, 14);
      if (tags.length > 1) {
        const c = el(`<div class="chips">${tags.map((t) => `<button class="chip${t[0] === this.tag ? ' on' : ''}" data-tag="${esc(t[0])}">${esc(t[0].replace(/_/g, ' '))}</button>`).join('')}</div>`);
        c.onclick = (e) => { const b = e.target.closest('button'); if (!b) return; this.tag = this.tag === b.dataset.tag ? '' : b.dataset.tag; for (const x of c.children) x.classList.toggle('on', x.dataset.tag === this.tag); this.fill(); };
        h.append(c);
      }
    }
    l.append(el(`<div class="grid${S.thumbs?.[p.id] ? '' : ' plain'}"></div>`));
    this.fill();
    l.scrollTop = 0;
    this.select(true);
  }

  fill() {
    const g = $('.grid', this.list), w = this.q.toLowerCase().split(/\s+/).filter(Boolean), id = this.control;
    if (!g) return;
    g.textContent = '';
    const rows = options(id).filter((c) => (!this.tag || (c[2] || []).includes(this.tag)) && w.every((x) => `${c[1]} ${c[0]} ${(c[2] || []).join(' ')}`.toLowerCase().includes(x)));
    for (const c of rows) { const k = this.card(hasThumb(id, c[0]) && thumb(id, c[0]), c[1], () => change({ [id]: c[0] }, { label: c[1] }), (c[2] || []).filter((t) => !HEX.test(t)).join(', ')); k.dataset.v = c[0]; g.append(k); }
    if (!rows.length) g.append(el('<div class="empty" style="grid-column:1/-1"><b>Nothing fits</b>Try fewer words.</div>'));
    this.select();
  }

  select(scroll) { for (const c of this.list.querySelectorAll('.grid .card')) { const on = c.dataset.v === String(S.values[this.control]); c.classList.toggle('on', on); if (on && scroll) c.scrollIntoView({ block: 'nearest' }); } }

  card(src, label, go, tip) {
    const c = el(`<button class="card" title="${esc(tip ? `${label}: ${tip}` : label)}">${src ? `<img loading="lazy" alt="" src="${esc(src)}">` : `<div class="im">${/^(none|no |bare)/i.test(label) ? 'none' : ''}</div>`}<span>${esc(label)}</span></button>`);
    c.onclick = go;
    return c;
  }

  // ---- film pictures and exports
  made() {
    const l = this.list;
    l.onclick = null;
    l.innerHTML = '<div class="gh"><h3>Pictures, films and exports</h3><p>They are made next to your work: you can go on.</p></div><div id="jobs"></div><div class="sub">Pictures and films</div>';
    this.drawJobs();
    const p = this.lib?.pictures || [];
    if (!p.length) { l.append(el('<div class="empty"><b>No pictures yet</b>&ldquo;Film picture&rdquo; at the top makes one with every hair and pore.</div>')); return; }
    const b = el(`<button class="tb">${icon('folder', 14)}Folder</button>`);
    b.onclick = () => run(() => act('reveal', { path: `${S.home}/pictures` }));
    $('.sub', l).append(b);
    const g = el('<div class="grid big pics"></div>');
    for (const x of p) { const c = this.card(picture(x.name), x.name.replace(/_\d{8}_\d{6}\.\w+$/, '').replace(/_/g, ' '), () => lens(picture(x.name)));
      if (x.name.endsWith('.mp4')) { const v = el(`<video muted loop playsinline preload="metadata" src="${esc(picture(x.name))}"></video>`); $('img', c).replaceWith(v); c.onmouseenter = () => v.play().catch(() => {}); c.onmouseleave = () => v.pause(); }
      g.append(c); }
    l.append(g);
  }

  drawJobs() {
    const box = $('#jobs', this.root);
    if (!box) return;
    box.textContent = '';
    for (const j of [...this.jobs].reverse().slice(0, 8)) {
      const on = j.state === 'running' || j.state === 'waiting', guess = { picture: 70, film: 45 }[j.kind] || 90;
      const f = on ? Math.max(j.progress * .5, j.progress >= .5 ? .5 + .48 * (1 - Math.exp(-j.seconds / guess)) : Math.min(.45, j.seconds / guess * .6)) : 1;
      const d = el(`<div class="job"><div class="t"><span>${esc(j.title)}</span></div>${on ? `<div class="p"><i style="width:${Math.round(f * 100)}%"></i></div>` : ''}<small></small></div>`), s = $('small', d);
      s.textContent = j.state === 'failed' ? j.error : j.state === 'done' ? `done in ${Math.round(j.seconds)} s` + (j.kind === 'export' ? `, ${(j.result.files || []).length} files` : '') : on ? `${j.text}${j.seconds ? `, ${Math.round(j.seconds)} s` : ''}` : j.state;
      s.className = j.state === 'failed' ? 'bad' : '';
      const add = (n, tip, go) => { const b = el(`<button class="tb" style="height:24px" title="${tip}">${icon(n, 15)}</button>`); b.onclick = go; $('.t', d).append(b); };
      if (on) add('close', 'Stop', () => run(async () => { await act('cancel', { id: j.id }); this.poll(); }));
      if (j.state === 'done' && j.kind === 'export') add('folder', 'Open the folder', () => run(() => act('reveal', { path: j.result.folder })));
      if (j.state === 'done' && j.kind !== 'export') add(j.kind === 'film' ? 'play' : 'picture', 'Show', () => lens(picture(j.result.file.split(/[\\/]/).pop())));
      for (const w of (j.state === 'done' && j.result.warnings) || []) d.append(el(`<small>${esc(w)}</small>`));
      box.append(d);
    }
  }

  async poll() {
    const old = Object.fromEntries(this.jobs.map((j) => [j.id, j.state]));
    this.jobs = (await json('/api/jobs')).jobs;
    for (const j of this.jobs) {
      if (!old[j.id] || old[j.id] === j.state) continue;
      if (j.state === 'done') { toast({ picture: 'Your film picture is ready.', film: 'Your film is ready.' }[j.kind] || `Exported to ${j.result.folder}`); await this.library(); if (j.kind !== 'export') this.show('made'); }
      if (j.state === 'failed') toast(j.error, true);
    }
    if (this.tab === 'made') this.drawJobs();
    return this.jobs.some((j) => ['running', 'waiting'].includes(j.state));
  }

  watch() { clearTimeout(this.timer); this.poll().catch(() => true).then((busy) => { if (busy) this.timer = setTimeout(() => this.watch(), 700); }); }
}

export function lens(src) {
  const d = el(`<div class="lens" role="dialog" aria-label="Picture">${/\.mp4\?/.test(src) ? `<video controls autoplay loop muted playsinline src="${esc(src)}"></video>` : `<img alt="Film picture" src="${esc(src)}">`}</div>`), off = () => { d.remove(); removeEventListener('keydown', key, true); }, key = (e) => { if (e.key === 'Escape') { e.stopPropagation(); off(); } };
  d.onclick = (e) => { if (e.target.tagName !== 'VIDEO') off(); }; addEventListener('keydown', key, true);
  document.body.append(d);
}
