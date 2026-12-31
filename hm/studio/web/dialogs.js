// Dialogs: export, film picture, animations, mix, open, JSON, help.
import { $, S, el, esc, doing, menu, oops, parts, run, toast } from './app.js';
import { act } from './net.js';
import { icon } from './icons.js';

export function dialog(title, html, buttons = []) {
  const d = el(`<dialog><header><h2>${esc(title)}</h2><button class="tb" aria-label="Close">${icon('close')}</button></header><div class="in">${html}</div><footer><span class="gap"></span></footer></dialog>`), f = $('footer', d);
  for (const [text, go, main] of buttons) {
    const b = el(`<button class="tb ${main ? 'main' : 'line'}">${esc(text)}</button>`);
    b.onclick = async () => { b.disabled = true; try { if ((await go(d)) !== false) d.close(); } catch (e) { oops(e); } b.disabled = false; };
    f.append(b);
  }
  if (!buttons.length) f.remove();
  $('header button', d).onclick = () => d.close();
  d.onclick = (e) => { if (e.target === d) d.close(); };
  d.onclose = () => d.remove();
  document.body.append(d); d.showModal();
  return d;
}
const chips = (name, items, on) => `<div class="checks" data-n="${name}">${items.map(([k, t, tip]) => `<button class="chip${on.includes(k) ? ' on' : ''}" data-k="${esc(k)}" title="${esc(tip || '')}">${esc(t)}</button>`).join('')}</div>`;
const wire = (d, name, many, then) => { const w = $(`[data-n=${name}]`, d); w.onclick = (e) => { const b = e.target.closest('button'); if (!b) return; if (many) b.classList.toggle('on'); else for (const x of w.children) x.classList.toggle('on', x === b); then?.(got(d, name)); }; };
const got = (d, name) => [...$(`[data-n=${name}]`, d).querySelectorAll('.on')].map((b) => b.dataset.k);
const put = (d, name, keys) => { for (const b of $(`[data-n=${name}]`, d).children) b.classList.toggle('on', keys.includes(b.dataset.k)); };

// ---- random
export function randomMenu(at) {
  const r = (section) => run(() => doing('random', { section, locked: [...S.locked] }));
  menu(at, [{ text: 'Whole person', icon: 'dice', go: () => r(null) }, { text: 'New face', icon: 'Face', go: () => run(() => doing('set', { seed: Math.floor(Math.random() * 1e6), params: { 'identity.face_seed': 0 }, label: 'New face' })) }, null,
    ...['Body', 'Face', 'Hair', 'Makeup', 'Clothes', 'Skin', 'Eyes'].map((s) => ({ text: `Only ${s.toLowerCase()}`, icon: s, go: () => r(s) })), null,
    { text: S.locked.size ? `${S.locked.size} locked controls stay` : 'Tip: lock what should stay', icon: 'lock', go: () => (S.locked.size ? unlockAll() : toast('Point at a control and press its lock.')) }]);
}
function unlockAll() { const ids = [...S.locked]; S.locked.clear(); localStorage.setItem('hm-locks', '[]'); parts.panel.refresh(ids); toast('Everything is unlocked.'); }

// ---- mix two people, or their child
export async function mix() {
  const L = parts.side.lib || { saved: [], presets: [] };
  const people = [['now', `${S.name} (this one)`], ...L.saved.map((p) => [p.file, p.name]), ...L.presets.map((p) => [p.id, p.label])];
  const sel = (n, i) => `<select id="${n}">${people.map((p, j) => `<option value="${esc(p[0])}"${j === Math.min(i, people.length - 1) ? ' selected' : ''}>${esc(p[1])}</option>`).join('')}</select>`;
  dialog('Mix two people', `<p>Blends two people into a new one, or makes their grown-up child. Undo brings the present character back.</p>${people.length < 2 ? '<p>Save a second character first (Ctrl+S), then it can be chosen here.</p>' : ''}<div class="two"><div class="field"><label for="ma">First</label>${sel('ma', 0)}</div><div class="field"><label for="mb">Second</label>${sel('mb', 1)}</div></div><div class="field"><label for="mk">How much of the second</label><input type="range" id="mk" min="0" max="1" step=".01" value=".5" style="--a:0%;--b:50%"></div>`,
    [['Child of both', (d) => doing('child', { mother: $('#ma', d).value, father: $('#mb', d).value })], ['Mix', (d) => doing('mix', { a: $('#ma', d).value, b: $('#mb', d).value, amount: +$('#mk', d).value }), true]]);
  $('#mk').oninput = (e) => e.target.style.setProperty('--b', `${e.target.value * 100}%`);
}

// ---- open and JSON
export function open() {
  const d = dialog('Open a character', `<div class="field"><label for="otext">Describe somebody, or paste JSON</label><textarea class="txt" id="otext" rows="4" placeholder="tall old fisherman, grey beard, yellow raincoat"></textarea></div><p>Or choose a file: characters are small .json files, and every export has one next to it.</p><input type="file" id="ofile" accept=".json,application/json" hidden>`,
    [['Choose a file', (d) => { $('#ofile', d).click(); return false; }], ['Open', async (d) => { const t = $('#otext', d).value.trim(); if (!t) { toast('Write something first, or choose a file.'); return false; } await doing('read', { text: t }); return true; }, true]]);
  $('#ofile', d).onchange = async (e) => { const f = e.target.files[0]; if (f) await run(async () => { const js = JSON.parse(await f.text().catch(() => '{}')); await doing('open', { spec: js.spec && !js.params ? js.spec : js, label: `Open ${f.name}` }); d.close(); }); };
  $('#otext', d).focus();
}
export async function spec() {
  const s = await run(() => act('spec'));
  if (!s) return;
  const text = JSON.stringify(s, null, 1);
  const d = dialog('The character as JSON', `<p>This small text is the whole character. AIs and the command line read and write the same format.</p><textarea class="txt" id="stext" rows="14" spellcheck="false" style="font:12px ui-monospace,Consolas,monospace"></textarea>`,
    [['Copy', async (d) => { const v = $('#stext', d).value; try { await navigator.clipboard.writeText(v); } catch { $('#stext', d).select(); document.execCommand('copy'); } toast('Copied.'); return false; }], ['Use this text', async (d) => { await doing('read', { text: $('#stext', d).value }); }, true]]);
  $('#stext', d).value = text;
}

// ---- film picture
export function film(view) {
  if (!S.blender) toast('Blender was not found, so pictures are quick previews. Install Blender from blender.org for real film pictures.', true);
  const shapes = { portrait: [1000, 1250], square: [1200, 1200], wide: [1600, 900], tall: [900, 1600] };
  const d = dialog('Film picture', `<p>Light is traced the way a camera sees it, with every hair and pore. It takes one to three minutes; you can go on working.</p>
    <div class="field"><div class="l">Camera</div>${chips('cam', [['view', 'As in the view'], ['portrait:20', 'Portrait'], ['face', 'Face'], ['closeup:-12', 'Close-up'], ['eyes', 'Eyes'], ['cheek', 'Skin, macro'], ['full', 'Whole person'], ['hands', 'Hand'], ['feet', 'Shoes']], ['view'])}</div>
    <div class="field"><div class="l">Light</div>${chips('light', S.lights.map((l) => [l.id, l.label]), [S.light])}</div>
    <div class="two"><div class="field"><div class="l">Shape</div>${chips('shape', Object.keys(shapes).map((k) => [k, k[0].toUpperCase() + k.slice(1)]), ['portrait'])}</div><div class="field"><div class="l">Quality</div>${chips('q', [['32', 'Draft'], ['64', 'Good'], ['160', 'Best']], ['64'])}</div></div>
    <div class="field"><div class="l">Tier</div>${chips('tier', S.tiers.map((t) => [String(t.id), `${t.id} ${t.name}`]), [String(S.tier === 2 ? 1 : S.tier)])}</div>`,
  [['Take the picture', async (d) => {
    const cam = got(d, 'cam')[0], v = view.shotForFilm(), big = got(d, 'q')[0] === '160' ? 1.4 : 1;
    await act('picture', { view: cam === 'view' ? { view: 'portrait', ...v } : cam, title: cam === 'view' ? 'film picture' : $(`[data-k="${cam}"]`, d).textContent.toLowerCase(), light: got(d, 'light')[0], size: shapes[got(d, 'shape')[0]].map((x) => Math.round(x * big)), samples: +got(d, 'q')[0], tier: +got(d, 'tier')[0] });
    parts.side.show('made'); parts.side.watch();
  }, true]]);
  for (const n of ['cam', 'light', 'shape', 'q', 'tier']) wire(d, n, false);
}

// ---- animations: a short film of the character with clothes and hair
let clips = null;
export async function moving() {
  clips ||= (await run(() => act('motions')))?.groups;
  if (!clips) return;
  const last = localStorage.getItem('hm-clip') || 'walk', n = clips.reduce((a, g) => a + g[1].length, 0);
  const d = dialog('Watch an animation', `<p>${n} animations fit themselves to every body and go along with an export. Here one is played by this character, dressed, as a short film. It takes about a minute; you can go on working.</p>
    <div class="field"><label for="mclip">Animation</label><input class="txt" id="mfind" type="search" placeholder="Filter: walk, sword, dance" spellcheck="false" aria-label="Filter the animations"><select id="mclip" size="9" style="margin-top:6px"></select></div>
    <div class="field"><label for="msays">Words to speak (the lips follow; without an animation the hands talk along)</label><input class="txt" id="msays" maxlength="300" placeholder="Hello there, good to see you!"></div>
    <div class="two"><div class="field"><div class="l">Camera</div>${chips('cam', [['full', 'Whole person'], ['upper_body', 'Upper body'], ['portrait', 'Portrait'], ['face', 'Face']], ['full'])}</div><div class="field"><div class="l">Seen from</div>${chips('from', [['0', 'Front'], ['30', 'Three quarters'], ['90', 'Side'], ['180', 'Back']], ['30'])}</div></div>
    <div class="field"><div class="l">Tier</div>${chips('tier', S.tiers.filter((t) => t.id > 1).map((t) => [String(t.id), `${t.id} ${t.name}`]), [String(Math.max(S.tier, 2))])}</div>`,
  [['Make the film', async (d) => {
    const clip = $('#mclip', d).value, says = $('#msays', d).value.trim();
    if (!clip && !says) { toast('Choose an animation, or write what to say.', true); return false; }
    if (clip) localStorage.setItem('hm-clip', clip);
    await act('film', { motion: clip === '-' ? '' : clip, says, mood: S.values['expression.mood'] === 'neutral' ? null : S.values['expression.mood'], view: `${got(d, 'cam')[0]}:${got(d, 'from')[0]}`, tier: +got(d, 'tier')[0], light: S.light });
    parts.side.show('made'); parts.side.watch();
  }, true]]);
  const list = $('#mclip', d), fill = () => {
    const w = $('#mfind', d).value.toLowerCase().split(/\s+/).filter(Boolean), keep = list.value || last;
    list.innerHTML = (w.length ? '' : '<option value="-">None, only speak</option>') + clips.map(([g, rows]) => { const r = rows.filter((c) => w.every((x) => `${g} ${c[0]} ${c[1]}`.toLowerCase().includes(x))); return r.length ? `<optgroup label="${esc(g)}">${r.map((c) => `<option value="${esc(c[0])}">${esc(c[1])} (${c[2]} s${c[3] ? ', repeats' : ''})</option>`).join('')}</optgroup>` : ''; }).join('');
    list.value = keep;
    if (!list.value) { const o = list.querySelector('optgroup option'); if (o) list.value = o.value; }
    list.selectedOptions[0]?.scrollIntoView({ block: 'nearest' });
  };
  $('#mfind', d).oninput = fill; fill();
  for (const n of ['cam', 'from', 'tier']) wire(d, n, false);
}

// ---- export
const ENGINES = [['', 'Any (glTF)', ['glb'], [2]], ['unity', 'Unity', ['fbx'], [2, 3, 4]], ['unreal', 'Unreal', ['fbx'], [2, 3, 4]], ['godot', 'Godot', ['glb'], [2, 3, 4]], ['three', 'Web (three.js)', ['glb'], [3]], ['babylon', 'Babylon.js', ['glb'], [3]], ['roblox', 'Roblox', ['fbx'], [4]], ['vrm', 'VRM avatar', ['vrm'], [3]], ['blender', 'Blender', ['blend'], [1]]];
export function exporting() {
  const d = dialog('Export for your game', `<div class="field"><div class="l">Engine: sets bone names, rest pose and formats</div>${chips('engine', ENGINES.map((e) => [e[0], e[1]]), [''])}</div>
    <div class="field"><div class="l">Tiers: one file each, the smaller ones are for distance and phones</div>${chips('tiers', S.tiers.map((t) => [String(t.id), `${t.id} ${t.name}`]), ['2'])}</div>
    <div class="field"><div class="l">Formats</div>${chips('formats', [['glb', 'glb'], ['fbx', 'fbx'], ['vrm', 'vrm'], ['blend', 'blend'], ['abc', 'abc']], ['glb'])}</div>
    <div class="field"><label for="efolder">Folder</label><input class="txt" id="efolder" spellcheck="false" placeholder="${esc(S.home)}\\exports\\${esc(S.name)}"></div>${S.blender ? '' : '<p>Blender was not found: fbx, blend and abc need it. glb and vrm work without.</p>'}<p>A file with the licences of everything that is used is written next to the models.</p>`,
  [['Export', async (d) => {
    const tiers = got(d, 'tiers').map(Number), formats = got(d, 'formats');
    if (!tiers.length || !formats.length) { toast('Choose at least one tier and one format.', true); return false; }
    await act('export', { engine: got(d, 'engine')[0] || null, tiers, formats, folder: $('#efolder', d).value.trim() });
    localStorage.setItem('hm-folder', $('#efolder', d).value.trim());
    parts.side.show('made'); parts.side.watch();
    return true;
  }, true]]);
  $('#efolder', d).value = localStorage.getItem('hm-folder') || '';
  wire(d, 'engine', false, ([k]) => { const e = ENGINES.find((x) => x[0] === k); put(d, 'formats', e[2]); put(d, 'tiers', e[3].map(String)); });
  wire(d, 'tiers', true); wire(d, 'formats', true);
}

// ---- help
export function help(first = false) {
  dialog(first ? 'Welcome' : 'Help', `${first ? '<p>This is your character. Everything about them can be changed, from the bridge of the nose to the laces of the boots.</p>' : ''}
    <table class="keys"><tr><td>Turn, zoom, move</td><td>drag, wheel, right mouse button</td></tr><tr><td>Open the right controls</td><td>click a part of the face, the body or the clothes</td></tr><tr><td>Find anything</td><td><kbd>/</kbd> then type: nose, older, red boots</td></tr><tr><td>Reset a control</td><td>double-click it</td></tr><tr><td>Keep a control when you use Random</td><td>press its lock</td></tr>
    <tr><td>Undo, redo</td><td><kbd>Ctrl Z</kbd> <kbd>Ctrl Y</kbd></td></tr><tr><td>Save, open, export</td><td><kbd>Ctrl S</kbd> <kbd>Ctrl O</kbd> <kbd>Ctrl E</kbd></td></tr><tr><td>Camera</td><td><kbd>1</kbd> to <kbd>9</kbd></td></tr><tr><td>Wireframe, turntable</td><td><kbd>W</kbd> <kbd>T</kbd></td></tr><tr><td>Film picture, animations, random person</td><td><kbd>P</kbd> <kbd>M</kbd> <kbd>R</kbd></td></tr></table>
    <p>The live view shows game quality. &ldquo;Film picture&rdquo; shows tier 1 with every hair and pore. Your work is kept by itself: close the page whenever you like.</p>`, [[first ? 'Start' : 'Close', () => true, true]]);
}

