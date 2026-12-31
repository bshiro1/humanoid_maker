// The village: ground, houses, smithy, inn table, trees, sky and light. Everything is made here from boxes and painted canvases, no file is loaded.
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

let seed = 7;
const rnd = (a = 1, b = 0) => { seed = (seed * 16807) % 2147483647; return b + (a - b) * (seed / 2147483647); };

// ---------------------------------------------------------------- painted materials
// paint(draw) fills a colour and a height canvas; the heights become the relief
function paint(size, draw, relief, more = {}) {
  const make = () => { const c = document.createElement('canvas'); c.width = c.height = size; return c.getContext('2d', { willReadFrequently: true }); };
  const color = make(), height = make();
  draw(color, height, size);
  const h = height.getImageData(0, 0, size, size).data, n = make(), out = n.createImageData(size, size), at = (x, y) => h[(((y + size) % size) * size + (x + size) % size) * 4];
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const dx = (at(x - 1, y) - at(x + 1, y)) / 255 * relief, dy = (at(x, y + 1) - at(x, y - 1)) / 255 * relief, l = 1 / Math.hypot(dx, dy, 1), i = (y * size + x) * 4;
    out.data[i] = (dx * l * .5 + .5) * 255; out.data[i + 1] = (dy * l * .5 + .5) * 255; out.data[i + 2] = (l * .5 + .5) * 255; out.data[i + 3] = 255;
  }
  n.putImageData(out, 0, 0);
  const tex = (c, srgb) => { const t = new THREE.CanvasTexture(c.canvas); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8; if (srgb) t.colorSpace = THREE.SRGBColorSpace; return t; };
  return new THREE.MeshStandardMaterial({ map: tex(color, true), normalMap: tex(n), roughness: .9, ...more });
}
const grain = (c, h, s, amount, r, g, b) => { // fine noise over everything
  const p = c.getImageData(0, 0, s, s), q = h.getImageData(0, 0, s, s);
  for (let i = 0; i < p.data.length; i += 4) { const v = (rnd() - .5) * amount; p.data[i] += v * r; p.data[i + 1] += v * g; p.data[i + 2] += v * b; q.data[i] += v * .4; }
  c.putImageData(p, 0, 0); h.putImageData(q, 0, 0);
};
const blots = (c, s, n, color, r0, r1) => { for (let i = 0; i < n; i++) { const x = rnd(s), y = rnd(s), r = rnd(r1, r0); for (const [ox, oy] of [[0, 0], [s, 0], [-s, 0], [0, s], [0, -s]]) { const g = c.createRadialGradient(x + ox, y + oy, 0, x + ox, y + oy, r); g.addColorStop(0, color); g.addColorStop(1, 'transparent'); c.fillStyle = g; c.fillRect(x + ox - r, y + oy - r, 2 * r, 2 * r); } } };

const glow = (m, k) => { m.emissive.set(0xffffff); m.emissiveMap = m.map; m.emissiveIntensity = k; m.color.set(0x000000); return m; };

function materials() {
  const boards = (base, dark, n, across) => (c, h, s) => {
    c.fillStyle = base; c.fillRect(0, 0, s, s); h.fillStyle = '#999'; h.fillRect(0, 0, s, s);
    for (let i = 0; i < n; i++) {
      const a = i * s / n, w = s / n; c.globalAlpha = rnd(.35); c.fillStyle = dark; across ? c.fillRect(0, a, s, w) : c.fillRect(a, 0, w, s); c.globalAlpha = 1;
      for (let k = 0; k < 26; k++) { const x = a + rnd(w); c.strokeStyle = `rgba(20,10,4,${rnd(.22)})`; h.strokeStyle = `rgba(40,40,40,${rnd(.4)})`; c.lineWidth = h.lineWidth = rnd(2.2, .4); for (const q of [c, h]) { q.beginPath(); across ? (q.moveTo(0, x), q.bezierCurveTo(s * .3, x + rnd(4, -4), s * .7, x + rnd(4, -4), s, x)) : (q.moveTo(x, 0), q.bezierCurveTo(x + rnd(4, -4), s * .3, x + rnd(4, -4), s * .7, x, s)); q.stroke(); } }
      c.fillStyle = '#120a05'; h.fillStyle = '#000'; for (const q of [c, h]) across ? q.fillRect(0, a, s, 2.5) : q.fillRect(a, 0, 2.5, s);
    }
    grain(c, h, s, 26, 1, .9, .8);
  };
  return {
    cobble: paint(1024, (c, h, s) => {
      c.fillStyle = '#4b4238'; c.fillRect(0, 0, s, s); h.fillStyle = '#151515'; h.fillRect(0, 0, s, s);
      const rows = 13, d = s / rows;
      for (let j = 0; j < rows; j++) for (let i = 0; i < rows; i++) {
        const x = (i + .5 + (j % 2) * .5) * d + rnd(5, -5), y = (j + .5) * d + rnd(5, -5), w = d * rnd(.49, .41), e = d * rnd(.47, .38), t = rnd(.5, -.5), v = rnd(150, 96) | 0;
        for (const ox of [0, -s]) for (const oy of [0, s, -s]) {
          c.fillStyle = `rgb(${v + 8},${v},${v - 13})`; c.beginPath(); c.ellipse(x + ox, y + oy, w, e, t, 0, 7); c.fill();
          const g = h.createRadialGradient(x + ox, y + oy, 0, x + ox, y + oy, w); g.addColorStop(0, '#fff'); g.addColorStop(.62, '#d5d5d5'); g.addColorStop(1, '#333'); h.fillStyle = g; h.beginPath(); h.ellipse(x + ox, y + oy, w, e, t, 0, 7); h.fill();
        }
      }
      blots(c, s, 60, 'rgba(50,44,30,.35)', 20, 120); blots(c, s, 30, 'rgba(70,82,40,.28)', 12, 60); grain(c, h, s, 34, 1, 1, .95);
    }, 5, { roughness: .82 }),
    grass: paint(1024, (c, h, s) => {
      c.fillStyle = '#4c5a2a'; c.fillRect(0, 0, s, s); h.fillStyle = '#555'; h.fillRect(0, 0, s, s);
      blots(c, s, 90, 'rgba(98,104,46,.45)', 30, 150); blots(c, s, 60, 'rgba(38,50,22,.5)', 20, 110); blots(c, s, 16, 'rgba(110,88,58,.5)', 14, 60);
      for (let i = 0; i < 15000; i++) { const x = rnd(s), y = rnd(s), a = rnd(6.3), l = rnd(13, 5), v = rnd(1); c.strokeStyle = `rgba(${70 + v * 70},${88 + v * 62},${34 + v * 26},.5)`; h.strokeStyle = `rgba(${v * 255},${v * 255},${v * 255},.5)`; for (const q of [c, h]) { q.beginPath(); q.moveTo(x, y); q.lineTo(x + Math.cos(a) * l, y + Math.sin(a) * l); q.stroke(); } }
    }, 2.2, { roughness: 1 }),
    plaster: paint(512, (c, h, s) => { c.fillStyle = '#cbbd9f'; c.fillRect(0, 0, s, s); h.fillStyle = '#888'; h.fillRect(0, 0, s, s); blots(c, s, 40, 'rgba(120,96,62,.2)', 20, 120); blots(h, s, 160, 'rgba(255,255,255,.18)', 6, 34); blots(h, s, 160, 'rgba(0,0,0,.18)', 6, 34); grain(c, h, s, 20, 1, 1, .9); }, 2.4),
    beam: paint(512, boards('#4a3322', '#1d120a', 3, false), 2.6), plank: paint(512, boards('#7c5a39', '#3a2616', 6, true), 2.4),
    roof: paint(512, (c, h, s) => {
      c.fillStyle = '#5c3527'; c.fillRect(0, 0, s, s); const n = 8, w = s / n;
      for (let j = 0; j <= n; j++) for (let i = -1; i <= n; i++) { const x = (i + (j % 2) * .5) * w, y = j * w - w * .5, v = rnd(1); const g = h.createLinearGradient(0, y, 0, y + w * 1.2); g.addColorStop(0, '#333'); g.addColorStop(1, '#fff'); c.fillStyle = `rgb(${100 + v * 52},${56 + v * 30},${42 + v * 20})`; h.fillStyle = g; for (const q of [c, h]) { q.beginPath(); q.moveTo(x + 1, y); q.lineTo(x + w - 1, y); q.lineTo(x + w - 1, y + w * .7); q.quadraticCurveTo(x + w / 2, y + w * 1.25, x + 1, y + w * .7); q.fill(); } c.strokeStyle = 'rgba(25,10,6,.7)'; c.lineWidth = 2; c.stroke(); }
      blots(c, s, 24, 'rgba(74,84,46,.35)', 12, 60); grain(c, h, s, 26, 1, .9, .85);
    }, 4),
    stone: paint(512, (c, h, s) => {
      c.fillStyle = '#5d564b'; c.fillRect(0, 0, s, s); h.fillStyle = '#222'; h.fillRect(0, 0, s, s); const n = 6, e = s / n;
      for (let j = 0; j < n; j++) { let x = -rnd(60); while (x < s) { const w = rnd(120, 60), v = rnd(150, 105) | 0; c.fillStyle = `rgb(${v},${v - 6},${v - 18})`; h.fillStyle = `rgb(${v + 80},${v + 80},${v + 80})`; for (const q of [c, h]) { q.beginPath(); q.roundRect(x + 3, j * e + 3, w - 6, e - 6, 11); q.fill(); } x += w; } }
      blots(c, s, 30, 'rgba(52,56,34,.3)', 14, 70); grain(c, h, s, 44, 1, 1, .95);
    }, 4),
    straw: paint(256, (c, h, s) => { c.fillStyle = '#a5843f'; c.fillRect(0, 0, s, s); for (let i = 0; i < 2600; i++) { const x = rnd(s), y = rnd(s), l = rnd(30, 10), a = rnd(.7, -.7), v = rnd(1); c.strokeStyle = `rgba(${140 + v * 90},${108 + v * 76},${48 + v * 50},.7)`; h.strokeStyle = `rgba(${v * 255},${v * 255},${v * 255},.6)`; for (const q of [c, h]) { q.beginPath(); q.moveTo(x, y); q.lineTo(x + Math.cos(a) * l, y + Math.sin(a) * l); q.stroke(); } } }, 3),
    cloth: paint(256, (c, h, s) => { for (let i = 0; i < 8; i++) { c.fillStyle = i % 2 ? '#d9cfb8' : '#8d2f28'; c.fillRect(i * s / 8, 0, s / 8, s); } h.fillStyle = '#888'; h.fillRect(0, 0, s, s); grain(c, h, s, 24, 1, 1, 1); }, 1, { side: THREE.DoubleSide }),
    iron: new THREE.MeshStandardMaterial({ color: 0x3b3d42, metalness: .9, roughness: .42 }), brass: new THREE.MeshStandardMaterial({ color: 0xb08a45, metalness: 1, roughness: .3 }), steel: new THREE.MeshStandardMaterial({ color: 0xc3c9d2, metalness: 1, roughness: .2 }),
    leather: new THREE.MeshStandardMaterial({ color: 0x3a2114, roughness: .7 }), water: new THREE.MeshStandardMaterial({ color: 0x15242a, roughness: .04, metalness: .1 }),
    window: new THREE.MeshStandardMaterial({ color: 0x2a1d10, emissive: 0xffa640, emissiveIntensity: 1.5, roughness: .2 }), coal: glow(paint(256, (c, h, s) => { c.fillStyle = '#ff6a1c'; c.fillRect(0, 0, s, s); h.fillStyle = '#000'; h.fillRect(0, 0, s, s); for (let i = 0; i < 330; i++) { const x = rnd(s), y = rnd(s), r = rnd(17, 7), v = rnd(30, 8) | 0; c.fillStyle = `rgb(${v * 2.2 | 0},${v},${v * .8 | 0})`; h.fillStyle = `rgb(${v * 8},${v * 8},${v * 8})`; for (const q of [c, h]) { q.beginPath(); q.ellipse(x, y, r, r * rnd(.95, .6), rnd(3), 0, 7); q.fill(); } } }, 4), 2.2), hot: new THREE.MeshStandardMaterial({ color: 0x20100a, emissive: 0xff5a18, emissiveIntensity: 1.7 }),
  };
}

// ---------------------------------------------------------------- building with boxes: one mesh for each material
export function buildVillage(scene, renderer) {
  const M = materials(), piles = {}, walls = [];     // walls: {x, z, r} or {x, z, w, d, turn}: where nobody can walk
  const put = (mat, g, x, y, z, ry = 0, rx = 0, rz = 0) => { g.applyMatrix4(new THREE.Matrix4().compose(new THREE.Vector3(x, y, z), new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz, 'YXZ')), new THREE.Vector3(1, 1, 1))); (piles[mat] ??= []).push(g.index ? g.toNonIndexed() : g); };
  const box = (mat, w, h, d, x, y, z, ry = 0, rx = 0, rz = 0, tile = 1) => {
    const g = new THREE.BoxGeometry(w, h, d), uv = g.attributes.uv, dims = [[d, h], [d, h], [w, d], [w, d], [w, h], [w, h]], o = rnd(1);
    for (let i = 0; i < uv.count; i++) { const [a, b] = dims[i >> 2]; uv.setXY(i, uv.getX(i) * a * tile + o, uv.getY(i) * b * tile + o); }
    put(mat, g, x, y, z, ry, rx, rz);
  };
  const tube = (mat, r0, r1, h, x, y, z, n = 14, ry = 0, rx = 0, rz = 0, open = false) => { const g = new THREE.CylinderGeometry(r0, r1, h, n, 1, open), uv = g.attributes.uv; for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * r1 * 6, uv.getY(i) * h); put(mat, g, x, y, z, ry, rx, rz); };
  const local = (x, z, turn) => (lx, lz) => [x + lx * Math.cos(turn) + lz * Math.sin(turn), z - lx * Math.sin(turn) + lz * Math.cos(turn)];

  // ground
  const land = new THREE.PlaneGeometry(160, 160, 80, 80).rotateX(-Math.PI / 2), p = land.attributes.position, uv = land.attributes.uv;
  for (let i = 0; i < p.count; i++) { const x = p.getX(i), z = p.getZ(i), r = Math.hypot(x, z); p.setY(i, -.03 + Math.max(0, r - 24) ** 1.35 * .06 * (1 + .6 * Math.sin(x * .13) * Math.cos(z * .11))); uv.setXY(i, x / 4.2, z / 4.2); }
  land.computeVertexNormals(); const ground = new THREE.Mesh(land, M.grass); ground.receiveShadow = true; scene.add(ground);
  const square = new THREE.CircleGeometry(11.5, 72).rotateX(-Math.PI / 2), sp = square.attributes.position, su = square.attributes.uv;
  for (let i = 1; i < sp.count; i++) { const k = 1 + .06 * Math.sin(i * 1.7) + .04 * Math.sin(i * 5.1); if (i < sp.count - 1) sp.setXYZ(i, sp.getX(i) * k, 0, sp.getZ(i) * k); } sp.setXYZ(sp.count - 1, sp.getX(1), 0, sp.getZ(1));
  for (let i = 0; i < sp.count; i++) su.setXY(i, sp.getX(i) / 2.6, sp.getZ(i) / 2.6);
  const paving = new THREE.Mesh(square, M.cobble); paving.receiveShadow = true; scene.add(paving);
  for (let i = 0; i < 40; i++) { const a = i / 40 * 6.283 + rnd(.05), r = 11.5 + rnd(.4, -.2); box('stone', rnd(1, .5), rnd(.16, .06), .34, Math.cos(a) * r, .03, Math.sin(a) * r, -a + 1.57 + rnd(.2, -.2)); }

  function house(x, z, turn, w, d, h, floor2) {
    const at = local(x, z, turn), B = (mat, sx, sy, sz, lx, y, lz, rx = 0, rz = 0, ry = 0) => { const [a, b] = at(lx, lz); box(mat, sx, sy, sz, a, y, b, turn + ry, rx, rz, mat === 'plaster' ? .4 : mat === 'stone' ? .8 : 1); };
    B('stone', w + .12, .6, d + .12, 0, .3, 0); B('plaster', w, h - .6, d, 0, .6 + (h - .6) / 2, 0);
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) B('beam', .22, h - .55, .22, sx * (w / 2 - .06), .6 + (h - .6) / 2, sz * (d / 2 - .06));
    for (const y of floor2 ? [.68, h * .52, h - .1] : [.68, h - .1]) for (const s of [-1, 1]) { B('beam', w + .1, .2, .12, 0, y, s * (d / 2 + .01)); B('beam', .12, .2, d + .1, s * (w / 2 + .01), y, 0); }
    for (let i = 1; i < Math.round(w / 1.5); i++) for (const s of [-1, 1]) B('beam', .16, h - .7, .08, -w / 2 + i * w / Math.round(w / 1.5), .6 + (h - .6) / 2, s * (d / 2 + .02));
    for (const s of [-1, 1]) B('beam', .14, h * .56, .07, s * (w / 2 - .75), h * .3 + .62, d / 2 + .02, 0, s * .52);
    const rise = d * .52, slope = Math.atan2(rise, d / 2 + .45), len = Math.hypot(rise, d / 2 + .45) + .1;
    for (const s of [-1, 1]) { const g = new THREE.BoxGeometry(w + .9, .13, len), u = g.attributes.uv; for (let i = 0; i < u.count; i++) u.setXY(i, u.getX(i) * (w + .9) * .55, u.getY(i) * len * .55); const [a, b] = at(0, s * (d / 4 + .19)); put('roof', g, a, h + rise / 2 - .08, b, turn, s * slope); }
    for (const s of [-1, 1]) { const g = new THREE.BufferGeometry(), v = [-d / 2, 0, d / 2, 0, 0, rise]; g.setAttribute('position', new THREE.Float32BufferAttribute(s > 0 ? [0, v[1], -v[0], 0, v[3], -v[2], 0, v[5], 0] : [0, v[1], v[0], 0, v[3], v[2], 0, v[5], 0], 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, d * .4, 0, d * .2, rise * .4], 2)); g.computeVertexNormals(); const [a, b] = at(s * w / 2, 0); put('plaster', g, a, h, b, turn); B('beam', .1, rise * .9, .16, s * (w / 2 + .02), h + rise * .45, 0); B('beam', .12, .18, d * .52, s * (w / 2 + .02), h + rise * .45, 0); }
    B('stone', .7, rise + 1.1, .7, w * .28, h + rise * .62 + .2, -d * .12);
    const pane = (lx, y, s) => { B('beam', .98, 1.12, .08, lx, y, s * (d / 2 + .03)); B('window', .78, .92, .1, lx, y, s * (d / 2 + .04)); B('beam', .05, .92, .13, lx, y, s * (d / 2 + .04)); B('beam', .78, .05, .13, lx, y, s * (d / 2 + .04)); for (const k of [-1, 1]) B('plank', .42, 1.06, .05, lx + k * .74, y, s * (d / 2 + .06), 0, 0, k * s * -.16); };
    for (const s of [-1, 1]) { pane(-w * .3, 1.75, s); pane(w * .3, 1.75, s); if (floor2) for (const k of [-.3, 0, .3]) pane(w * k, h * .52 + 1.05, s); }
    B('beam', 1.22, 2.22, .1, 0, 1.13, d / 2 + .04); B('plank', 1.02, 2.06, .12, 0, 1.06, d / 2 + .06); B('iron', .06, .06, .1, .36, 1.05, d / 2 + .15); B('stone', 1.6, .16, .6, 0, .08, d / 2 + .34);
    walls.push({ x, z, w: w / 2 + .35, d: d / 2 + .35, turn });
  }
  house(-1.5, -16.2, 0, 8.4, 5.6, 5.4, true); house(-12.6, -11.4, .72, 6.4, 5, 3.1); house(10.4, -13.2, -.62, 6.8, 5.2, 3.2); house(-17, 1.4, 1.5, 7, 5.2, 5.2, true); house(17.2, -2.4, -1.45, 6.6, 5, 3.2); house(-13, 13.4, 2.4, 6.4, 5, 3.1); house(13.6, 13, -2.4, 7, 5.2, 5.2, true); house(1.5, 19.5, 3.1, 7.4, 5.2, 3.3);

  // smithy: roof on posts, hearth, anvil, trough
  const S = local(-7.4, -4.4, .72), sm = (mat, sx, sy, sz, lx, y, lz, rx = 0, rz = 0) => { const [a, b] = S(lx, lz); box(mat, sx, sy, sz, a, y, b, .72, rx, rz); };
  for (const [a, b] of [[-1.9, -1.4], [1.9, -1.4], [-1.9, 1.5], [1.9, 1.5]]) { sm('beam', .18, 2.7, .18, a, 1.35, b); const [x, z] = S(a, b); walls.push({ x, z, r: .22 }); }
  sm('beam', 4.2, .18, .18, 0, 2.66, 1.5); sm('beam', 4.2, .18, .18, 0, 2.66, -1.4); sm('roof', 4.9, .12, 3.9, 0, 2.95, .02, .16); sm('stone', 1.7, .95, 1.05, -.75, .47, -1.05); sm('coal', 1.15, .1, .6, -.75, .96, -1); sm('stone', 1.7, 2.2, .3, -.75, 2.02, -1.5); sm('stone', .3, .5, .85, -1.45, 1.2, -1.05); sm('stone', .3, .5, .85, -.05, 1.2, -1.05);
  sm('plank', .9, .5, .45, 1.2, .25, -1.05); sm('water', .8, .02, .36, 1.2, .44, -1.05);
  { const [x, z] = S(-.75, -1.05); walls.push({ x, z, w: .95, d: .62, turn: .72 }); const [a, b] = S(1.2, -1.05); walls.push({ x: a, z: b, r: .5 }); }
  const [ax, az] = S(0, .55); tube('beam', .24, .28, .5, ax, .25, az, 12); // block and anvil
  { const A = (mat, sx, sy, sz, lx, y) => { const [x, z] = S(lx, .55); box(mat, sx, sy, sz, x, y, z, .72); }; A('iron', .34, .09, .2, 0, .545); A('iron', .2, .12, .13, 0, .64); A('iron', .5, .12, .17, 0, .755); const [x, z] = S(.35, .55); tube('iron', .02, .075, .26, x, .77, z, 10, .72, 0, -Math.PI / 2); A('hot', .22, .025, .035, -.08, .828); }
  walls.push({ x: ax, z: az, r: .36 });

  // inn: table with benches; stall with cloth; well; crates, barrels, hay
  const bench = (x, z, turn, y = .44) => { const at = local(x, z, turn); for (const s of [-.75, .75]) { const [a, b] = at(s, 0); box('beam', .08, y - .05, .3, a, (y - .05) / 2, b, turn); } box('plank', 1.9, .055, .38, x, y - .027, z, turn, 0, 0, 1.2); };
  box('plank', 2, .07, .85, 5.2, .74, -5.4, .3, 0, 0, 1.2); for (const [a, b] of [[-.85, -.3], [.85, -.3], [-.85, .3], [.85, .3]]) { const [x, z] = local(5.2, -5.4, .3)(a, b); box('beam', .09, .72, .09, x, .36, z, .3); }
  walls.push({ x: 5.2, z: -5.4, w: 1.1, d: .5, turn: .3 });
  for (const [a, b] of [[-.5, .1], [.35, -.15], [.6, .2]]) { const [x, z] = local(5.2, -5.4, .3)(a, b); tube('plank', .045, .04, .13, x, .84, z, 12); tube('brass', .048, .048, .015, x, .87, z, 12); }
  const seats = {}; const seat = (name, x, z, turn, y = .44) => { bench(x, z, turn, y); seats[name] = { x, z, turn, y }; walls.push({ x, z, w: .95, d: .2, turn, seat: name }); };
  { const [x, z] = local(5.2, -5.4, .3)(0, .92); seat('inn', x, z, .3); const [a, b] = local(5.2, -5.4, .3)(0, -.92); bench(a, b, .3); walls.push({ x: a, z: b, w: .95, d: .2, turn: .3 }); }
  seat('oak', 6.6, 4.6, -2.2, .42);
  { const T = local(-6.2, 5.6, 2.2), t = (mat, sx, sy, sz, lx, y, lz, rx = 0) => { const [a, b] = T(lx, lz); box(mat, sx, sy, sz, a, y, b, 2.2, rx); }; for (const a of [-1.2, 1.2]) { t('beam', .1, 2.3, .1, a, 1.15, .6); t('beam', .1, 2, .1, a, 1, -.6); } t('plank', 2.6, .08, .9, 0, .86, 0); t('cloth', 2.8, .03, 1.7, 0, 2.22, 0, .18); t('cloth', 2.8, .28, .02, 0, 1.95, .84); for (let i = 0; i < 4; i++) { t('plank', .5, .16, .6, -.93 + i * .62, .98, 0, .15); } walls.push({ x: -6.2, z: 5.6, w: 1.4, d: .55, turn: 2.2 });
    const colors = [0xa32b1c, 0xc98b24, 0x6d8c2c, 0x7a3f63]; for (let i = 0; i < 4; i++) for (let k = 0; k < 14; k++) { const [a, b] = T(-.93 + i * .62 + rnd(.19, -.19), rnd(.23, -.23)); const g = new THREE.IcosahedronGeometry(.05, 1), c = new THREE.Color(colors[i]).offsetHSL(rnd(.02, -.02), 0, rnd(.05, -.05)), col = new Float32Array(g.attributes.position.count * 3); for (let v = 0; v < col.length; v += 3) c.toArray(col, v); g.setAttribute('color', new THREE.BufferAttribute(col, 3)); put('fruit', g, a, 1.08 + rnd(.05), b); } }
  M.fruit = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .45 });
  tube('stone', .85, .95, .85, .6, .42, .4, 26); tube('water', .66, .66, .02, .6, .62, .4, 24); tube('stone', .98, .98, .12, .6, .88, .4, 26); for (const s of [-1, 1]) box('beam', .12, 2.1, .12, .6 + s * .84, 1.3, .4); box('beam', 1.9, .1, .1, .6, 1.95, .4); for (const s of [-1, 1]) box('roof', 2.2, .06, .95, .6, 2.42, .4 + s * .38, 0, s * .62); tube('straw', .012, .012, .8, .6, 1.5, .4, 6); tube('plank', .13, .11, .22, .6, 1.05, .4, 12, 0, 0, 0);
  walls.push({ x: .6, z: .4, r: 1.05 });
  const barrel = (x, z, y = 0) => { tube('plank', .27, .31, .4, x, y + .6, z, 16); tube('plank', .31, .27, .4, x, y + .2, z, 16); for (const k of [.12, .4, .68]) tube('iron', .316 - Math.abs(k - .4) * .1, .316 - Math.abs(k - .4) * .1, .04, x, y + k, z, 16, 0, 0, 0, true); walls.push({ x, z, r: .4 }); };
  barrel(2.4, -12.6); barrel(3.1, -12.3); barrel(-4.2, -7.4); barrel(8.4, -7.6); barrel(-8.4, 6.6);
  const crate = (x, z, s, turn, y = 0) => { box('plank', s, s, s, x, y + s / 2, z, turn, 0, 0, 1.4); for (const a of [-1, 1]) for (const b of [-1, 1]) { const [X, Z] = local(x, z, turn)(a * s * .47, b * s * .47); box('beam', .07, s + .03, .07, X, y + s / 2, Z, turn); } if (!y) walls.push({ x, z, r: s * .72 }); };
  crate(9.2, -6.4, .7, .4); crate(9.9, -5.5, .55, 1); crate(9.25, -6.35, .45, .9, .7); crate(-8.9, 4.4, .6, .2);
  for (const [x, z, t] of [[-10.4, -1.4, .3], [-10.1, -.2, 1.2], [11.2, 5.4, .8]]) { tube('straw', .5, .5, .9, x, .5, z, 20, t, 0, Math.PI / 2); walls.push({ x, z, r: .72 }); }
  for (const [x, z] of [[3.6, 3.2], [-3.8, -8.4], [-3.6, 8.2], [8.6, -.6]]) { box('beam', .11, 2.7, .11, x, 1.35, z); box('beam', .5, .07, .07, x + .22, 2.6, z); box('iron', .2, .03, .2, x + .42, 2.52, z); box('window', .13, .22, .13, x + .42, 2.38, z); box('iron', .18, .03, .18, x + .42, 2.25, z); walls.push({ x, z, r: .2 }); }
  for (let i = 0; i < 30; i++) { const a = 2.3 + i * .095; if (i > 13 && i < 17) continue; const r = 23, x = Math.cos(a) * r, z = Math.sin(a) * r; box('beam', .12, 1.1, .12, x, .5, z, -a); for (const y of [.45, .85]) box('plank', .05, .12, 2.25, x, y, z, -a); }

  for (const k in piles) { const plain = piles[k].map(g => { for (const n of Object.keys(g.attributes)) if (!['position', 'normal', 'uv', k === 'fruit' ? 'color' : ''].includes(n)) g.deleteAttribute(n); return g; }), m = new THREE.Mesh(mergeGeometries(plain), M[k]); m.castShadow = !['water', 'coal', 'hot'].includes(k); m.receiveShadow = true; m.name = k; scene.add(m); }

  // trees: cards of leaves around a trunk, all trees in two draw calls
  const lc = document.createElement('canvas'); lc.width = lc.height = 256; { const c = lc.getContext('2d'); for (let i = 0; i < 170; i++) { const a = rnd(6.3), r = Math.sqrt(rnd()) * 100, x = 128 + Math.cos(a) * r, y = 128 + Math.sin(a) * r, v = rnd(1); c.save(); c.translate(x, y); c.rotate(rnd(6.3)); c.fillStyle = `rgb(${72 + v * 66},${92 + v * 60},${28 + v * 26})`; c.beginPath(); c.ellipse(0, 0, rnd(17, 10), rnd(7, 4), 0, 0, 7); c.fill(); c.restore(); } }
  const leafMap = new THREE.CanvasTexture(lc); leafMap.colorSpace = THREE.SRGBColorSpace; leafMap.anisotropy = 4;
  const leaves = [], q = new THREE.Vector3(); for (let i = 0; i < 230; i++) { const g = new THREE.PlaneGeometry(1.15, 1.15); q.set(rnd(1, -1), rnd(1, -.55), rnd(1, -1)).normalize().multiplyScalar(rnd(1, .62)); const c = new THREE.Vector3(q.x * 1.9, 4 + q.y * 1.75, q.z * 1.9); g.applyMatrix4(new THREE.Matrix4().compose(c, new THREE.Quaternion().setFromEuler(new THREE.Euler(rnd(6), rnd(6), rnd(6))), new THREE.Vector3(1, 1, 1))); const n = g.attributes.normal, l = new THREE.Vector3(q.x, q.y + .35, q.z).normalize(); for (let v = 0; v < 4; v++) n.setXYZ(v, l.x, l.y, l.z); leaves.push(g); }
  const crown = mergeGeometries(leaves), trunk = mergeGeometries([new THREE.CylinderGeometry(.12, .26, 3.6, 9).translate(0, 1.7, 0), new THREE.CylinderGeometry(.05, .1, 1.9, 6).rotateZ(.7).translate(-.6, 3.4, 0), new THREE.CylinderGeometry(.05, .1, 1.9, 6).rotateX(.7).translate(0, 3.5, .6)]);
  const spots = [[7.6, 5.7, 1.15]]; for (let i = 0; i < 46; i++) { const a = rnd(6.283), r = rnd(44, 25.5); spots.push([Math.cos(a) * r, Math.sin(a) * r, rnd(1.7, .95)]); } spots.push([-10.8, 6.8, 1.05], [11.2, .9, 1], [6.4, -13.6, 1.1], [-7.4, -13.4, 1.2]);
  const leafMat = new THREE.MeshStandardMaterial({ map: leafMap, alphaTest: .45, side: THREE.DoubleSide, roughness: .8, alphaToCoverage: true });
  leafMat.onBeforeCompile = s => { s.fragmentShader = s.fragmentShader.replace('#include <normal_fragment_begin>', '#include <normal_fragment_begin>\n normal = normalize( vNormal );'); };
  const crowns = new THREE.InstancedMesh(crown, leafMat, spots.length), trunks = new THREE.InstancedMesh(trunk, M.beam, spots.length), m4 = new THREE.Matrix4();
  spots.forEach(([x, z, s], i) => { const r = Math.hypot(x, z), y = Math.max(0, r - 24) ** 1.35 * .06 - .1; m4.compose(new THREE.Vector3(x, y, z), new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), rnd(6.3)), new THREE.Vector3(s, s * rnd(1.15, .9), s)); crowns.setMatrixAt(i, m4); trunks.setMatrixAt(i, m4); crowns.setColorAt(i, new THREE.Color().setHSL(rnd(.24, .14), .28, rnd(.92, .66))); if (r < 24) walls.push({ x, z, r: .34 * s }); });
  crowns.castShadow = trunks.castShadow = crowns.receiveShadow = trunks.receiveShadow = true; scene.add(crowns, trunks);

  // tufts of grass around the square
  const tc = document.createElement('canvas'); tc.width = 128; tc.height = 64; { const c = tc.getContext('2d'); for (let i = 0; i < 46; i++) { const x = rnd(118, 10), v = rnd(1); c.strokeStyle = `rgb(${84 + v * 60},${100 + v * 56},${40 + v * 24})`; c.lineWidth = rnd(3, 1.4); c.beginPath(); c.moveTo(x, 64); c.quadraticCurveTo(x + rnd(6, -6), 34, x + rnd(16, -16), rnd(30, 3)); c.stroke(); } }
  const tuftMap = new THREE.CanvasTexture(tc); tuftMap.colorSpace = THREE.SRGBColorSpace; const tg = mergeGeometries([0, 1.05, 2.1].map(a => new THREE.PlaneGeometry(.55, .26).translate(0, .12, 0).rotateY(a))); { const n = tg.attributes.normal; for (let i = 0; i < n.count; i++) n.setXYZ(i, 0, 1, 0); }
  const tufts = new THREE.InstancedMesh(tg, new THREE.MeshStandardMaterial({ map: tuftMap, alphaTest: .4, side: THREE.DoubleSide, roughness: 1 }), 2400);
  for (let i = 0; i < 2400; i++) { const a = rnd(6.283), r = 11.7 + rnd(1) ** 1.6 * 17, s = rnd(1.5, .6), y = Math.max(0, r - 24) ** 1.35 * .06 - .03; m4.compose(new THREE.Vector3(Math.cos(a) * r, y, Math.sin(a) * r), new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), rnd(3)), new THREE.Vector3(s, s, s)); tufts.setMatrixAt(i, m4); }
  tufts.receiveShadow = true; scene.add(tufts);

  // sky and light of a late afternoon
  const sun = new THREE.Vector3(-.55, .5, .66).normalize(), sky = new THREE.Mesh(new THREE.SphereGeometry(120, 32, 20), new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false, uniforms: { sun: { value: sun } },
    vertexShader: 'varying vec3 d; void main(){ d = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }',
    fragmentShader: `varying vec3 d; uniform vec3 sun;
float h(vec2 p){ return fract(sin(dot(p, vec2(12.99, 78.23))) * 43758.5); } float n(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.-2.*f); return mix(mix(h(i), h(i+vec2(1,0)), f.x), mix(h(i+vec2(0,1)), h(i+vec2(1,1)), f.x), f.y); }
void main(){ vec3 v = normalize(d); float up = max(v.y, 0.), s = max(dot(v, sun), 0.); vec3 c = mix(vec3(.98,.90,.78), vec3(.24,.44,.80), pow(up, .45)); vec2 p = v.xz / (up + .12) * 1.5; float f = n(p)*.5 + n(p*2.1)*.27 + n(p*4.3)*.15 + n(p*8.7)*.08;
c = mix(c, vec3(1.15,.98,.82), smoothstep(.5,.78,f) * smoothstep(.02,.2,up) * .8); c += vec3(1.,.72,.4) * (pow(s, 8.) * .28 + pow(s, 900.) * 14.); if (v.y < 0.) c = mix(c, vec3(.16,.15,.10), smoothstep(0., -.1, v.y)); gl_FragColor = vec4(c, 1.);
#include <colorspace_fragment>
}` }));
  sky.material.toneMapped = false; const skyScene = new THREE.Scene(); skyScene.add(sky.clone());
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(skyScene, .02, .1, 200).texture; scene.environmentIntensity = .85; scene.add(sky); scene.fog = new THREE.Fog(0xd6cbb6, 26, 125);
  const light = new THREE.DirectionalLight(0xffe9cc, 3.6); light.castShadow = true; light.shadow.mapSize.set(2048, 2048); Object.assign(light.shadow.camera, { left: -13, right: 13, top: 13, bottom: -13, near: 1, far: 70 }); light.shadow.bias = -.0004; light.shadow.normalBias = .03; light.shadow.radius = 3; scene.add(light, light.target);
  const [fx, fz] = S(-.75, -.6), fire = new THREE.PointLight(0xff8038, 3, 5, 2); fire.position.set(fx, 1.35, fz); scene.add(fire);
  return { M, walls, seats, sun, light, fire, sky, anvil: { x: ax, z: az, turn: .72 }, stall: { x: -6.2, z: 5.6, turn: 2.2 },
    follow(point, reach = 13) { const c = light.shadow.camera; if (Math.abs(c.right - reach) > .01) { Object.assign(c, { left: -reach, right: reach, top: reach, bottom: -reach }); c.updateProjectionMatrix(); light.shadow.normalBias = reach * .0023; } const step = reach / 256, x = Math.round(point.x / step) * step, z = Math.round(point.z / step) * step; light.target.position.set(x, 0, z); light.position.set(x, 0, z).addScaledVector(sun, 34); sky.position.set(point.x, 0, point.z); } };
}

// ---------------------------------------------------------------- things for the hands. In a hand +y runs along the handle toward the thumb, +z is where the thing strikes
export function makeSword(M) {
  const g = new THREE.Group(), shape = new THREE.Shape([[-.026, 0], [-.021, .56], [0, .67], [.021, .56], [.026, 0]].map(p => new THREE.Vector2(...p))), add = (geo, m, y, rx = 0, rz = 0) => { const o = new THREE.Mesh(geo, m); o.position.y = y; o.rotation.set(rx, 0, rz); o.castShadow = true; g.add(o); };
  const blade = new THREE.ExtrudeGeometry(shape, { depth: .001, bevelEnabled: true, bevelThickness: .0035, bevelSize: .006, bevelSegments: 1 }).translate(0, 0, -.0005).rotateY(Math.PI / 2);
  add(blade, M.steel, .075); add(new THREE.BoxGeometry(.028, .024, .19), M.brass, .068); add(new THREE.CylinderGeometry(.0135, .0145, .15, 10), M.leather, -.02); add(new THREE.SphereGeometry(.024, 12, 8), M.brass, -.11);
  return g;
}
export function makeHammer(M) {
  const g = new THREE.Group(), add = (geo, m, y, z = 0) => { const o = new THREE.Mesh(geo, m); o.position.set(0, y, z); o.castShadow = true; g.add(o); };
  add(new THREE.CylinderGeometry(.012, .015, .38, 10), M.plank, .09); add(new THREE.BoxGeometry(.05, .055, .13), M.iron, .28, .008); return g;
}
export function makeHalberd(M) {
  const g = new THREE.Group(), add = (geo, m, y, z = 0, rx = 0) => { const o = new THREE.Mesh(geo, m); o.position.set(0, y, z); o.rotation.x = rx; o.castShadow = true; g.add(o); };
  add(new THREE.CylinderGeometry(.016, .018, 2.2, 10), M.beam, 0); add(new THREE.ConeGeometry(.035, .34, 4), M.steel, 1.26); const s = new THREE.Shape([[0, 0], [.2, .06], [.24, -.16], [.13, -.12], [0, -.16]].map(p => new THREE.Vector2(...p)));
  add(new THREE.ExtrudeGeometry(s, { depth: .008, bevelEnabled: true, bevelThickness: .003, bevelSize: .003, bevelSegments: 1 }).rotateY(-Math.PI / 2), M.steel, 1.04, .01); return g;
}
