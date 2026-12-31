// The live 3D view. It draws only when something changed, so an open studio costs the graphics card nothing.
import * as THREE from './vendor/three.module.js';
import { OrbitControls } from './vendor/OrbitControls.js';
import * as shade from './shade.js';
import { packet, texture, lightData } from './net.js';

const FOV = 24;
export const SHOTS = { // name -> [anchor, up, height of the picture in metres, degrees to the side, degrees up]
  body: ['body', 0, 0, 0, 4], portrait: ['eyes', -.075, .50, 18, 2], face: ['eyes', -.032, .275, 0, 0], eyes: ['eyes', 0, .105, 0, 0], mouth: ['mouth', 0, .115, 0, -2], profile: ['eyes', -.032, .31, 90, 0],
  hands: ['left_hand', -.06, .34, 35, 8], shoes: ['feet', 0, .44, 32, 16], back: ['body', 0, 0, 180, 4], hair: ['eyes', .015, .42, 150, 8], chest: ['spine_2', .12, .72, 0, 2], legs: ['legs', 0, 1.1, 12, 3],
};
const NOTHING = new THREE.MeshBasicMaterial({ visible: false });
const ORDER = { eye_shadow: 1, eye_edge: 2, eye_corner: 2, tear: 3, cornea: 4, hair_cap: 5, brows: 6, lashes: 9 };

export class View {
  constructor(canvas) {
    this.canvas = canvas;
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: 'high-performance' });
    r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    r.toneMapping = THREE.ACESFilmicToneMapping;
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFShadowMap;
    r.shadowMap.autoUpdate = false;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(FOV, 1, .02, 60);
    this.camera.position.set(0, 1, 5);
    const c = this.controls = new OrbitControls(this.camera, canvas);
    c.enableDamping = true; c.dampingFactor = .12; c.minDistance = .09; c.maxDistance = 9; c.zoomToCursor = true; c.maxPolarAngle = Math.PI * .97; c.panSpeed = .9; c.rotateSpeed = .75; c.zoomSpeed = 1.1;
    c.addEventListener('change', () => { this.dirty = true; });
    c.addEventListener('start', () => { this.move = null; this.shot = null; });
    this.root = new THREE.Group();
    this.scene.add(this.root);
    this.key = new THREE.DirectionalLight(0xffffff, 1);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(2048, 2048);
    this.key.shadow.bias = -.00015; this.key.shadow.normalBias = .0012; this.key.shadow.radius = 5;
    this.key.shadow.camera.near = .2; this.key.shadow.camera.far = 7;
    this.scene.add(this.key, this.key.target);
    this._floor(); this._back();
    this.recs = new Map(); this.looks = new Map(); this.mats = new Map(); this.wait = new Map();
    this.anchors = {}; this.tones = {}; this.revs = {};
    this.dirty = true; this.spin = false; this.wire = false; this.frames = 0; this.shot = 'body';
    this.ray = new THREE.Raycaster();
    this.lights = new Map();
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.resize();
    const loop = (t) => { requestAnimationFrame(loop); this.tick(t); };
    requestAnimationFrame(loop);
    canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); this.onlost?.(); });
  }

  _floor() {
    const m = new THREE.ShadowMaterial({ opacity: .24 });
    const f = new THREE.Mesh(new THREE.CircleGeometry(3.2, 48), m);
    f.rotation.x = -Math.PI / 2; f.receiveShadow = true; f.renderOrder = -5;
    const g = document.createElement('canvas'); g.width = g.height = 128;
    const q = g.getContext('2d'), d = q.createRadialGradient(64, 64, 4, 64, 64, 62);
    d.addColorStop(0, 'rgba(0,0,0,.75)'); d.addColorStop(.35, 'rgba(0,0,0,.38)'); d.addColorStop(1, 'rgba(0,0,0,0)');
    q.fillStyle = d; q.fillRect(0, 0, 128, 128);
    const b = new THREE.Mesh(new THREE.PlaneGeometry(.95, .75), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(g), transparent: true, depthWrite: false, toneMapped: false }));
    b.rotation.x = -Math.PI / 2; b.position.y = .001; b.renderOrder = -4;
    this.floor = new THREE.Group(); this.floor.add(f, b); this.scene.add(this.floor);
  }

  _back() {
    this.back = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
      depthTest: false, depthWrite: false, toneMapped: false, uniforms: { a: { value: new THREE.Color('#3a3d42') }, b: { value: new THREE.Color('#17181b') }, r: { value: 1.6 } },
      vertexShader: 'varying vec2 p; void main() { p = position.xy; gl_Position = vec4( position.xy, 1., 1. ); }',
      fragmentShader: `uniform vec3 a, b; uniform float r; varying vec2 p;
        float n( vec2 q ) { return fract( sin( dot( q, vec2( 12.9898, 78.233 ) ) ) * 43758.5453 ); }
        void main() { float d = length( ( p - vec2( 0., .12 ) ) * vec2( min( r, 1.4 ) * .72, .9 ) ); vec3 c = mix( a, b, smoothstep( 0., 1.25, d ) );
          gl_FragColor = vec4( c, 1. ); #include <colorspace_fragment>
          gl_FragColor.rgb += ( n( gl_FragCoord.xy ) - .5 ) / 255.; }`.replace('gl_FragColor = vec4( c, 1. ); #include', 'gl_FragColor = vec4( c, 1. );\n#include'),
    }));
    this.back.frustumCulled = false; this.back.renderOrder = -1000;
    this.scene.add(this.back);
  }

  resize() {
    const p = this.canvas.parentElement, w = Math.max(p.clientWidth, 2), h = Math.max(p.clientHeight, 2);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    this.back.material.uniforms.r.value = w / h;
    this.dirty = true;
    if (this.shot && this.ready) this.look(this.shot, true);
  }

  tick(t) {
    const dt = Math.min((t - (this.last || t)) / 1000, .1); this.last = t;
    if (this.move) {
      const m = this.move; m.t = Math.min(1, m.t + dt / m.time);
      const k = m.t < .5 ? 4 * m.t ** 3 : 1 - (-2 * m.t + 2) ** 3 / 2;
      this.controls.target.lerpVectors(m.t0, m.t1, k);
      const s = new THREE.Spherical(THREE.MathUtils.lerp(m.s0.radius, m.s1.radius, k), THREE.MathUtils.lerp(m.s0.phi, m.s1.phi, k), THREE.MathUtils.lerp(m.s0.theta, m.s1.theta, k));
      this.camera.position.setFromSpherical(s).add(this.controls.target);
      if (m.t >= 1) this.move = null;
      this.dirty = true;
    }
    if (this.spin) { this.root.rotation.y += dt * .45; this.shadowDirty = this.dirty = true; }
    this.controls.update();
    const g = shade.uniforms.glow, want = shade.uniforms.hover.value >= 0 ? 1 : 0;
    if (Math.abs(g.value - want) > .01) { g.value += (want - g.value) * Math.min(1, dt * 9); this.dirty = true; }
    if (!this.dirty) return;
    this.dirty = false;
    this._shadow();
    this.renderer.render(this.scene, this.camera);
    this.frames++;
  }

  _shadow() {
    const d = this.camera.position.distanceTo(this.controls.target), r = Math.min(Math.max(d * Math.tan(FOV / 2 * Math.PI / 180) * Math.max(1, this.camera.aspect) * 1.12, .17), 1.35);
    const c = this.controls.target, s = this.key.shadow, k = [r.toFixed(2), c.x.toFixed(2), c.y.toFixed(2), c.z.toFixed(2)].join();
    if (k === this.shadowKey && !this.shadowDirty) return;
    this.shadowKey = k; this.shadowDirty = false;
    this.key.target.position.copy(c); this.key.target.updateMatrixWorld();
    this.key.position.copy(c).addScaledVector(this.keyDir || new THREE.Vector3(-.5, .5, .7).normalize(), 3.4);
    Object.assign(s.camera, { left: -r, right: r, top: r, bottom: -r }); s.camera.updateProjectionMatrix();
    s.normalBias = .0004 + r * .0011; s.radius = r > .7 ? 7 : Math.min(9, 1.6 + 1.1 / r);
    this.renderer.shadowMap.needsUpdate = true;
  }

  // ---- light
  async light(name) {
    let L = this.lights.get(name);
    if (!L) {
      const { head, get } = await lightData(name);
      const t = new THREE.DataTexture(get(head.map), head.width, head.height, THREE.RGBAFormat, THREE.HalfFloatType);
      t.mapping = THREE.EquirectangularReflectionMapping; t.minFilter = t.magFilter = THREE.LinearFilter; t.colorSpace = THREE.LinearSRGBColorSpace; t.needsUpdate = true;
      this.pm ||= new THREE.PMREMGenerator(this.renderer);
      L = { env: this.pm.fromEquirectangular(t).texture, ...head };
      t.dispose();
      this.lights.set(name, L);
    }
    this.scene.environment = L.env;
    this.lightNow = L;
    const k = L.key;
    this.key.visible = !!k;
    if (k) { this.keyDir = new THREE.Vector3(...k.dir); this.key.color.setRGB(...k.color, THREE.LinearSRGBColorSpace); this.key.intensity = k.power; }
    this.renderer.toneMappingExposure = L.exposure * 1.05;
    this.shadowDirty = this.dirty = true;
    this.background(this.backName || 'auto');
  }

  background(name) {
    this.backName = name;
    const L = this.lightNow, u = this.back.material.uniforms, plain = { dark: ['#2b2d31', '#101113'], light: ['#e4e5e7', '#a9acb1'], green: ['#3fae5a', '#3fae5a'] }[name] || (name === 'auto' ? L?.background : null);
    this.back.visible = !!plain;
    this.scene.background = plain ? null : L?.env || null;
    this.scene.backgroundBlurriness = .32; this.scene.backgroundIntensity = L?.seen ?? .9;
    if (plain) { u.a.value.set(plain[0]); u.b.value.set(plain[1]); }
    this.dirty = true;
  }

  // ---- the character
  async take(buf) { // one answer of the server: whole parts, moved points, shade
    const { head, get } = packet(buf);
    this.anchors = head.anchors || this.anchors; this.tones = head.tones || this.tones;
    for (const p of head.parts) {
      const names = Object.values(p.looks).flatMap((L) => Object.values(L.tex));
      const T = new Map(await Promise.all([...new Set(names)].map(async (id) => [id, await texture(id, THREE)])));
      for (const [n, L] of Object.entries(p.looks)) this._look(n, L, T, p);
      if (p.meshes.length || !['skin_head', 'skin_body'].includes(p.name)) {
        for (const [n, r] of [...this.recs]) if (r.part === p.name && !p.meshes.some((m) => m.name === n)) this._drop(n);
        for (const m of p.meshes) this._mesh(m, p.name, get);
      }
      this.revs[p.name] = p.rev;
    }
    head.stale = head.pose < (this.pose || 0); // a newer answer came first: its points stay
    if (!head.stale) this.pose = head.parts.length || head.moved.length || head.values ? head.pose : this.pose;
    if (!head.stale) for (const m of head.moved) { const r = this.recs.get(m.name); if (r && m.pos.n === r.pos.length) this._place(r, get(m.pos)); }
    if (head.shade) {
      this.revs.shade = head.shade.rev;
      for (const [n, a] of Object.entries(head.shade.ao)) { const r = this.recs.get(n); if (r) this._ao(r, get(a)); }
    }
    this._tint();
    this.sizes = head.sizes || this.sizes;
    if (head.parts.length || head.moved.length || head.shade) { this.shadowDirty = true; this.dirty = true; }
    if (!this.ready && this.recs.has('body') || !this.ready && this.recs.size) { this.ready = true; this.look(this.shot || 'body', true); this.onready?.(); }
    return head;
  }

  _look(n, L, T, part) {
    const tex = {};
    for (const [s, id] of Object.entries(L.tex)) tex[s] = T.get(id);
    const old = this.mats.get(n), m = shade.material(n, L, tex);
    m.wireframe = this.wire;
    m.userData.base = m.color.clone(); m.userData.tone = part.tone; m.userData.ids = Object.values(L.tex); m.userData.kind = L.kind;
    this.mats.set(n, m); this.looks.set(n, L);
    for (const r of this.recs.values()) if (r.groups.some((g) => g[2] === n)) this._dress(r);
    old?.userData.soft?.dispose(); old?.dispose();
  }

  _tint() { // the old picture in the new colour until the new one is painted
    for (const [n, m] of this.mats) {
      const now = n.startsWith('skin_') ? this.tones.skin : ['hair', 'hair_cap'].includes(n) ? this.tones.hair : null, was = m.userData.tone;
      if (!now || !was || !m.userData.base) continue;
      const k = now.map((x, i) => Math.min(Math.max(x / Math.max(was[i], 1e-4), .1), 6));
      m.color.setRGB(m.userData.base.r * k[0], m.userData.base.g * k[1], m.userData.base.b * k[2]);
      m.userData.soft?.color.copy(m.color);
      this.dirty = true;
    }
  }

  _drop(n) {
    const r = this.recs.get(n);
    if (!r) return;
    this.root.remove(r.mesh); r.geo.dispose(); this.recs.delete(n);
  }

  _mesh(m, part, get) {
    const old = this.recs.get(m.name);
    const vid = get(m.vid), index = get(m.index), uv = get(m.uv), n = vid.length;
    const geo = new THREE.BufferGeometry();
    const P = new THREE.BufferAttribute(new Float32Array(n * 3), 3), N = new THREE.BufferAttribute(new Float32Array(n * 3), 3);
    P.setUsage(THREE.DynamicDrawUsage); N.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('position', P); geo.setAttribute('normal', N); geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    geo.setAttribute('ao', new THREE.BufferAttribute(new Uint8Array(n).fill(255), 1, true));
    const reg = new Float32Array(n);
    if (m.region) { const q = get(m.region); for (let i = 0; i < n; i++) reg[i] = q[vid[i]]; } else reg.fill(-9);
    geo.setAttribute('region', new THREE.BufferAttribute(reg, 1));
    geo.setIndex(new THREE.BufferAttribute(index, 1));
    m.groups.forEach((g, i) => geo.addGroup(g[0], g[1], i));
    const tri = new Uint32Array(index.length);
    for (let i = 0; i < index.length; i++) tri[i] = vid[index[i]];
    const pos = get(m.pos), r = { name: m.name, part, geo, vid, tri, groups: m.groups, count: pos.length / 3, role: m.role, slot: m.slot, layer: m.layer, item: m.item, label: m.label, flat: m.flat, own: m.normal ? get(m.normal) : null, pos, nrm: new Float32Array(pos.length), regions: m.region ? get(m.region) : null };
    r.mesh = new THREE.Mesh(geo, []);
    r.mesh.name = m.name; r.mesh.frustumCulled = false;
    const glassy = /^(cornea|tear|eye_shadow|eye_edge|eye_corner)/.test(m.name) || /^(cornea|tear)/.test(m.role);
    r.mesh.castShadow = !glassy && m.name !== 'hair_cap'; r.mesh.receiveShadow = true;
    r.mesh.renderOrder = Object.entries(ORDER).find(([k]) => m.name.startsWith(k))?.[1] ?? (m.role === 'hair_cards' ? 7 : 0);
    if (old) this._drop(m.name);
    this.recs.set(m.name, r); this.root.add(r.mesh);
    this._place(r, pos);
    if (m.ao) this._ao(r, get(m.ao)); else if (old?.ao && old.ao.length === r.count) this._ao(r, old.ao);
    this._dress(r);
  }

  _dress(r) {
    let soft = false;
    r.mesh.material = r.groups.map((g) => {
      const m = this.mats.get(g[2]);
      if (m) { if (r.flat) m.flatShading = true; soft ||= !!m.userData.soft; return m; }
      const k = g[2].startsWith('skin') ? 'skin' : 'plain', id = 'wait-' + k;
      if (!this.wait.has(id)) this.wait.set(id, shade.placeholder(k, k === 'skin' ? this.tones.skin : [.35, .22, .2]));
      return this.wait.get(id);
    });
    const lift = r.role === 'garment' ? .0012 + .00005 * Math.min(Math.max(r.layer || 0, 0), 60) : r.role === 'accessory' ? .001 : r.name === 'hair_cards' && ![...this.recs.values()].some((q) => /^(hat|head)/.test(q.slot || '')) ? .0042 : 0;
    for (const m of r.mesh.material) for (const q of [m, m.userData.soft]) if (q) (q.userData.uLift ||= { value: 0 }).value = lift;
    if (soft) {
      if (!r.soft) { r.soft = new THREE.Mesh(r.geo, []); r.soft.frustumCulled = false; r.soft.renderOrder = 8; r.soft.receiveShadow = true; r.mesh.add(r.soft); }
      r.soft.material = r.mesh.material.map((m) => m.userData.soft || NOTHING);
    } else if (r.soft) { r.mesh.remove(r.soft); r.soft = null; }
    this.dirty = true;
  }

  _ao(r, a) {
    r.ao = a;
    const o = r.geo.getAttribute('ao'), v = r.vid;
    if (a.length !== r.count) return;
    for (let i = 0; i < v.length; i++) o.array[i] = a[v[i]];
    o.needsUpdate = true; this.dirty = true;
  }

  _place(r, pos) { // new points: normals are made here, on the closed surface, so that texture seams stay invisible
    r.pos = pos;
    const { vid, tri } = r, P = r.geo.getAttribute('position'), N = r.geo.getAttribute('normal');
    let n = r.own;
    if (!n || n.length !== pos.length) {
      n = r.nrm; n.fill(0);
      for (let i = 0; i < tri.length; i += 3) {
        const a = tri[i] * 3, b = tri[i + 1] * 3, c = tri[i + 2] * 3, ax = pos[a], ay = pos[a + 1], az = pos[a + 2];
        const ux = pos[b] - ax, uy = pos[b + 1] - ay, uz = pos[b + 2] - az, vx = pos[c] - ax, vy = pos[c + 1] - ay, vz = pos[c + 2] - az;
        const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
        n[a] += x; n[a + 1] += y; n[a + 2] += z; n[b] += x; n[b + 1] += y; n[b + 2] += z; n[c] += x; n[c + 1] += y; n[c + 2] += z;
      }
      for (let i = 0; i < n.length; i += 3) { const l = 1 / (Math.hypot(n[i], n[i + 1], n[i + 2]) || 1); n[i] *= l; n[i + 1] *= l; n[i + 2] *= l; }
    }
    const p = P.array, q = N.array;
    for (let i = 0, j = 0; i < vid.length; i++, j += 3) { const v = vid[i] * 3; p[j] = pos[v]; p[j + 1] = pos[v + 1]; p[j + 2] = pos[v + 2]; q[j] = n[v]; q[j + 1] = n[v + 1]; q[j + 2] = n[v + 2]; }
    P.needsUpdate = N.needsUpdate = true;
    if (r.own && /hair|lash|cap/.test(r.role)) this._strands(r);
    r.geo.boundingSphere = r.geo.boundingBox = null;
  }

  _strands(r) { // which way the hairs run on every card: the direction in which the picture rises
    const g = r.geo, I = g.index.array, P = g.getAttribute('position').array, U = g.getAttribute('uv').array, n = P.length;
    let A = g.getAttribute('strand');
    if (!A) { A = new THREE.BufferAttribute(new Float32Array(n), 3); g.setAttribute('strand', A); } else if (r.combed) return; // it hardly turns while a slider moves
    const o = A.array; o.fill(0); r.combed = true;
    for (let i = 0; i < I.length; i += 3) {
      const a = I[i], b = I[i + 1], c = I[i + 2], u1 = U[b * 2] - U[a * 2], v1 = U[b * 2 + 1] - U[a * 2 + 1], u2 = U[c * 2] - U[a * 2], v2 = U[c * 2 + 1] - U[a * 2 + 1], d = u1 * v2 - u2 * v1;
      if (Math.abs(d) < 1e-12) continue;
      const k = Math.sign(d); // weighted by area, so slivers do not count
      for (let j = 0; j < 3; j++) { const t = ((P[c * 3 + j] - P[a * 3 + j]) * u1 - (P[b * 3 + j] - P[a * 3 + j]) * u2) * k; o[a * 3 + j] += t; o[b * 3 + j] += t; o[c * 3 + j] += t; }
    }
    for (let i = 0; i < n; i += 3) { const l = 1 / (Math.hypot(o[i], o[i + 1], o[i + 2]) || 1); o[i] *= l; o[i + 1] *= l; o[i + 2] *= l; }
    A.needsUpdate = true;
  }

  // ---- camera
  point(name) {
    const a = this.anchors, v = (k) => new THREE.Vector3(...(a[k] || a.eyes || [0, 1.6, 0]));
    if (name === 'body') return new THREE.Vector3((a.hips?.[0] || 0) * .5, (a.head_top?.[1] || 1.75) * .485, a.hips?.[2] || 0);
    if (name === 'feet') return v('left_foot').add(v('right_foot')).multiplyScalar(.5).add(new THREE.Vector3(0, -.02, .05));
    if (name === 'legs') return new THREE.Vector3(a.hips?.[0] || 0, (a.hips?.[1] || .9) * .52, a.hips?.[2] || 0);
    return v(name);
  }

  look(name, now = false) {
    const s = SHOTS[name] || SHOTS.body, t = this.point(s[0]).add(new THREE.Vector3(0, s[1], 0));
    this.shot = name;
    if (['eyes'].includes(s[0]) && s[2] > .2) t.z -= .045;
    if (this.root.rotation.y && !this.spin) this.root.rotation.y = 0;
    let h = s[2] || (this.anchors.head_top?.[1] || 1.75) * 1.19;
    const wide = s[2] ? h * .92 : h * .55; // what must fit sideways
    h = Math.max(h, wide / this.camera.aspect);
    const d = h / 2 / Math.tan(FOV / 2 * Math.PI / 180);
    const s1 = new THREE.Spherical(d, Math.PI / 2 - s[4] * Math.PI / 180, s[3] * Math.PI / 180), s0 = new THREE.Spherical().setFromVector3(this.camera.position.clone().sub(this.controls.target));
    while (s0.theta - s1.theta > Math.PI) s0.theta -= 2 * Math.PI;
    while (s1.theta - s0.theta > Math.PI) s0.theta += 2 * Math.PI;
    this.move = { t: now ? 1 : 0, time: .55, t0: this.controls.target.clone(), t1: t, s0, s1 };
    if (now) this.move.s0 = s1;
    this.dirty = true;
  }

  // ---- what lies under the mouse
  pick(x, y) {
    const b = this.canvas.getBoundingClientRect(), p = new THREE.Vector2((x - b.left) / b.width * 2 - 1, 1 - (y - b.top) / b.height * 2);
    this.ray.setFromCamera(p, this.camera);
    this.root.updateMatrixWorld();
    let best = null;
    for (const r of this.recs.values()) {
      if (/^(cornea|tear|eye_shadow|eye_edge|eye_corner|hair_cap)/.test(r.name)) continue;
      r.geo.computeBoundingSphere();
      for (const h of this.ray.intersectObject(r.mesh, false)) {
        if (best && h.distance >= best.distance) break;
        best = { distance: h.distance, rec: r, vertex: r.vid[h.face.a], point: h.point }; break;
      }
    }
    return best && { name: best.rec.name, part: best.rec.part, role: best.rec.role, slot: best.rec.slot, label: best.rec.label, region: best.rec.regions ? best.rec.regions[best.vertex] : null };
  }

  hover(region) { const h = shade.uniforms.hover; const v = region ?? -1; if (h.value !== v) { h.value = v; this.dirty = true; } }

  wireframe(on) { this.wire = on; for (const m of [...this.mats.values(), ...this.wait.values()]) m.wireframe = on; this.dirty = true; }

  shotForFilm() { // the camera of the page as a camera for the renderer: angle, target and height
    const s = new THREE.Spherical().setFromVector3(this.camera.position.clone().sub(this.controls.target)), t = this.controls.target;
    const h = 2 * s.radius * Math.tan(FOV / 2 * Math.PI / 180);
    return { azimuth: (s.theta - this.root.rotation.y) * 180 / Math.PI, elevation: 90 - s.phi * 180 / Math.PI, target: [t.x, t.y, t.z], height_m: h, lens: 12 / Math.tan(FOV / 2 * Math.PI / 180) };
  }

  snapshot() { this._shadow(); this.renderer.render(this.scene, this.camera); return new Promise((ok) => this.canvas.toBlob(ok, 'image/jpeg', .95)); }
}
