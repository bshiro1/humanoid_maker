// A small third-person game with people of Humanoid Maker: one player and five villagers with a job, a mood and something to say.
import * as THREE from 'three';
import { loadHumanoid } from './humanoid.js';
import { buildVillage, makeSword, makeHammer, makeHalberd } from './village.js';

const $ = id => document.getElementById(id), V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z), ask = new URLSearchParams(location.search);
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5)); renderer.toneMapping = THREE.AgXToneMapping; renderer.toneMappingExposure = 1.25;
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap; document.body.prepend(renderer.domElement);
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(50, 1, .05, 260);
const size = () => { renderer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); }; addEventListener('resize', size); size();
const world = buildVillage(scene, renderer);

// ---------------------------------------------------------------- the cast: where they are, what they do, what they say
const cast = {}, roles = {
  Kira: { file: 'Kira_Falk', at: [1.6, 5.2], face: Math.PI, does: 'idle_woman', talks: 'talk_1' },
  Bram: { file: 'Bram_Holt', does: 'hammer', talks: 'talk_2', listens: 'listen',
    says: [['Bram', 'Mind the sparks, girl. This iron bites.', ''], ['Kira', 'I need this blade sharp before nightfall.', 'determined'], ['Bram', 'Ha! Then you came to the right anvil. Hold it steady.', 'happy']] },
  Odile: { file: 'Odile_Maret', does: 'sit_idle', talks: 'sit_talk', listens: 'sit_idle',
    says: [['Odile', 'Sit with me for a moment, child. My old bones like the evening sun.', 'friendly'], ['Kira', 'What is growing in your garden this year?', 'happy'], ['Odile', 'Sage, yarrow and a little trouble. The wolves are back in the wood.', 'worried']] },
  Tomas: { file: 'Tomas_Reyes', at: [-3.6, 3.6], face: 1.6, does: 'walk', talks: 'talk_3', listens: 'idle',
    says: [['Tomas', 'Hey! Have you seen my goat? Brown, very rude.', 'surprised'], ['Kira', 'It is eating the washing behind the inn.', 'smug'], ['Tomas', 'Oh no. Not the priest again!', 'afraid']] },
  Gorzak: { file: 'Gorzak', at: [1.4, -11.6], face: .15, does: 'idle_arms_crossed', talks: 'talk_2', listens: 'idle_arms_crossed',
    says: [['Gorzak', 'Halt. No drawn blades in my village.', 'angry'], ['Kira', 'And if a wolf comes through the gate?', 'determined'], ['Gorzak', 'Then I will hold the wolf, and you may draw.', 'smug']] },
  Liriel: { file: 'Liriel', at: [3.1, -4.2], face: -.5, does: 'idle_woman', talks: 'talk_calm', listens: 'idle_woman',
    says: [['Liriel', 'They say you walked the whole north road alone.', 'friendly'], ['Kira', 'Not alone. I had very wet boots with me.', 'smug'], ['Liriel', 'That is a song already! Come, tell me all of it.', 'happy']] },
};
const turnTo = (a, b, k) => a + Math.atan2(Math.sin(b - a), Math.cos(b - a)) * k, step = (rate, dt) => 1 - Math.exp(-rate * dt), ahead = (f, d) => V(Math.sin(f) * d, 0, Math.cos(f) * d);
let done = 0; const stand = ask.get('stand')?.split(','); // ?stand=Kira: she plays every part (a quick start while the other people are not exported yet)
await Promise.all(Object.entries(roles).map(async ([name, role], i) => {
  const f = stand && !stand.includes(name) ? roles[stand[i % stand.length]].file : role.file, h = await loadHumanoid(`people/${f}/${f}.glb`);
  const p = cast[name] = { name, h, ...role, at: h.object.position.set(role.at?.[0] ?? 0, 0, role.at?.[1] ?? 0), face: role.face ?? 0, home: role.face ?? 0 };
  scene.add(h.object); h.play(p.does, 0); h.update(Math.random() * 3); $('bar').style.width = ++done / 6 * 100 + '%';
}));
const { Kira, Bram, Odile, Tomas, Gorzak, Liriel } = cast, people = Object.values(cast), others = people.filter(p => p !== Kira);

{ const a = world.anvil; Bram.face = Bram.home = a.turn; Bram.at.set(a.x, 0, a.z).sub(ahead(a.turn, .62)); Bram.h.socket('grip_right').add(makeHammer(world.M)); }
const onSeat = (p, s, side) => { const c = p.h.clip('sit_idle')?.seat ?? { top: .42, centre: [0, -.27] }; return ahead(s.turn, -c.centre[1]).add(V(s.x + Math.cos(s.turn) * side, s.y - c.top, s.z - Math.sin(s.turn) * side)); }; // the clip tells how high and how far behind the person the seat is
{ const s = world.seats.oak; Odile.face = Odile.home = s.turn; Odile.at.copy(onSeat(Odile, s, -.42)); }
{ const pole = makeHalberd(world.M); pole.position.set(.62, 1.09, -13.17); pole.rotation.set(-.12, .5, .05); scene.add(pole); } // the guard's halberd leans at the wall
Tomas.way = [[-3.6, 3.6], [-2.6, -5.2], [1.6, -7.6], [7, -2.2], [4.2, 6.4], [-1, 7.2]].map(([x, z]) => V(x, 0, z)); Tomas.leg = 1;
const sword = makeSword(world.M); let armed = false;
const holster = () => { sword.position.set(.03, .03, .035); sword.rotation.set(0, Math.PI / 2, Math.PI + .22, 'ZYX'); Kira.h.socket('hip_left').add(sword); armed = false; };
const draw = () => { sword.position.set(0, 0, 0); sword.rotation.set(0, 0, 0); Kira.h.socket('grip_right').add(sword); armed = true; }; holster();

// ---------------------------------------------------------------- where nobody can walk
function push(p, r) {
  for (const w of world.walls) {
    const dx = p.x - w.x, dz = p.z - w.z;
    if (w.r) { const d = Math.hypot(dx, dz), m = w.r + r; if (d < m && d > 1e-4) { p.x = w.x + dx / d * m; p.z = w.z + dz / d * m; } continue; }
    const c = Math.cos(w.turn), s = Math.sin(w.turn), lx = dx * c - dz * s, lz = dx * s + dz * c, ox = w.w + r - Math.abs(lx), oz = w.d + r - Math.abs(lz);
    if (ox > 0 && oz > 0) { let nx = lx, nz = lz; if (ox < oz) nx = Math.sign(lx) * (w.w + r); else nz = Math.sign(lz) * (w.d + r); p.x = w.x + nx * c + nz * s; p.z = w.z - nx * s + nz * c; }
  }
  for (const o of people) if (o.at !== p) { const dx = p.x - o.at.x, dz = p.z - o.at.z, d = Math.hypot(dx, dz), m = .3 + r; if (d < m && d > 1e-4) { p.x = o.at.x + dx / d * m; p.z = o.at.z + dz / d * m; } }
  const d = Math.hypot(p.x, p.z); if (d > 21.5) { p.x *= 21.5 / d; p.z *= 21.5 / d; }
}

// ---------------------------------------------------------------- keys and mouse
const keys = new Set(), view = { yaw: 0, pitch: .16, far: 3.4, now: V(), aim: V() }; let state = 'free', talk = null, speed = 0, fall = null;
addEventListener('keydown', e => { if (['Space', 'AltLeft', 'ArrowUp', 'ArrowDown'].includes(e.code)) e.preventDefault(); if (!e.repeat) press(e.code); keys.add(e.code); });
addEventListener('keyup', e => keys.delete(e.code)); addEventListener('blur', () => keys.clear());
renderer.domElement.addEventListener('click', () => { if (talk) press('KeyE'); else renderer.domElement.requestPointerLock?.()?.catch?.(() => {}); });
addEventListener('mousemove', e => { if (document.pointerLockElement || e.buttons) { view.yaw -= e.movementX * .0024; view.pitch = Math.min(Math.max(view.pitch + e.movementY * .002, -.25), 1.1); } });
addEventListener('wheel', e => { view.far = Math.min(Math.max(view.far * (1 + e.deltaY * .001), 1.1), 7); });

async function press(k) {
  const h = Kira.h;
  if (talk) { if (k === 'KeyE' || k === 'Space') say(talk.i + 1); return; }
  if (k === 'KeyE' && state === 'seated') { state = 'busy'; await h.act('sit_stand_up', 'idle_woman'); Kira.goal = null; state = 'free'; return; }
  if (state !== 'free') return;
  if (k === 'Space') { // the leap goes up at the moment the clip leaves the ground, however fast she runs
    state = 'jump'; fall = { up: 0, on: speed, air: false }; if (speed < 1.5) await h.act('jump_start', 'jump_air', .1); else h.play('jump_air', .12); fall.up = speed < 1.5 ? 3.4 : 3.9; fall.air = true;
  }
  if (k === 'KeyQ') { state = 'act'; if (armed) holster(); await h.act('wave', 'idle_woman'); state = 'free'; }
  if (k === 'KeyF') { state = 'act'; speed = 0; const first = !armed; draw(); await h.act(first || Math.random() < .5 ? 'sword_slash' : 'sword_combo', 'sword_idle'); state = 'free'; }
  if (k === 'KeyR' && armed) holster();
  if (k === 'KeyE') { const n = near(); if (n?.person) start(n.person); else if (n?.seat) sit(n.seat); }
}
function near() { // somebody to talk to, or a free place on a bench
  let best = null, d = 2.4;
  for (const p of others) { const k = Math.hypot(p.at.x - Kira.at.x, p.at.z - Kira.at.z); if (k < d) { d = k; best = { person: p }; } }
  for (const s of Object.values(world.seats)) for (const side of [-.42, .42]) { const at = onSeat(Kira, s, side), k = Math.hypot(at.x - Kira.at.x, at.z - Kira.at.z); if (k < Math.min(d, 1.1) && others.every(o => Math.hypot(o.at.x - at.x, o.at.z - at.z) > .6)) { d = k; best = { seat: { at, face: s.turn } }; } }
  return best;
}
async function sit(s) { state = 'busy'; if (armed) holster(); Kira.goal = s; await Kira.h.act('sit_down', 'sit_idle', .25); state = 'seated'; }

// ---------------------------------------------------------------- talking: camera near the face, lips, moods, eyes
function start(p) {
  state = 'talk'; speed = 0; if (armed && p !== Gorzak) holster();
  const a = Math.atan2(Kira.at.x - p.at.x, Kira.at.z - p.at.z); p.want = p === Odile ? p.home : a; Kira.want = a + Math.PI; talk = { p, i: -1 }; say(0);
}
function say(i) {
  const p = talk.p, l = p.says[i]; for (const q of [p, Kira]) q.h.setMood('');
  if (!l) { talk = null; state = 'free'; $('talk').hidden = true; p.want = p === Tomas ? undefined : p.home; p.h.play(p.does, .35); return; }
  const who = cast[l[0]], other = who === p ? Kira : p; talk.i = i; talk.who = who; $('talk').hidden = false; $('talk').querySelector('b').textContent = who.name; $('talk').querySelector('p').textContent = l[1];
  who.h.setMood(l[2], .8); who.h.play(who.talks, .3); talk.until = performance.now() + who.h.say(l[1]) * 1000; other.h.play(other === Kira ? 'idle_woman' : other.listens, .3);
}

// ---------------------------------------------------------------- every frame
const headOf = p => p.h.eyes[0].getWorldPosition(V()).add(p.h.eyes[1].getWorldPosition(V())).multiplyScalar(.5);
function player(dt) {
  const f = (keys.has('KeyW') || keys.has('ArrowUp')) - (keys.has('KeyS') || keys.has('ArrowDown')), r = (keys.has('KeyD') || keys.has('ArrowRight')) - (keys.has('KeyA') || keys.has('ArrowLeft')), h = Kira.h; let want = 0;
  if (state === 'free' && (f || r)) { want = h.clip(keys.has('ShiftLeft') || keys.has('ShiftRight') ? 'sprint' : keys.has('AltLeft') ? 'walk' : 'jog').speed; if (want > 6) want = 6.6; Kira.face = turnTo(Kira.face, view.yaw + Math.PI + Math.atan2(-r, f), step(11, dt)); }
  speed += (want - speed) * step(want > speed ? 6 : 10, dt);
  if (state === 'free') { h.go(speed, armed ? 'sword_idle' : 'idle_woman'); Kira.at.add(ahead(Kira.face, speed * dt)); }
  if (fall) {
    Kira.at.add(ahead(Kira.face, fall.on * dt));
    if (fall.air) { Kira.at.y += fall.up * dt; fall.up -= 11 * dt; if (Kira.at.y <= 0) { Kira.at.y = 0; const on = fall.on; fall = null; if (on > 1.5) { speed = on; state = 'free'; } else { speed = 0; h.act('jump_land', armed ? 'sword_idle' : 'idle_woman', .08).then(() => state = 'free'); } } }
  }
  if (Kira.goal) { Kira.at.lerp(Kira.goal.at, step(5, dt)); Kira.face = turnTo(Kira.face, Kira.goal.face, step(7, dt)); } else if (state !== 'talk') { Kira.at.y = fall ? Kira.at.y : 0; push(Kira.at, .28); }
}
function villagers(dt) {
  if (talk?.p !== Tomas) { // Tomas goes round the square and waits when somebody is in his way
    const t = Tomas, g = t.way[t.leg], dx = g.x - t.at.x, dz = g.z - t.at.z, blocked = Kira.at.distanceTo(t.at.clone().add(ahead(t.face, .8))) < .75;
    if (Math.hypot(dx, dz) < .5) t.leg = (t.leg + 1) % t.way.length;
    if (blocked) t.h.play('idle', .3); else { const v = t.h.clip('walk')?.speed ?? 0; t.h.go(v); t.face = turnTo(t.face, Math.atan2(dx, dz), step(3, dt)); t.at.add(ahead(t.face, v * dt)); push(t.at, .25); }
  }
  for (const p of people) if (p.want !== undefined && (talk || p !== Kira)) p.face = turnTo(p.face, p.want, step(6, dt));
  for (const p of others) { const d = p.at.distanceTo(Kira.at); p.h.lookAt(d < (p.h.playing === 'hammer' ? 2.4 : 6) ? Kira.h : null); p.h.setLevelFor(camera); }
  const n = talk?.p ?? others.reduce((a, b) => a.at.distanceTo(Kira.at) < b.at.distanceTo(Kira.at) ? a : b); Kira.h.lookAt(n.at.distanceTo(Kira.at) < 3.2 ? n.h : null); Kira.h.setLevelFor(camera);
}
function look(dt) {
  if (view.fixed) return;
  const k = step(talk ? 5 : 14, dt); let from, to, lens = 50;
  if (talk) { // past the one who listens, at the one who speaks
    const who = talk.who, head = headOf(who), d = headOf(who === Kira ? talk.p : Kira).sub(head).setY(0).normalize(), side = V(-d.z, 0, d.x);
    to = head.clone().add(V(0, -.05, 0)); from = head.clone().addScaledVector(d, 1.05).addScaledVector(side, -.42).add(V(0, .03, 0)); lens = 30;
  } else {
    const y = view.yaw, p = view.pitch; to = V(Kira.at.x, Kira.at.y + (Kira.goal ? 1.05 : 1.42), Kira.at.z).addScaledVector(V(Math.cos(y), 0, -Math.sin(y)), .32); from = to.clone().addScaledVector(V(Math.sin(y) * Math.cos(p), Math.sin(p), Math.cos(y) * Math.cos(p)), view.far); from.y = Math.max(from.y, .25);
    for (let i = 1; i <= 8; i++) { const q = to.clone().lerp(from, i / 8); if (world.walls.some(w => { if (w.r || Math.max(w.w, w.d) < 2) return false; const dx = q.x - w.x, dz = q.z - w.z, c = Math.cos(w.turn), s = Math.sin(w.turn); return Math.abs(dx * c - dz * s) < w.w && Math.abs(dx * s + dz * c) < w.d; })) { from = to.clone().lerp(from, (i - 1) / 8); break; } } // no camera inside a house
  }
  view.now.lerp(from, view.ready ? k : 1); view.aim.lerp(to, view.ready ? k : 1); view.ready = true; camera.position.copy(view.now); camera.lookAt(view.aim); if (Math.abs(camera.fov - lens) > .05) { camera.fov += (lens - camera.fov) * k; camera.updateProjectionMatrix(); }
}
const stats = window.stats = {}; let last = performance.now(), n = 0, sum = 0, work = 0, mind = 0;
function frame(now) {
  const dt = Math.min(Math.max((now - last) / 1000, 0), .05), t0 = performance.now(); sum += now - last; last = now;
  player(dt); villagers(dt); for (const p of people) { p.h.object.rotation.y = p.face; p.h.update(dt); } look(dt); world.follow(view.fixed ? view.aim : talk ? talk.who.at : Kira.at, talk && !view.fixed ? 5 : 13); world.fire.intensity = 1.9 + Math.sin(now * .011) * .4 + Math.sin(now * .027) * .3;
  const spot = !talk && state === 'free' && near(); $('hint').hidden = !spot && state !== 'seated'; if (spot) $('hint').textContent = spot.person ? 'E  talk to ' + spot.person.name : 'E  sit down'; else if (state === 'seated') $('hint').textContent = 'E  stand up';
  const t1 = performance.now(); renderer.render(scene, camera); work += performance.now() - t0; mind += t1 - t0;
  if (++n === 30) { Object.assign(stats, { fps: 30000 / sum, cpu: work / 30, people: mind / 30, calls: renderer.info.render.calls, triangles: renderer.info.render.triangles, textures: renderer.info.memory.textures, frames: (stats.frames ?? 0) + 30 }); $('fps').textContent = `${stats.fps.toFixed(0)} pictures/s   ${stats.calls} calls   ${(stats.triangles / 1e3).toFixed(0)}k triangles`; n = sum = work = mind = 0; }
}
await renderer.compileAsync(scene, camera);
renderer.setAnimationLoop(frame); $('load').style.opacity = 0; setTimeout(() => $('load').hidden = true, 700);
window.game = { cast, Kira, others, view, camera, scene, world, press, keys, start, renderer, THREE, draw, holster, headOf, get state() { return state; }, get talk() { return talk; }, get speed() { return speed; } };
setTimeout(() => document.title = 'ready', 900);
