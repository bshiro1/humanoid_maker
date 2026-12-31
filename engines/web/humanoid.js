// A character of Humanoid Maker in three.js (r160 or newer): one import, one call.
//
//   import { loadHumanoid } from './humanoid.js';
//   const h = await loadHumanoid('Mara/Mara.glb');       // Mara.humanoid.json must lie beside it
//   scene.add(h.object);
//   h.play('walk');                     // blends to a clip of the file, h.clips lists them, h.clip('walk') tells seconds, speed, steps, seat
//   h.go(3.2);                          // stands, walks or runs, whatever fits these metres a second, in the tempo at which no foot slides. You move h.object yourself
//   await h.act('sword_slash');         // one action, then back to the clip before it; h.act('sit_down', 'sit_idle') goes on with another one. A lunge or a roll takes h.object along
//   h.setMood('happy', 0.8);            // h.moods lists the names
//   h.setExpression('jawOpen', 0.3);    // ARKit names, h.expressions lists them
//   h.lookAt(camera);                   // Object3D, Vector3 or another humanoid (its eyes), h.lookAt(null) = straight ahead
//   h.say('Hello, who are you?');       // lips without sound, gives back the seconds it takes; h.speaking is true meanwhile
//   h.speak(audioElement);              // lips follow an <audio> element that plays
//   h.socket('grip_right').add(sword);
//   h.setLevelFor(camera);              // each frame or now and then: the level of detail for this distance, in a file with several (lods=nodes); h.setLevel(1) takes one, h.levels says how many there are
//   every frame: h.update(deltaSeconds);
//   h.dispose();                        // when somebody leaves the game for good
//   with a THREE.AnimationMixer(h.object) of your own instead of play, go and act: update it first, then h
//   a clip brings its own face (lips in talk_1, pain in death): your mood takes the place of the mood of a loop, say and speak take the lips, h.clipLips = false keeps the mouth of clips shut
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export async function loadHumanoid(url, options = {}) {
  // Mara.glb, and Mara_medium.glb where every level has a file of its own, share one Mara.humanoid.json
  const name = url.replace(/\.(glb|vrm)$/i, '').replace(/_(cinematic|semi_realistic|realistic|medium|low_poly)$/, ''), beside = options.info ?? name + '.humanoid.json', found = await fetch(beside).catch(() => null);
  if (!found?.ok) throw new Error(`Humanoid Maker: ${beside} is missing. Every export writes it beside the model: copy it along, with the folder ${name.split('/').pop()}_textures`);
  const info = await found.json();
  const gltf = await new GLTFLoader().loadAsync(url);
  const tiers = gltf.userData?.humanoid?.tiers ?? Object.keys(info.materials).slice(0, 1);
  const h = new Humanoid(gltf, tiers.length === 1 && +tiers[0] === 5 ? { ...info, ...info.low_poly } : info, url.slice(0, url.lastIndexOf('/') + 1), tiers);
  await h.ready;
  return h;
}

const V = () => new THREE.Vector3(), Q = () => new THREE.Quaternion();
const smooth = w => w <= 0 ? 0 : w >= 1 ? 1 : w * w * (3 - 2 * w);
const toward = (a, b, d) => a < b ? Math.min(a + d, b) : Math.max(a - d, b);
const BOTH = new Set(['browInnerUp', 'mouthPucker', 'mouthFunnel', 'mouthShrugLower']);
const LETTERS = { a: 'aa', e: 'E', i: 'I', y: 'I', o: 'O', u: 'U', w: 'U', p: 'PP', b: 'PP', m: 'PP', f: 'FF', v: 'FF', t: 'DD', d: 'DD', k: 'kk', g: 'kk', c: 'kk', q: 'kk', x: 'kk', j: 'CH', s: 'SS', z: 'SS', n: 'nn', l: 'nn', r: 'RR' };
const PAIRS = { th: 'TH', sh: 'CH', ch: 'CH', oo: 'U', ee: 'I' };

// A wide sleeve or a skirt folds over when a limb bends: triangles turn round there, their normals do not, and a material with two sides would light them from behind, in pale jagged pieces.
const unfold = s => { s.fragmentShader = s.fragmentShader.replace('#include <normal_fragment_begin>', THREE.ShaderChunk.normal_fragment_begin.replace(/float faceDirection = [^;]*;/, '$&\n\tif ( dot( normalize( vNormal ), normalize( vViewPosition ) ) * faceDirection < - .2 ) faceDirection = - faceDirection;')); };
// What lies on a body like hair takes its light from the body below, whichever side of a card one sees
const coat = (kind, name) => kind === 'feather' && /(_coat|_pile)$/.test(name), flat = s => { s.fragmentShader = s.fragmentShader.replace('#include <normal_fragment_begin>', THREE.ShaderChunk.normal_fragment_begin.replace(/float faceDirection = [^;]*;/, 'float faceDirection = 1.;')); };

export class Humanoid {
  constructor(gltf, info, folder, tiers = Object.keys(info.materials).slice(0, 1)) {
    this.object = gltf.scene; this.info = info; this.animations = gltf.animations;
    this.autoBlink = true; this.livingEyes = true; this.clipLips = true; this.headShare = .6; this.headLimit = 55 * Math.PI / 180;
    this.bones = {}; this.faces = []; this.set = {}; this.shown = {}; this.height = (info.height_cm ?? 175) / 100;
    // out of the picture = not drawn. The ball holds every pose: lying, jumping, a lunge
    const ball = new THREE.Sphere(new THREE.Vector3(0, this.height / 2, 0), this.height * 1.25);
    this.object.traverse(o => {
      if (o.isBone) this.bones[o.name] = o;
      if (o.isMesh) { o.castShadow = !o.material.transparent; o.receiveShadow = true; o.boundingSphere = ball; if (o.morphTargetDictionary) this.faces.push(o); }
    });
    // update() is the only one who writes blend shapes. The face of a clip therefore leads into arrays of its own beside morphTargetInfluences, and update() mixes it in
    this.clipAt = {};
    for (const m of this.faces) {
      for (const k of ['clipFace', 'clipTalk', 'clipAct']) m[k] = m.morphTargetInfluences.map(() => 0);
      for (const n in m.morphTargetDictionary) this.clipAt[n] ??= [m, m.morphTargetDictionary[n]];
    }
    for (const c of this.animations) {
      const kind = c.name.includes('talk') ? 'clipTalk' : info.animations?.clips?.find(k => k.name === c.name)?.loop === false ? 'clipAct' : 'clipFace';
      for (const t of c.tracks) t.name = t.name.replace(/\.morphTargetInfluences$/, '.' + kind);
    }
    // three.js removes characters such as ':' from names, so bones are found by the cleaned name
    this.bone = n => this.bones[n] ?? this.bones[THREE.PropertyBinding.sanitizeNodeName(n ?? '')];
    const by = Object.fromEntries(info.skeleton.joints.map(j => [j.ours, this.bone(j.name)]));
    this.head = by.head; this.neck = by.neck; this.eyes = [by.left_eye, by.right_eye]; // turns of the eyes are symmetric in all joint styles
    this.moods = info.expressions.moods ?? {}; this.visemes = info.expressions.visemes;
    this.expressions = [...new Set(this.faces.flatMap(m => Object.keys(m.morphTargetDictionary)))];
    this.mix = new Map(); this.goal = { mood: null, sound: null }; this.time = 0; this.blinkAt = 1 + Math.random() * 3; this.blinkTime = -1; this.dart = new THREE.Vector2(); this.dartAt = 0;
    this.turned = new Map(); this.headYaw = 0; this.headPitch = 0;
    this.twists = info.twist_bones.bones.map(t => ({ bone: this.bone(t.bone), source: this.bone(t.source), share: t.share, parent: t.about === 'parent' })).filter(t => t.bone && t.source);
    for (const t of this.twists) { t.rest = t.bone.quaternion.clone(); t.back = t.source.quaternion.clone().invert(); }
    this.object.updateMatrixWorld(true);
    this.chains = info.spring_chains.map(c => chain(c, c.joints.map(j => this.bone(j)).filter(Boolean)));
    this.shapes = info.body_shapes.shapes.map(s => ({ bone: this.bone(s.bone), a: V().fromArray(s.offset), b: V().fromArray(s.tail), r: s.radius })).filter(s => s.bone);
    this.levels = tiers.length; this.lods = tiers.map(t => info.lods?.find(l => l.tier === +t)); this.setLevel(0);
    this.clips = this.animations.map(c => c.name); this.active = []; this.playing = null; this.rootMotion = true; this.hips = by.hips;
    this.ready = this._materials(folder, tiers);
  }

  // ---------------------------------------------------------------- what a game calls
  setExpression(name, weight) { this.set[name] = Math.min(Math.max(weight, 0), 1); return this.expressions.includes(name); }
  setMood(name, strength = 1, seconds = .35) {
    if (name && name !== 'neutral' && !this.moods[name]) console.warn(`Humanoid Maker: no mood "${name}". There are: ${Object.keys(this.moods).join(' ')}`);
    this.goal.mood = this.moods[name] ? { shapes: this.moods[name], w: strength, speed: 1 / Math.max(seconds, 1e-3) } : null; return !!this.moods[name];
  }
  setViseme(name, weight) { const v = this.visemes[name] ?? this.visemes['viseme_' + name]; this.goal.sound = v && weight > 0 ? { shapes: v, w: weight, speed: 11 } : null; }
  blink() { if (this.blinkTime < 0) this.blinkTime = 0; }
  lookAt(target) { this.target = target; }
  setLevel(level) { this.level = level; this.object.traverse(o => { const l = o.isMesh && /_LOD(\d)$/.exec(o.material.name); if (l) o.visible = +l[1] === level; }); }
  setLevelFor(camera, detail = 1) { // by the share of the picture's height that this person takes; detail 2 keeps the fine level twice as far
    const far = Math.max(camera.getWorldPosition(V()).distanceTo(this.object.getWorldPosition(V()).setY(this.object.position.y + this.height * .6)), .01), share = this.height * camera.projectionMatrix.elements[5] / (2 * far);
    let l = 0;
    while (l + 1 < this.levels && share * detail < (this.lods[l + 1]?.screen_height ?? .5 ** (l + 1)) * (this.level > l ? .55 : .5)) l++; // a little later back than forth
    if (l !== this.level) this.setLevel(l);
  }

  // clips. Weights always add up to one, also when a blend is interrupted
  clip(name) { return this.info.animations?.clips?.find(c => c.name === name); }
  play(name, fade = .25, rate = 1) { // a clip that repeats goes on, a single action holds its last moment. Gives back the THREE.AnimationAction
    const clip = this.animations.find(c => c.name === name), was = this.active.at(-1), facts = this.clip(name);
    if (!clip) { console.warn(`Humanoid Maker: no clip "${name}" in this file. ${this.clips.length ? 'It has: ' + this.clips.join(' ') : 'Export with animations'}`); return null; }
    if (this.playing === name && facts?.loop !== false) { was.a.timeScale = rate; return was.a; }
    if (this.acting) { const { done } = this.acting; this.acting = null; done(false); }
    this.mixer ??= new THREE.AnimationMixer(this.object); this.twins ??= {};
    const twins = this.twins[name] ??= [clip, clip.clone()].map(c => this.mixer.clipAction(c)), a = twins.find(t => !this.active.some(x => x.a === t)) ?? twins[0]; // the same blow twice blends into itself
    this.active = this.active.filter(x => x.a !== a);
    a.reset().setLoop(facts?.loop === false ? THREE.LoopOnce : THREE.LoopRepeat, Infinity); a.clampWhenFinished = true; a.timeScale = rate;
    if (facts?.speed && this.clip(this.playing)?.speed) a.time = was.a.time / was.a.getClip().duration * clip.duration; // from walking to running the same foot goes on
    const track = facts?.moves && this.rootMotion && this.hips && clip.tracks.find(t => t.name === this.hips.name + '.position');
    this.active.push({ a, w: this.active.length && fade > 0 ? 0 : 1, fade, way: track ? { at: track.createInterpolant(), from: [track.values[0], track.values[2]], moves: facts.moves, gone: 0 } : null });
    a.setEffectiveWeight(1).play(); this.playing = name; if (facts?.loop !== false) this.loop = name;
    return a;
  }
  act(name, next = this.loop, fade = .15) { // the promise says true at the end of the action, false when another clip took its place
    const a = this.play(name, fade);
    return a ? new Promise(done => { this.acting = { a, end: a.getClip().duration - Math.max(fade, .05), next, done }; }) : Promise.resolve(false);
  }
  go(speed, stand = this.stand ??= this.clips.find(n => n.startsWith('idle')) ?? this.clips.find(n => this.clip(n)?.loop && !this.clip(n).speed)) {
    const gaits = this.gaits ??= ['walk', 'walk_woman', 'walk_confident', 'jog', 'sprint'].map(n => this.clips.includes(n) && this.clip(n)).filter(Boolean).sort((a, b) => a.speed - b.speed);
    if (speed < .2 || !gaits.length) return this.play(stand);
    const g = gaits.findLast((c, i) => !i || speed > Math.sqrt(c.speed * gaits[i - 1].speed) * (this.playing === c.name ? .9 : 1.1));
    return this.play(g.name, .25, Math.min(Math.max(speed / g.speed, .5), 1.6));
  }
  _clips(dt) {
    const now = this.active.at(-1);
    if (!now) return;
    now.w = Math.min(now.w + dt / Math.max(now.fade, 1e-3), 1);
    const rest = this.active.reduce((s, x) => s + (x === now ? 0 : x.w), 0);
    for (const x of this.active) { if (x !== now) x.w *= rest > 0 ? (1 - now.w) / rest : 0; x.a.setEffectiveWeight(x.w); }
    this.active = this.active.filter(x => x === now || x.w > .001 || (x.a.stop(), false));
    this.mixer.update(dt);
    const hips = this.hips?.position, was = this._way; this._way = null;
    if (was && hips.equals(was.after)) hips.copy(was.before); // the mixer writes a bone only when its value changed
    const before = hips?.clone();
    for (const { a, w, way } of this.active) if (way) { // the way of a lunge or a roll: the character goes along, the hips stay over it
      const p = way.at.evaluate(a.time), [x, z] = way.moves, s = ((p[0] - way.from[0]) * x + (p[2] - way.from[1]) * z) / (x * x + z * z);
      this.object.position.add(V().set(x * (s - way.gone), 0, z * (s - way.gone)).multiply(this.object.scale).applyQuaternion(this.object.quaternion)); way.gone = s;
      hips.x -= w * x * s; hips.z -= w * z * s; this._way = { before };
    }
    if (this._way) this._way.after = hips.clone();
    const o = this.acting;
    if (o && (o.a.time >= o.end || !o.a.isRunning())) { this.acting = null; if (o.next) this.play(o.next, .2); o.done(true); }
  }
  dispose() {
    this.mixer?.stopAllAction(); this.object.removeFromParent();
    this.object.traverse(o => { if (!o.isMesh) return; o.geometry.dispose(); o.skeleton?.dispose(); for (const v of Object.values(o.material)) if (v?.isTexture) v.dispose(); o.material.dispose(); o.customDepthMaterial?.dispose(); });
    for (const t of this.pictures ?? []) t.dispose();
  }
  get speaking() { return !!(this.script || this.voice); }

  socket(name) {
    const s = this.info.sockets.points.find(p => p.name === name), id = 'socket_' + name;
    if (!s) { console.warn(`Humanoid Maker: no socket "${name}". There are: ${this.info.sockets.points.map(p => p.name).join(' ')}`); return null; }
    const have = this.bone(s.bone).children.find(c => c.name === id);
    if (have) return have;
    const o = new THREE.Object3D(); o.name = id; o.position.fromArray(s.position); o.quaternion.fromArray(s.rotation);
    this.bone(s.bone).add(o); return o;
  }
  say(text, lettersPerSecond = 14) {
    const t = text.toLowerCase(), k = 1 / lettersPerSecond, out = [];
    for (let i = 0; i < t.length; i++) {
      const two = PAIRS[t.slice(i, i + 2)], one = LETTERS[t[i]];
      if (two) { out.push([two, k * 1.5]); i++; } else if (one) out.push([one, 'aeiouy'.includes(t[i]) ? k * 1.35 : k]); else if (/[.!?]/.test(t[i])) out.push(['sil', .4]); else if (/[,;:]/.test(t[i])) out.push(['sil', .22]); else out.push([null, k * .4]);
    }
    this.script = { out, at: 0, left: 0 };
    return out.reduce((s, x) => s + x[1], 0);
  }
  speak(audio) { // needs a click on the page before, browsers ask for that
    const c = this.audioContext ??= new AudioContext(), a = c.createAnalyser();
    a.fftSize = 1024; c.createMediaElementSource(audio).connect(a).connect(c.destination); audio.play();
    this.voice = { audio, a, wave: new Float32Array(1024), spec: new Uint8Array(512), hz: c.sampleRate / 1024, loud: .05 };
  }

  // ---------------------------------------------------------------- every frame
  update(dt) {
    dt = Math.min(dt, .1); this.time += dt; this._clips(dt);
    const now = this.now = { ...this.set }, add = (n, w) => { now[n] = (now[n] ?? 0) + w; };
    this._speech(dt);
    for (const g of [this.goal.mood, this.goal.sound]) if (g && !this.mix.has(g.shapes)) this.mix.set(g.shapes, { w: 0, speed: g.speed });
    for (const [shapes, m] of this.mix) {
      const g = [this.goal.mood, this.goal.sound].find(x => x?.shapes === shapes);
      m.w = toward(m.w, g ? g.w : 0, dt * (g?.speed ?? m.speed));
      if (m.w <= 0 && !g) { this.mix.delete(shapes); continue; }
      for (const n in shapes) add(n, shapes[n] * smooth(m.w));
    }
    const felt = Math.min(this.goal.mood && this.mix.has(this.goal.mood.shapes) ? smooth(this.mix.get(this.goal.mood.shapes).w) : 0, 1), lips = this.clipLips && !this.script && !this.voice;
    for (const n in this.clipAt) {
      const [m, i] = this.clipAt[n], mouth = /^(mouth|jaw|tongue)/.test(n);
      if ((mouth && !lips) || (this.autoBlink && n.startsWith('eyeBlink'))) continue;
      add(n, m.clipAct[i] + m.clipTalk[i] * (mouth || n.startsWith('eye') ? 1 : 1 - felt) + m.clipFace[i] * (n.startsWith('eye') ? 1 : 1 - felt));
    }
    this._look(dt, add);
    if (this.autoBlink && this.blinkTime < 0 && this.time > this.blinkAt) { this.blinkTime = 0; this.blinkAt = this.time + 1.6 + Math.random() * 5; }
    if (this.blinkTime >= 0) {
      this.blinkTime += dt;
      const t = this.blinkTime, w = smooth(t < .07 ? t / .07 : t < .1 ? 1 : 1 - (t - .1) / .15);
      if (t > .25) this.blinkTime = -1;
      for (const s of ['Left', 'Right']) { now['eyeBlink' + s] = Math.max(now['eyeBlink' + s] ?? 0, w); for (const n of ['eyeWide', 'eyeSquint', 'eyeLookUp', 'eyeLookDown']) if (now[n + s]) now[n + s] *= 1 - w; }
    }
    for (const n in now) now[n] = Math.min(Math.max(now[n], 0), 1);
    for (const m of this.faces) for (const n in m.morphTargetDictionary) m.morphTargetInfluences[m.morphTargetDictionary[n]] = now[n] ?? 0;
    if (this.folds) for (const c of ['r', 'g', 'b', 'a']) for (const side of ['Left', 'Right']) {
      let w = 0;
      for (const n in this.folds.drivers[c]) w += this.folds.drivers[c][n] * (now[BOTH.has(n) ? n : n + side] ?? 0);
      this.folds[side].value['rgba'.indexOf(c) === 0 ? 'x' : c === 'g' ? 'y' : c === 'b' ? 'z' : 'w'] = Math.min(w, 1);
    }
    for (const t of this.twists) {
      const q = t.parent ? Q().copy(t.source.quaternion).multiply(t.back) : Q().copy(t.back).multiply(t.source.quaternion), roll = 2 * Math.atan2(q.y * Math.sign(q.w || 1), Math.abs(q.w));
      t.bone.quaternion.copy(t.rest).multiply(q.setFromAxisAngle(new THREE.Vector3(0, 1, 0), t.share * roll));
    }
    if (this.chains.length) this._swing(dt);
  }

  _turn(bone, axis, angle) { // about an axis of the world, on top of the animation
    const p = bone.parent.getWorldQuaternion(Q()), q = Q().setFromAxisAngle(axis, angle);
    bone.quaternion.premultiply(p.clone().invert().multiply(q).multiply(p));
    bone.updateMatrixWorld(true);
  }

  _look(dt, add) {
    const [L, R] = this.eyes;
    if (!this.head || !L || !R) return;
    for (const [b, [before, after]] of this.turned) if (b.quaternion.equals(after)) b.quaternion.copy(before); // nobody has written to it since: take our own turn off again. Exactly equal, no angle: turns out of a file are not quite of length one, an angle of .0009 came out, and the eyes of a quiet clip went round and round
    const start = [this.neck, this.head, L, R].filter(Boolean).map(b => [b, b.quaternion.clone()]);
    this.object.updateMatrixWorld(true);
    const l = V(), r = V(), right = V(), up = V(), fwd = V(), goal = V();
    const frame = () => {
      L.getWorldPosition(l); R.getWorldPosition(r); right.subVectors(r, l).normalize();
      up.setFromMatrixColumn(this.head.matrixWorld, 1).addScaledVector(right, -up.dot(right)).normalize(); fwd.crossVectors(up, right).normalize();
    };
    frame();
    if (this.target?.isVector3) goal.copy(this.target); else if (this.target instanceof Humanoid) this.target.eyes[0].getWorldPosition(goal).add(this.target.eyes[1].getWorldPosition(V())).multiplyScalar(.5); else if (this.target) this.target.getWorldPosition(goal); else goal.copy(l).add(r).multiplyScalar(.5).add(fwd);
    const angles = from => { const d = V().subVectors(goal, from).normalize(); return [Math.atan2(d.dot(right), Math.max(d.dot(fwd), .05)), Math.asin(Math.min(Math.max(d.dot(up), -1), 1))]; };
    const [yaw, pitch] = this.target ? angles(V().addVectors(l, r).multiplyScalar(.5)) : [0, 0], k = 1 - Math.exp(-5 * dt), lim = (x, m) => Math.min(Math.max(x, -m), m);
    this.headYaw += (lim(yaw * this.headShare, this.headLimit) - this.headYaw) * k; this.headPitch += (lim(pitch * this.headShare, this.headLimit * .6) - this.headPitch) * k;
    const top = V().setFromMatrixColumn(this.object.matrixWorld, 1).normalize();
    for (const [b, share] of [[this.neck, .4], [this.head, .6]]) if (b) { this._turn(b, right, this.headPitch * share); this._turn(b, top, -this.headYaw * share); }
    frame();
    if (this.livingEyes && this.time > this.dartAt) { this.dartAt = this.time + .4 + Math.random() * 2; this.dart.set(Math.random() - .5, Math.random() - .5).multiplyScalar(this.target ? .02 : .05); }
    let x = 0, y = 0;
    for (const [eye, p, side] of [[L, l, 'Left'], [R, r, 'Right']]) {
      const [a, b] = this.target ? angles(p) : [0, 0], ax = lim(a + this.dart.x, .6), ay = lim(b + this.dart.y, .45);
      this._turn(eye, right, ay); this._turn(eye, up, -ax); x += ax / 2; y += ay / 2;
      add((ax > 0) === (side === 'Left') ? 'eyeLookIn' + side : 'eyeLookOut' + side, Math.abs(ax) / .61);
      add((ay > 0 ? 'eyeLookUp' : 'eyeLookDown') + side, Math.abs(ay) / .44);
    }
    for (const [b, q] of start) this.turned.set(b, [q, b.quaternion.clone()]);
  }

  _speech(dt) {
    const s = this.script, v = this.voice;
    if (s) {
      s.left -= dt;
      while (s.left <= 0 && s.at < s.out.length) { const [n, t] = s.out[s.at++]; if (n) this.setViseme(n, .9); s.left += t; }
      if (s.left <= 0) { this.script = null; this.setViseme('sil', 0); }
    } else if (v) {
      if (v.audio.ended) { this.voice = null; this.setViseme('sil', 0); return; }
      v.a.getFloatTimeDomainData(v.wave); v.a.getByteFrequencyData(v.spec);
      const e = Math.sqrt(v.wave.reduce((a, x) => a + x * x, 0) / v.wave.length); v.loud = Math.max(v.loud * Math.exp(-dt * .4), e, .02);
      const band = (a, b) => { let t = 0; for (let i = Math.max(1, a / v.hz | 0); i < Math.min(512, b / v.hz); i++) t += (v.spec[i] / 255) ** 4; return t; };
      const lo = band(150, 500), mid = band(500, 1100), front = band(1700, 3000), hiss = band(4000, 9000), all = lo + mid + front + hiss + 1e-6, open = Math.min(e / v.loud * 1.5, 1);
      this.setViseme(open < .12 ? 'sil' : hiss / all > .35 ? 'SS' : mid / all > .38 ? 'aa' : front / all > .2 ? lo > mid ? 'I' : 'E' : mid > lo * .5 ? 'O' : 'U', Math.max(open, .05));
    }
  }

  _swing(dt) {
    this.object.updateMatrixWorld(true);
    const h = dt / 2, G = V().set(0, -9.81, 0), home = V(), root = V(), p = V(), q = Q(), pq = Q();
    for (let n = 0; n < 2; n++) for (const c of this.chains) for (const j of c.nodes) {
      j.bone.quaternion.copy(j.rest); j.bone.updateMatrixWorld(true);
      root.setFromMatrixPosition(j.bone.matrixWorld); home.copy(j.tail).applyMatrix4(j.bone.matrixWorld);
      if (!j.tip) { j.tip = home.clone(); j.old = home.clone(); j.length = home.distanceTo(root); }
      if (j.tip.distanceToSquared(home) > 1) { j.tip.copy(home); j.old.copy(home); }
      p.copy(j.tip).addScaledVector(V().subVectors(j.tip, j.old), Math.pow(1 - c.drag, h * 60)).addScaledVector(G, c.gravity * h * h).lerp(home, 1 - Math.exp(-c.stiffness * 14 * h));
      p.sub(root).setLength(j.length).add(root);
      for (const s of this.shapes) {
        const a = V().copy(s.a).applyMatrix4(s.bone.matrixWorld), u = V().copy(s.b).applyMatrix4(s.bone.matrixWorld).sub(a), t = Math.min(Math.max(V().subVectors(p, a).dot(u) / Math.max(u.lengthSq(), 1e-9), 0), 1);
        a.addScaledVector(u, t); const r = s.r + c.radius;
        if (p.distanceToSquared(a) < r * r && root.distanceToSquared(a) >= r * r * .8) { p.sub(a).setLength(r).add(a); p.sub(root).setLength(j.length).add(root); }
      }
      j.old.copy(j.tip); j.tip.copy(p);
      q.setFromUnitVectors(home.sub(root).normalize(), p.sub(root).normalize()); j.bone.parent.getWorldQuaternion(pq);
      j.bone.quaternion.premultiply(pq.clone().invert().multiply(q).multiply(pq)); j.bone.updateMatrixWorld(true);
    }
  }

  // ---------------------------------------------------------------- looks: light under the skin, folds, soft hair
  async _materials(folder, tiers) {
    const loader = new THREE.TextureLoader(), jobs = [];
    const pictures = files => (L, slot) => { const f = files[L.side?.[slot]]; if (!f) return null; const t = loader.load(folder + f); t.flipY = false; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 4; (this.pictures ??= []).push(t); jobs.push(new Promise(r => { const w = () => t.image?.complete || t.image?.width ? r() : setTimeout(w, 30); w(); })); return t; };
    const seen = new Set(), hair = [], fine = new Map();
    this.object.traverse(o => {
      const m = o.material, [, name, level] = /^(.*?)(?:_LOD(\d))?$/.exec(m?.name ?? ''), tier = tiers[level ?? 0], L = this.info.materials[tier]?.[name];
      if (!L) return;
      if (L.draw_order) o.renderOrder = L.draw_order;
      const near = +tier <= 3, fur = coat(L.kind, name) && !m.normalMap;  // locks of fur on an animal or a collar are hair, feathers are not
      if (L.kind === 'hair_cards' && L.alpha_mode === 'MASK' || fur && near && m.map) hair.push(o);
      if (seen.has(m)) return;
      seen.add(m);
      if (m.map) m.map.anisotropy = 16;
      if (L.kind === 'skin') this._skin(m, L, pictures(this.info.textures?.[tier] ?? {}));
      if (L.kind === 'hair_cards' && L.alpha_mode === 'MASK') m.alphaToCoverage = true;
      if (name === 'lashes') { m.forceSinglePass = true; m.envMapIntensity = .15; m.specularIntensity = 0; m.anisotropy = 0; m.roughness = 1; }  // thin and dark: any shine makes them grey
      else if ((L.kind === 'hair_cards' || fur) && near && m.map) this._hair(m, !name.startsWith('hair'), (L.hints?.specular ?? .28) / .35);
      else if (L.kind === 'hair_cards') { m.forceSinglePass = true; m.envMapIntensity = .3; m.specularIntensity = .35; m.anisotropy = 0; m.roughness = 1; m.color.multiplyScalar(.75); }
      if (L.kind === 'eye' && near && m.roughnessMap && m.map && m.normalMap) this._eye(m);
      if (['mouth', 'teeth', 'gums', 'tongue'].includes(L.kind)) this._mouth(m);
      if (['cornea', 'tear'].includes(L.kind) && near) this._wet(m, L.kind === 'cornea' ? 1 : .4); else if (['cornea', 'tear', 'glass'].includes(L.kind)) { m.depthWrite = false; m.envMapIntensity = 1; }
      if (m.side === THREE.DoubleSide && L.kind !== 'hair_cards' && m.onBeforeCompile === THREE.Material.prototype.onBeforeCompile) m.onBeforeCompile = coat(L.kind, name) ? flat : unfold;
    });
    for (const o of hair) {  // drawn twice: the dense part with depth, then the fine ends softly over it. One hard pass leaves dark holes on the top of the head and flakes in a beard
      const m = o.material, f = fine.get(m) ?? m.clone(), c = o.isSkinnedMesh ? new THREE.SkinnedMesh(o.geometry, f) : new THREE.Mesh(o.geometry, f);
      if (!fine.has(m)) { fine.set(m, f); m.alphaTest = .4; Object.assign(f, { transparent: true, alphaTest: .02, alphaToCoverage: false, depthWrite: false, onBeforeCompile: m.onBeforeCompile, customProgramCacheKey: m.customProgramCacheKey }); }
      if (o.isSkinnedMesh) c.bind(o.skeleton, o.bindMatrix);
      o.customDepthMaterial = this._deeper(m);
      Object.assign(c, { morphTargetInfluences: o.morphTargetInfluences, morphTargetDictionary: o.morphTargetDictionary, renderOrder: 6, receiveShadow: o.receiveShadow, boundingSphere: o.boundingSphere }); o.add(c);
    }
    await Promise.all(jobs);
  }

  _skin(m, L, picture) {
    const scatter = picture(L, 'scatter'), folds = picture(L, 'wrinkle_normal'), where = picture(L, 'wrinkle_mask'), r = L.hints.sss_radius ?? [2.3, .9, .5];
    const U = { hmScatter: { value: scatter }, hmRadius: { value: new THREE.Vector3(...r) }, hmFolds: { value: folds }, hmWhere: { value: where }, hmLeft: { value: new THREE.Vector4() }, hmRight: { value: new THREE.Vector4() } };
    if (folds && where) this.folds = { drivers: L.hints.wrinkle_drivers, Left: U.hmLeft, Right: U.hmRight };
    if (!scatter || !m.normalMap) return;
    const both = !!(folds && where), chunk = THREE.ShaderChunk;
    rework(m, 'skin' + both, U, [
      ['#include <common>', `#include <common>
uniform sampler2D hmScatter; uniform vec3 hmRadius; vec3 hmSpread = vec3( 0. ), hmThrough = vec3( 0. ), hmRed, hmGreen, hmBlue; float hmFold = 0.;
${both ? 'uniform sampler2D hmFolds, hmWhere; uniform vec4 hmLeft, hmRight;' : ''}`],
      ['#include <normalmap_pars_fragment>', `#include <normalmap_pars_fragment>
vec3 hmBump( float level ) {
  vec2 n = textureLod( normalMap, vNormalMapUv, level ).xy;
  ${both ? 'n = mix( n, textureLod( hmFolds, vNormalMapUv, level ).xy, hmFold );' : ''}
  n = n * 2. - 1.;
  return vec3( n * normalScale, sqrt( saturate( 1. - dot( n, n ) ) ) );
}`],
      // light falling on a bent translucent surface: a clamped cosine smeared over the angle it travels under the skin. The deeper a colour goes, the fewer pores it sees
      ['#include <lights_physical_pars_fragment>', chunk.lights_physical_pars_fragment
        .replace('vec3 irradiance = dotNL * directLight.color;', `vec3 irradiance = dotNL * directLight.color;
  vec3 hmUnder = vec3( dot( hmRed, directLight.direction ), dot( hmGreen, directLight.direction ), dot( hmBlue, directLight.direction ) ), hmC = hmUnder * exp( - .5 * hmSpread * hmSpread );
  vec3 hmLight = max( .5 * ( hmC + sqrt( hmC * hmC + .64 * hmSpread * hmSpread ) ) - .02 * hmSpread * hmSpread, 0. ) + hmThrough * saturate( .2 - .8 * hmUnder );`)
        .replace(/reflectedLight\.directDiffuse \+= irradiance \*/, 'reflectedLight.directDiffuse += hmLight * directLight.color *')],
      ['#include <lights_fragment_maps>', '#include <lights_fragment_maps>\n#ifdef USE_ENVMAP\nradiance *= mix( .35, 1., smoothstep( 0., .45, dot( geometryNormal, geometryViewDir ) ) );  // seen from the side skin has down and pores in the way, it is no mirror\n#endif'],
      ['#include <normal_fragment_maps>', `${both ? 'hmFold = saturate( dot( texture2D( hmWhere, vNormalMapUv ), vNormalMapUv.x > .5 ? hmLeft : hmRight ) );' : ''}
${both ? chunk.normal_fragment_maps.replace('mapN.xy *= normalScale;', 'mapN = mix( mapN, texture2D( hmFolds, vNormalMapUv ).xyz * 2. - 1., hmFold );\n\tmapN.xy *= normalScale;') : '#include <normal_fragment_maps>'}
vec2 hmSize = vec2( textureSize( normalMap, 0 ) ), hmUx = dFdx( vNormalMapUv ) * hmSize, hmUy = dFdy( vNormalMapUv ) * hmSize;
vec3 hmPx = dFdx( vViewPosition ), hmPy = dFdy( vViewPosition ), hmS = texture2D( hmScatter, vNormalMapUv ).rgb;
float hmA = dot( hmUx, hmUx ), hmB = dot( hmUy, hmUy ), hmPoint = sqrt( ( dot( hmPx, hmPx ) + dot( hmPy, hmPy ) ) / max( hmA + hmB, 1e-9 ) );  // metres of skin per point of the picture
vec3 hmLevel = max( log2( vec3( .0014, .001, .0008 ) / max( hmPoint, 1e-7 ) ), vec3( max( .5 * log2( max( max( hmA, hmB ), 1e-9 ) ), 0. ) ) );
hmRed = normalize( tbn * hmBump( hmLevel.r ) ); hmGreen = normalize( tbn * hmBump( hmLevel.g ) ); hmBlue = normalize( tbn * hmBump( hmLevel.b ) );
hmSpread = hmRadius * .001 * hmS.r * 200. * hmS.b * .8;
hmThrough = exp( - hmS.g * 30. / max( hmRadius * 3., .01 ) ) * .6 * step( hmS.g, .998 );`]]);
  }

  // Iris behind a clear dome that bends the view and gathers the light on the far side; the white is soft. Levels 1 and 2 (they have a cornea of their own)
  _eye(m) {
    rework(m, 'eye', {}, [
      ['#include <common>', '#include <common>\nvec2 hmUv, hmPlace; vec3 hmAcross, hmDown, hmFacing; float hmIn = 0.;'],
      ['#include <map_fragment>', `vec3 hmP = - vViewPosition, hmPx = dFdx( hmP ), hmPy = dFdy( hmP ), hmE = normalize( vViewPosition );
vec2 hmUx = dFdx( vMapUv ), hmUy = dFdy( vMapUv ), hmD = vMapUv - .5;
float hmDet = hmUx.x * hmUy.y - hmUx.y * hmUy.x, hmFar = length( hmD ) / .25;
hmDet = ( hmDet < 0. ? - 1. : 1. ) * max( abs( hmDet ), 1e-14 );
vec3 hmU = ( hmPx * hmUy.y - hmPy * hmUx.y ) / hmDet, hmV = ( hmPy * hmUx.x - hmPx * hmUy.x ) / hmDet;
hmFacing = normalize( vNormal ); hmAcross = normalize( hmU ); hmDown = normalize( hmV ); hmUv = vMapUv; hmIn = 1. - smoothstep( .96, 1.02, hmFar );
if ( hmIn > 0. ) {
  float s = .25 * length( hmU ), h = .42 * s, R = ( s * s + h * h ) / ( 2. * h );
  vec3 C = hmP - hmU * hmD.x - hmV * hmD.y, O = C + hmFacing * ( h - R ), A = hmP - O;
  float b = dot( A, hmE );
  vec3 Q = hmP + hmE * ( sqrt( max( b * b - dot( A, A ) + R * R, 0. ) ) - b ), r = refract( - hmE, normalize( Q - O ), 1. / 1.336 );
  vec3 H = Q + r * ( dot( C - Q, hmFacing ) / min( dot( r, hmFacing ), - .05 ) ) - C;
  vec2 w = vec2( dot( H, hmU ) / dot( hmU, hmU ), dot( H, hmV ) / dot( hmV, hmV ) );
  hmUv = .5 + mix( hmD, w * min( 1., .2488 / max( length( w ), 1e-5 ) ), hmIn );
}
hmPlace = ( hmUv - .5 ) / .25;
diffuseColor *= textureGrad( map, hmUv, hmUx, hmUy );
diffuseColor.rgb *= mix( 1., .68, hmIn ) * ( 1. - .55 * smoothstep( .86, 1., hmFar ) * ( 1. - smoothstep( 1., 1.16, hmFar ) ) );`],
      ['#include <normal_fragment_maps>', THREE.ShaderChunk.normal_fragment_maps.replaceAll('vNormalMapUv', 'hmUv')],
      ['#include <emissivemap_fragment>', THREE.ShaderChunk.emissivemap_fragment.replaceAll('vEmissiveMapUv', 'hmUv')],
      ['#include <lights_fragment_end>', '#include <lights_fragment_end>\nreflectedLight.directSpecular *= 1. - hmIn; reflectedLight.indirectSpecular *= 1. - hmIn;  // the shine lies on the dome, not on the iris'],
      ['#include <lights_physical_pars_fragment>', direct(`
  vec3 l = directLight.direction, white = max( ( vec3( dot( geometryNormal, l ) ) + vec3( .35, .22, .18 ) ) / vec3( 1.35, 1.22, 1.18 ), 0. );
  float ring = saturate( dot( geometryNormal, normalize( l + hmFacing * .45 ) ) ) * clamp( 1. - .9 * dot( hmPlace, vec2( dot( l, hmAcross ), dot( l, hmDown ) ) ), .25, 2.2 ) * smoothstep( - .25, .2, dot( hmFacing, l ) );
  reflectedLight.directDiffuse += mix( white, vec3( ring ), hmIn ) * directLight.color * BRDF_Lambert( material.diffuseColor );
  reflectedLight.directSpecular += saturate( dot( geometryNormal, l ) ) * directLight.color * BRDF_GGX( l, geometryViewDir, geometryNormal, material );`)]]);
  }

  // teeth, gums and tongue are wet but lie behind the lips: as smooth as an eye they mirror the sky and look like metal
  _mouth(m) {
    m.specularIntensity = .5; if (m.clearcoat) m.clearcoat *= .15;
    rework(m, 'mouth', {}, [['#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = max( roughnessFactor, .42 );']]);
  }

  // The clear front of the eye and the tear line: nothing but what they mirror, laid over what is behind. A lamp shows as a small round picture of itself
  _wet(m, share) {
    Object.assign(m, { map: null, alphaMap: null, opacity: 1, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, envMapIntensity: 1, ior: 1.376, specularIntensity: 1 });
    m.color.set(0);
    rework(m, 'wet' + share, {}, [
      ['#include <tonemapping_fragment>', ''],
      // A canvas stores light bent by the tone curve, where dark things count far too much when they are added: what is laid over the eye is how much brighter the curve gets there
      ['#include <colorspace_fragment>', `vec4 hmBase = vec4( .05, .05, .05, 1. ), hmWith = vec4( gl_FragColor.rgb * float( ${share} ) + .05, 1. );
#ifdef TONE_MAPPING
hmBase.rgb = toneMapping( hmBase.rgb ); hmWith.rgb = toneMapping( hmWith.rgb );
#endif
gl_FragColor = vec4( max( linearToOutputTexel( hmWith ).rgb - linearToOutputTexel( hmBase ).rgb, 0. ), 1. );`],
      ['#include <lights_physical_pars_fragment>', direct(`
  float nh = saturate( dot( geometryNormal, normalize( directLight.direction + geometryViewDir ) ) ), edge = max( fwidth( nh ), .00076 );
  reflectedLight.directSpecular += smoothstep( .99789 - edge, .99789 + edge, nh ) * .32 * smoothstep( 0., .1, dot( geometryNormal, directLight.direction ) ) * directLight.color;`)],
      ['#include <lights_fragment_maps>', '#include <lights_fragment_maps>\n#ifdef USE_ENVMAP\nradiance *= 1. - .6 * smoothstep( .35, .85, inverseTransformDirection( reflect( - geometryViewDir, geometryNormal ), viewMatrix ).y );  // the upper lid and its lashes hide the sky\nradiance *= mix( .5, 1., smoothstep( .3, 1.6, max( radiance.r, max( radiance.g, radiance.b ) ) ) );  // windows and lamps count, walls only make the pupil grey\n#endif']]);
  }

  // Hair casts its shadow from a few millimetres deeper: a ragged shadow of every lock on the next one looks like dirt
  _deeper(m) {
    const d = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, map: m.map, alphaTest: .4, side: THREE.DoubleSide });
    d.onBeforeCompile = s => { s.vertexShader = s.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\ntransformed -= normalize( vec3( normal ) ) * .003;'); };
    return d;
  }

  // Every hair is a clear thread: a pale shine a little nearer to the root, a second one in the colour of the hair nearer to the tip, and a glow with the lamp behind
  _hair(m, fur = false, gloss = .8) {
    m.envMapIntensity = .45; m.specularIntensity = .08; m.anisotropy = m.sheen = 0; m.forceSinglePass = true;  // more, and dark hair mirrors the sky like grey hair
    rework(m, fur ? 'fur' : 'hair', { hmShineOf: { value: gloss } }, [
      ['#include <common>', '#include <common>\nuniform float hmShineOf; vec3 hmAlong, hmStain; float hmLot = 0., hmGloss = 1., hmRelief = 1., hmHide = 1.;\n' + (fur ? '' : '#define HM_ATLAS\n') + HAIR],
      ['#include <map_fragment>', `#include <map_fragment>
float hmPoint = length( vec2( dFdx( vMapUv.x ), dFdy( vMapUv.x ) ) );
hmLot = hmStrands( vMapUv, hmPoint ) * clamp( .4 * log2( max( hmPoint * float( textureSize( map, 0 ).x ), 1. ) ), .35, 1. );  // close by, the picture has hairs of its own
#ifdef HM_ATLAS
if ( vMapUv.x < .68 && vMapUv.y < .46 ) { if ( vMapUv.x > .4 || vMapUv.y > .4 ) hmGloss = .35; }  // hairs of beards and brows are coarse and lie less in line
else { diffuseColor.rgb = mix( diffuseColor.rgb, diffuse * texture2D( map, vMapUv, 3. ).rgb, .6 ); hmRelief = .35; }  // from close by the single hairs of the picture look like string: the threads of hmStrands are finer
hmStain = min( diffuseColor.rgb * 2.5, vec3( 1. ) );  // colour of one hair: the file darkens it, because in a head of hair every hair stands in the shade of others
float hmTop = max( max( hmStain.r, hmStain.g ), max( hmStain.b, 1e-4 ) );
hmHide = .8 - .7 * smoothstep( .02, .5, hmTop );  // light goes through pale hair
// light wanders from hair to hair: blond and red hair get deeper by it (measured in traced pictures of 13 colours)
diffuseColor.rgb = pow( hmStain, vec3( .8 ) ) * pow( max( hmStain, vec3( 1e-4 ) ) / hmTop, vec3( .39 * saturate( ( hmTop - .05 ) * 4. ) * saturate( ( hmStain.g - hmStain.b ) / hmTop * 8. ) ) ) * .3;
#else
hmStain = diffuseColor.rgb; diffuseColor.rgb *= .92;
#endif
diffuseColor.rgb *= 1. + .3 * hmLot;`],
      ['#include <normal_fragment_begin>', THREE.ShaderChunk.normal_fragment_begin.replace(/float faceDirection = [^;]*;/, 'float faceDirection = 1.;')],  // a lock is lit like the head of hair it lies on, whichever side of the card one sees
      ['#include <aomap_fragment>', THREE.ShaderChunk.aomap_fragment.replace('* aoMapIntensity', '* aoMapIntensity * hmHide')],
      ['#include <normal_fragment_maps>', `${ THREE.ShaderChunk.normal_fragment_maps.replace('mapN.xy *= normalScale;', 'mapN.xy *= normalScale * hmRelief;') }
#ifdef USE_TANGENT
hmAlong = - normalize( vBitangent );
#else
vec3 hmPx = - dFdx( vViewPosition ), hmPy = - dFdy( vViewPosition ); vec2 hmUx = dFdx( vMapUv ), hmUy = dFdy( vMapUv );
hmAlong = normalize( ( hmPy * hmUx.x - hmPx * hmUy.x ) * sign( hmUx.x * hmUy.y - hmUx.y * hmUy.x ) + 1e-12 );
#endif
hmAlong = normalize( hmAlong + normal * hmLot * .3 );`],
      // light that has gone through other hair is not gone, it takes the colour of the hair
      ['#include <lights_fragment_begin>', 'vec3 hmUnder = hmStain * .2;\n' + THREE.ShaderChunk.lights_fragment_begin.replace(/directLight\.color \*= \( directLight\.visible && receiveShadow \) \? ([^;]*?) : 1\.0;/g, 'directLight.color *= mix( hmUnder, vec3( 1. ), ( directLight.visible && receiveShadow ) ? $1 : 1. );')],
      ['#include <lights_physical_pars_fragment>', direct(`
  float nl = dot( geometryNormal, directLight.direction ), tl = dot( hmAlong, directLight.direction );
  float soft = mix( saturate( ( nl + .45 ) / 2.1 ), sqrt( max( 1. - tl * tl, 0. ) ) * saturate( nl * 1.2 + .35 ), .4 );
  reflectedLight.directDiffuse += soft * directLight.color * BRDF_Lambert( material.diffuseColor );
  reflectedLight.directSpecular += hmShine( hmAlong, directLight.direction, geometryViewDir, hmStain ) * smoothstep( - .35, .25, nl ) * ( 1. + .6 * hmLot ) * hmGloss * hmShineOf * directLight.color;`)]]);
  }
}

// Our own lines in the shader of a three.js material: [piece of three.js, what comes in its place]
function rework(m, key, uniforms, pieces) {
  m.customProgramCacheKey = () => 'hm-' + key;
  m.onBeforeCompile = s => {
    Object.assign(s.uniforms, uniforms);
    for (const [a, b] of pieces) {
      if (!s.fragmentShader.includes(a)) console.warn('Humanoid Maker: this version of three.js has other shaders, missing', a);
      s.fragmentShader = s.fragmentShader.replace(a, () => b);
    }
  };
}
const direct = body => THREE.ShaderChunk.lights_physical_pars_fragment.replace(/(void RE_Direct_Physical\([^{]*\{)[\s\S]*?\n\}/, (_, head) => head + body + '\n}');

const HAIR = `
float hmBell( float w, float x ) { return exp( - .5 * x * x / ( w * w ) ) / ( 2.5066 * w ); }
float hmMirror( float c ) { return .0465 + .9535 * pow( 1. - clamp( c, 0., 1. ), 5. ); }
float hmDice( vec2 p ) { return fract( sin( dot( p, vec2( 12.9898, 78.233 ) ) ) * 43758.5453 ); }
float hmThread( float k, float y ) { y += fract( k * .618 ); float m = floor( y ); return mix( hmDice( vec2( k, m ) ), hmDice( vec2( k, m + 1. ) ), smoothstep( 0., 1., y - m ) ); }
float hmStrands( vec2 uv, float point ) {  // threads of light and shade that begin and end along the hair: the finest are as thin as a pixel, every coarser kind is weaker, so hair looks combed from far and near
#ifdef HM_ATLAS
  if ( uv.x < .68 && uv.y < .46 && ( uv.x < .4 || uv.y > .28 ) ) return 0.;  // scalp, brows and lashes: their hairs lie another way in the picture
#endif
  float fit = log2( max( 1.4 / max( 90. * point, 1e-4 ), 1. ) ), sum = 0., weight = 0.;
  for ( int i = 0; i < 5; i ++ ) {
    float j = floor( fit ) + 1. - float( i ), d = fit - j, w = smoothstep( - 1., 0., d ) * exp2( - .7 * max( d, 0. ) );
    if ( j < 0. ) break;
    float x = uv.x * 90. * exp2( j ) + sin( uv.y * ( 9. + 4. * j ) + j * 2.1 ) * ( .6 + .3 * j ), k = floor( x ), y = uv.y * 16. + j * 57.;
    sum += ( mix( hmThread( k, y ), hmThread( k + 1., y ), smoothstep( 0., 1., x - k ) ) * 2. - 1. ) * w; weight += w * w;
  }
  sum *= 1.6 / sqrt( max( weight, 1e-4 ) );
  return sum / ( 1. + .5 * abs( sum ) ) * clamp( 2. - 180. * point, 0., 1. );
}
vec3 hmShine( vec3 t, vec3 l, vec3 v, vec3 dye ) {
  dye = max( dye, vec3( 1e-4 ) );
  float sl = clamp( dot( t, l ), - 1., 1. ), sv = clamp( dot( t, v ), - 1., 1. ), cd = max( cos( .5 * abs( asin( sv ) - asin( sl ) ) ), .02 );
  vec3 lp = l - sl * t, vp = v - sv * t;
  float cp = dot( lp, vp ) / sqrt( dot( lp, lp ) * dot( vp, vp ) + 1e-4 ), ch = sqrt( clamp( .5 + .5 * cp, 0., 1. ) ), w = .084, a = 1. / ( 1.19 / cd + .36 * cd ), sum = sl + sv;
  vec3 back = vec3( hmBell( max( w * 1.414 * ch, .02 ), sum + .07 ) * .25 * ch * hmMirror( sqrt( clamp( .5 + .5 * dot( v, l ), 0., 1. ) ) ) );
  float h = ch * ( 1. + a * ( .6 - .8 * cp ) ), f = 1. - hmMirror( cd * sqrt( clamp( 1. - h * h, 0., 1. ) ) );
  vec3 pass = hmBell( w * .5 + .03, sum - .035 ) * exp( - 3.65 * cp - 3.98 ) * f * f * pow( dye, vec3( .5 * sqrt( max( 1. - h * a * h * a, 0. ) ) / cd ) );
  f = hmMirror( cd * .5 );
  vec3 inner = hmBell( w * 2., sum - .14 ) * exp( 17. * cp - 16.78 ) * ( 1. - f ) * ( 1. - f ) * f * pow( dye, vec3( .8 / cd ) );
  return back * .336 + pass * .5 + inner * 1.04;
}`;

function chain(c, joints) {
  return { ...c, nodes: joints.map((b, i) => ({ bone: b, rest: b.quaternion.clone(), tail: joints[i + 1]?.position.clone() ?? V().set(0, i ? b.position.length() : .05, 0) })) };
}
