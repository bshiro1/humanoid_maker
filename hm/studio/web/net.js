// Talking to the studio server. Every request carries the key from the link.
export const key = new URLSearchParams(location.search).get('t') || '';
const H = { 'X-Studio': key };

export class Trouble extends Error {}

async function check(r) {
  if (r.ok) return r;
  let text = `The studio answered ${r.status}.`;
  try { text = (await r.json()).error || text; } catch { /* not JSON */ }
  throw new Trouble(text);
}

export async function json(path, body) {
  const r = await check(await fetch(path, body === undefined ? { headers: H } : { method: 'POST', headers: { ...H, 'Content-Type': 'application/json' }, body: JSON.stringify(body) }));
  return r.json();
}

export const act = (op, body = {}) => json(`/api/do/${op}`, body);

export async function bytes(path, body, signal) {
  const r = await check(await fetch(path, body === undefined ? { headers: H, signal } : { method: 'POST', headers: { ...H, 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal }));
  return r.arrayBuffer();
}

const TYPES = { float32: Float32Array, uint32: Uint32Array, uint8: Uint8Array, int32: Int32Array, float16: Uint16Array };

export function packet(buf) { // 4 bytes length, JSON, raw arrays
  const n = new DataView(buf).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))), at = 4 + n;
  return { head, get: (d) => new TYPES[d.t](buf, at + d.o, d.n) };
}

export const lightData = async (name) => packet(await bytes(`/api/light/${name}`));

const held = new Map(); // picture id -> texture, the last 90 are kept
export function texture(id, THREE) {
  if (held.has(id)) { const t = held.get(id); held.delete(id); held.set(id, t); return t; }
  const p = (async () => {
    const r = await check(await fetch(`/api/tex/${id}`, { headers: H }));
    const [w, h] = r.headers.get('X-Size').split(',').map(Number), t = new THREE.DataTexture(new Uint8Array(await r.arrayBuffer()), w, h, THREE.RGBAFormat, THREE.UnsignedByteType);
    t.colorSpace = id.endsWith('s') ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter; t.anisotropy = 8;
    t.wrapS = t.wrapT = THREE.RepeatWrapping; t.needsUpdate = true;
    return t;
  })();
  held.set(id, p);
  p.catch(() => held.delete(id));
  if (held.size > 90) { const [k, v] = held.entries().next().value; held.delete(k); v.then((t) => t.dispose()).catch(() => {}); }
  return p;
}

export const thumb = (pid, value) => `/api/thumb?p=${encodeURIComponent(pid)}&v=${encodeURIComponent(value)}&t=${encodeURIComponent(key)}`;
export const picture = (name) => `/api/pictures/${encodeURIComponent(name)}?t=${encodeURIComponent(key)}`;
