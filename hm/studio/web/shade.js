// Materials of the live view: skin that scatters light, eyes with a clear cornea, hair with a long highlight, cloth with a soft edge.
import * as THREE from './vendor/three.module.js';

const C = THREE.ShaderChunk;
const shared = { hover: { value: -1 }, glow: { value: 0 }, wireSkin: { value: 0 } };
export const uniforms = shared;

const need = (text, a, b) => { // a patch that no longer fits three.js must not break the page
  if (!text.includes(a)) { console.warn('studio shader: a patch was skipped'); return text; }
  return text.replace(a, b);
};

const VERT_HEAD = 'uniform float uLift;\nattribute float ao;\nattribute float region;\nvarying float vAo;\nvarying float vRegion;\n';
// clothes win against skin that is a hair's breadth in front of them: only the depth moves towards the eye, by uLift metres, not the picture
const LIFT = `#include <project_vertex>
if ( uLift > 0. ) { vec4 q = projectionMatrix * vec4( mvPosition.xyz * ( 1. - uLift / max( length( mvPosition.xyz ), .05 ) ), 1. ); gl_Position.z = q.z / q.w * gl_Position.w; }`;
const VERT_BODY = 'vAo = ao;\nvRegion = region;\n';
const FRAG_HEAD = 'varying float vAo;\nvarying float vRegion;\nuniform float uHover;\nuniform float uGlow;\n';

const SHADOW = 'directLight.color *= ( directLight.visible && receiveShadow ) ?';

// lights: how the lamp meets the skin. Red light travels furthest, so its shadow edge is the softest and it ignores fine relief.
const SKIN_DIRECT = `
  vec3 skWrap = vec3( .34, .15, .09 );
  float nlFine = dot( geometryNormal, directLight.direction ), nlSoft = dot( gSoftNormal, directLight.direction );
  vec3 nl3 = vec3( mix( nlFine, nlSoft, .80 ), mix( nlFine, nlSoft, .42 ), mix( nlFine, nlSoft, .25 ) );
  vec3 lit = clamp( ( nl3 + skWrap ) / ( 1. + skWrap ), 0., 1. );
  lit = pow( lit, vec3( 1.25, 1.12, 1.06 ) );
  float own = 1. - smoothstep( -.05, .32, nlSoft );                 // near the edge of the light the shadow map only sees the skin itself
  vec3 sh = mix( vec3( gShadow ), vec3( 1. ), own );
  sh = pow( max( sh, 0. ), vec3( .72, .95, 1. ) );
  float back = pow( clamp( dot( geometryViewDir, -directLight.direction ), 0., 1. ), 3. ) * uThin;
  vec3 through = vec3( .95, .22, .09 ) * back * ( 1. - vAo * .35 );
  reflectedLight.directDiffuse += directLight.color * ( lit * sh + through ) * diffuseBRDF * ( 1. - F );
  reflectedLight.directSpecular += irradiance * gShadow * .17 * BRDF_GGX_gloss( directLight.direction, geometryViewDir, geometryNormal, material );`;

function patch(m, kind, opt = {}) {
  m.userData.uThin = { value: opt.thin ?? 0 };
  m.onBeforeCompile = (s) => {
    s.uniforms.uHover = shared.hover;
    s.uniforms.uGlow = shared.glow;
    s.uniforms.uThin = m.userData.uThin;
    s.uniforms.uLift = m.userData.uLift ||= { value: 0 };
    s.vertexShader = VERT_HEAD + need(need(s.vertexShader, '#include <begin_vertex>', '#include <begin_vertex>\n' + VERT_BODY), '#include <project_vertex>', LIFT);
    let f = s.fragmentShader;
    let pars = C.lights_physical_pars_fragment, begin = C.lights_fragment_begin, maps = C.lights_fragment_maps;
    let head = FRAG_HEAD + 'uniform float uThin;\nfloat gShadow = 1.;\nvec3 gSoftNormal = vec3( 0., 0., 1. );\n';
    if (kind === 'skin') {
      // keep the shadow apart from the colour of the lamp
      begin = begin.split(SHADOW).join('gShadow = ( directLight.visible && receiveShadow ) ?');
      begin = need(begin, 'vec3 geometryNormal = normal;', 'vec3 geometryNormal = normal;\ngSoftNormal = nonPerturbedNormal;');
      pars = need(pars, 'reflectedLight.directSpecular += irradiance * specularBRDF * material.multiScatteringCompensation;', 'reflectedLight.directSpecular += irradiance * gShadow * specularBRDF * material.multiScatteringCompensation;');
      pars = need(pars, 'reflectedLight.directDiffuse += irradiance * diffuseBRDF * ( 1.0 - F );', SKIN_DIRECT);
      pars = need(pars, 'void RE_Direct_Physical(', `vec3 BRDF_GGX_gloss( const in vec3 l, const in vec3 v, const in vec3 n, const in PhysicalMaterial material ) {
        float a = pow2( max( material.roughness * .62, .12 ) );
        vec3 h = normalize( l + v );
        return F_Schlick( material.specularColor, material.specularF90, saturate( dot( v, h ) ) ) * V_GGX_SmithCorrelated( a, saturate( dot( n, l ) ), saturate( dot( n, v ) ) ) * D_GGX( a, saturate( dot( n, h ) ) );
      }\nvoid RE_Direct_Physical(`);
      maps = need(maps, 'irradiance += getIBLIrradiance( geometryNormal );', `{ vec3 irF = getIBLIrradiance( geometryNormal ), irS = getIBLIrradiance( gSoftNormal ), irW = getIBLIrradiance( normalize( gSoftNormal + geometryViewDir * .25 ) );
        irradiance += vec3( mix( irF.r, mix( irS.r, irW.r, .5 ), .85 ), mix( irF.g, irS.g, .5 ), mix( irF.b, irS.b, .3 ) ); }`);
    }
    f = head + f;
    f = need(f, '#include <lights_physical_pars_fragment>', pars);
    f = need(f, '#include <lights_fragment_begin>', begin);
    f = need(f, '#include <lights_fragment_maps>', maps);
    const shade = kind === 'skin' ? 'vec3 aoC = pow( vec3( max( vAo, .02 ) ), vec3( .62, .88, 1. ) );' : 'vec3 aoC = vec3( vAo );';
    f = need(f, '#include <aomap_fragment>', `#include <aomap_fragment>
      ${shade}
      reflectedLight.indirectDiffuse *= aoC;
      reflectedLight.indirectSpecular *= saturate( pow( vAo + .15, 1.6 ) );
      reflectedLight.directDiffuse *= mix( vec3( 1. ), aoC, .45 );
      reflectedLight.directSpecular *= mix( 1., vAo, .6 );`);
    if (opt.clear) f = need(need(f, '#include <opaque_fragment>', 'gl_FragColor = vec4( totalDiffuse * diffuseColor.a + totalSpecular + clearGlint, diffuseColor.a );'), '#include <premultiplied_alpha_fragment>', '')
      .replace('vec3 outgoingLight = totalDiffuse', 'vec3 clearGlint = vec3( 0. );\nvec3 outgoingLight = totalDiffuse');
    if (opt.region) f = need(f, '#include <opaque_fragment>', `if ( uHover > -.5 && abs( vRegion - uHover ) < .5 ) outgoingLight = outgoingLight * ( 1. + .16 * uGlow ) + vec3( .010, .022, .040 ) * uGlow;\n#include <opaque_fragment>`);
    if (kind === 'skin' || kind === 'cloth') f = f.replace('#include <normal_fragment_begin>', '#include <normal_fragment_begin>');
    s.fragmentShader = f;
  };
  m.customProgramCacheKey = () => `hm-${kind}-${opt.clear ? 1 : 0}-${opt.region ? 1 : 0}`;
  return m;
}

const lin = (a) => new THREE.Color().setRGB(a[0], a[1], a[2], THREE.LinearSRGBColorSpace);

export function material(name, L, tex) {
  const x = L.extra || {}, k = L.kind;
  if (k === 'eye_shadow') { // the shade of the lids on the eyeball
    const m = new THREE.MeshBasicMaterial({ color: lin(L.color), map: tex.base_color || null, transparent: true, depthWrite: false, toneMapped: false, opacity: L.alpha });
    m.polygonOffset = true; m.polygonOffsetFactor = -1; m.polygonOffsetUnits = -1;
    return m;
  }
  const skin = k === 'skin', hair = k === 'hair_cards' || k === 'hair', clear = ['cornea', 'tear', 'glass'].includes(k), eye = k === 'eye';
  const m = new THREE.MeshPhysicalMaterial({ color: lin(L.color), roughness: L.roughness, metalness: L.metallic, side: L.two_sided ? THREE.DoubleSide : THREE.FrontSide, opacity: L.alpha });
  m.name = name;
  if (tex.base_color) m.map = tex.base_color;
  if (tex.orm) { m.roughnessMap = tex.orm; m.metalnessMap = tex.orm; if (L.spec_map) { m.specularIntensityMap = tex.orm; } }
  if (tex.normal) { m.normalMap = tex.normal; m.normalScale.set(L.normal_scale, -L.normal_scale); }
  if (tex.emission || x.emission) { m.emissive = lin(x.emission || [1, 1, 1]); m.emissiveIntensity = x.emission_strength ?? 1; if (tex.emission) m.emissiveMap = tex.emission; }
  if (x.coat) { m.clearcoat = Math.min(x.coat, 1); m.clearcoatRoughness = x.coat_roughness ?? .1; if (tex.coat) m.clearcoatMap = tex.coat; }
  if (x.sheen) { const s = Math.max(...x.sheen, 1e-4); m.sheen = Math.min(s * .55, .5); m.sheenColor = lin(x.sheen.map((c) => c / s)); m.sheenRoughness = x.sheen_roughness ?? .5; }
  if (x.specular !== undefined) m.specularIntensity = Math.min(x.specular, 1);
  if (x.ior) m.ior = Math.min(Math.max(x.ior, 1.05), 2.3);
  if (L.uv_scale) for (const t of [m.map, m.roughnessMap, m.normalMap]) if (t) t.repeat.set(L.uv_scale[0], L.uv_scale[1]);
  if (skin) { m.specularIntensity = 1; m.ior = 1.42; }
  if (hair) { m.anisotropy = 0; m.roughness = Math.min(m.roughness, 1); m.specularIntensity = .55; }
  if (L.mode === 'MASK') { m.alphaTest = hair ? .52 : L.cutoff; m.alphaToCoverage = true; }
  if (L.mode === 'BLEND') { m.transparent = true; m.depthWrite = false; }
  if (eye) { m.color.multiplyScalar(.80); m.envMapIntensity = .85; m.clearcoat = Math.max(m.clearcoat, name.startsWith('iris') ? 0 : .25); m.clearcoatRoughness = .06; }
  if (clear) {
    m.transparent = true; m.depthWrite = false; m.roughness = k === 'glass' ? .03 : .035;
    m.blending = THREE.CustomBlending; m.blendSrc = THREE.OneFactor; m.blendDst = THREE.OneMinusSrcAlphaFactor; m.blendEquation = THREE.AddEquation;
    m.envMapIntensity = k === 'cornea' ? 1.1 : k === 'tear' ? .3 : .7;
  }
  if (k === 'flesh') m.envMapIntensity = .4;
  if (k === 'teeth' || k === 'gums' || k === 'tongue' || k === 'mouth') { m.clearcoat = Math.max(m.clearcoat, .35); m.clearcoatRoughness = .14; }
  if (hair) {
    hairPatch(m);
    if (L.mode === 'MASK') { // soft ends: a second pass draws only what the solid pass left out
      const e = m.userData.soft = new THREE.MeshPhysicalMaterial();
      e.copy(m); e.userData = {}; e.alphaTest = .02; e.alphaToCoverage = false; e.transparent = true; e.depthWrite = false; e.depthFunc = THREE.LessDepth;
      hairPatch(e);
    }
    return m;
  }
  return patch(m, skin ? 'skin' : 'plain', { clear, region: skin, thin: skin ? .55 : 0 });
}

// Hair: two highlights that run across the strands (Marschner in short), light that shines through.
const HAIR_DIRECT = `
  float tl = dot( gStrand, directLight.direction ), tv = dot( gStrand, geometryViewDir );
  float sl = sqrt( max( 1. - tl * tl, 0. ) ), sv = sqrt( max( 1. - tv * tv, 0. ) );
  float cosD = sl * sv - tl * tv;                                    // around the strand
  float wide = clamp( dot( geometryNormal, directLight.direction ) * .6 + .4, 0., 1. );
  float t1 = tl + tv - .10, t2 = tl + tv + .13;
  float a1 = mix( 26., 9., material.roughness ), a2 = a1 * .42;
  float R = exp( -t1 * t1 * a1 * a1 * .5 ) * a1 * .055, TRT = exp( -t2 * t2 * a2 * a2 * .5 ) * a2 * .11;
  vec3 body = sqrt( max( material.diffuseColor, 0. ) );
  float back = pow( clamp( dot( geometryViewDir, -directLight.direction ), 0., 1. ), 4. );
  reflectedLight.directSpecular += directLight.color * gShadow * wide * ( vec3( R * .55 ) + body * TRT * 1.1 ) * ( .35 + .65 * vAo );
  reflectedLight.directDiffuse += directLight.color * ( mix( gShadow, 1., .12 ) * wide * mix( sl, 1., .35 ) + back * .55 * gShadow ) * diffuseBRDF;`;

function hairPatch(m) {
  m.onBeforeCompile = (s) => {
    s.uniforms.uLift = m.userData.uLift ||= { value: 0 };
    s.vertexShader = VERT_HEAD + need(need(s.vertexShader, '#include <begin_vertex>', '#include <begin_vertex>\n' + VERT_BODY), '#include <project_vertex>', LIFT);
    let f = s.fragmentShader, pars = C.lights_physical_pars_fragment, begin = C.lights_fragment_begin, maps = C.lights_fragment_maps;
    begin = begin.split(SHADOW).join('gShadow = ( directLight.visible && receiveShadow ) ?');
    begin = need(begin, 'vec3 geometryNormal = normal;', 'vec3 geometryNormal = normal;\ngStrand = normalize( vStrand + 1e-6 );');
    pars = need(pars, 'reflectedLight.directSpecular += irradiance * specularBRDF * material.multiScatteringCompensation;', '');
    pars = need(pars, 'reflectedLight.directDiffuse += irradiance * diffuseBRDF * ( 1.0 - F );', HAIR_DIRECT);
    maps = need(maps, 'radiance += iblRadiance;', `{ vec3 up = normalize( cross( cross( gStrand, geometryViewDir ), gStrand ) );
        radiance += getIBLRadiance( geometryViewDir, normalize( mix( geometryNormal, up, .55 ) ), clamp( material.roughness, .45, .8 ) ) * .5; }`);
    f = 'varying float vAo;\nvarying float vRegion;\nvarying vec3 vStrand;\nfloat gShadow = 1.;\nvec3 gStrand = vec3( 0., 1., 0. );\n' + f;
    s.vertexShader = 'attribute vec3 strand;\nvarying vec3 vStrand;\n' + s.vertexShader.replace(VERT_BODY, VERT_BODY + 'vStrand = normalMatrix * strand;\n');
    f = need(f, '#include <lights_physical_pars_fragment>', pars);
    f = need(f, '#include <lights_fragment_begin>', begin);
    f = need(f, '#include <lights_fragment_maps>', maps);
    s.fragmentShader = need(f, '#include <aomap_fragment>', '#include <aomap_fragment>\nreflectedLight.indirectDiffuse *= .85;\nreflectedLight.indirectSpecular *= .8;');
  };
  m.customProgramCacheKey = () => 'hm-hair';
  return m;
}

export function placeholder(kind, color) {
  const m = new THREE.MeshPhysicalMaterial({ color: lin(color || [.45, .29, .22]), roughness: .55, metalness: 0 });
  return patch(m, kind === 'skin' ? 'skin' : 'plain', { region: kind === 'skin', thin: kind === 'skin' ? .55 : 0 });
}
