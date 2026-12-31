#ifndef HM_BUILTIN
#define HM_BUILTIN
#include "UnityCG.cginc"
#include "Lighting.cginc"
#include "AutoLight.cginc"
UNITY_DECLARE_TEX2D(_BaseMap);
UNITY_DECLARE_TEX2D_NOSAMPLER(_BumpMap); UNITY_DECLARE_TEX2D_NOSAMPLER(_MaskMap); UNITY_DECLARE_TEX2D_NOSAMPLER(_SpecularMap); UNITY_DECLARE_TEX2D_NOSAMPLER(_ScatterMap);
UNITY_DECLARE_TEX2D_NOSAMPLER(_FoldNormal); UNITY_DECLARE_TEX2D_NOSAMPLER(_FoldMask); UNITY_DECLARE_TEX2D_NOSAMPLER(_EmissionMap);
#include "HmProperties.hlsl"
#define HM_TEX(t, uv) UNITY_SAMPLE_TEX2D_SAMPLER(t, _BaseMap, uv)
#define HM_TEX_LOD(t, uv, l) UNITY_SAMPLE_TEX2D_SAMPLER_LOD(t, _BaseMap, uv, l)
#define HM_TEX_BIAS(t, uv, l) t.SampleBias(sampler_BaseMap, uv, l)
#define HM_TEX_GRAD(t, uv, x, y) t.SampleGrad(sampler_BaseMap, uv, x, y)
#include "HmShading.hlsl"
#include "HmSurface.hlsl"

struct HmVar { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; float3 ws : TEXCOORD1; float3 n : TEXCOORD2; float4 t : TEXCOORD3; UNITY_FOG_COORDS(4) UNITY_SHADOW_COORDS(5) UNITY_VERTEX_OUTPUT_STEREO };
HmVar HmVert(appdata_full v)
{
    HmVar o; UNITY_SETUP_INSTANCE_ID(v); UNITY_INITIALIZE_OUTPUT(HmVar, o); UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
    o.pos = UnityObjectToClipPos(v.vertex); o.ws = mul(unity_ObjectToWorld, v.vertex).xyz; o.uv = v.texcoord.xy;
    o.n = UnityObjectToWorldNormal(v.normal); o.t = float4(UnityObjectToWorldDir(v.tangent.xyz), v.tangent.w * unity_WorldTransformParams.w);
    UNITY_TRANSFER_FOG(o, o.pos); UNITY_TRANSFER_SHADOW(o, v.texcoord1.xy);
    return o;
}
float4 HmFrag(HmVar i) : SV_Target
{
    float3 V = normalize(UnityWorldSpaceViewDir(i.ws));
    HmSurface s = HmRead(i.uv, i.ws, normalize(i.n), i.t, V);
#if defined(HM_CUT)
    s.alpha = saturate((s.alpha - _Cutoff) / max(fwidth(s.alpha), 1e-4) + .5); clip(s.alpha - .01);
#endif
    UNITY_LIGHT_ATTENUATION(atten, i, i.ws);
    float3 L = normalize(UnityWorldSpaceLightDir(i.ws) + 1e-6);
    s.lamp = _WorldSpaceLightPos0.w > .5 ? _Lamp : min(_Lamp, .035);     // the sun is smaller than a lamp in a room
    s.leak *= 1 - _WorldSpaceLightPos0.w;    // for lamps in a room the falloff is part of the shadow
    float3 c = HmDirect(s, L, _LightColor0.rgb, atten, atten);
#if defined(UNITY_PASS_FORWARDBASE)
    float4 probe = UNITY_SAMPLE_TEXCUBE_LOD(unity_SpecCube0, reflect(-V, s.N), s.rough * (1.7 - .7 * s.rough) * 6);
    float3 mirror = DecodeHDR(probe, unity_SpecCube0_HDR);
  #if defined(HM_SKIN)
    c += HmAmbient(s, max(0, ShadeSH9(float4(s.calmR, 1))), max(0, ShadeSH9(float4(s.calmB, 1))), mirror, 1);
  #else
    c += HmAmbient(s, 0, max(0, ShadeSH9(float4(s.N, 1))), mirror, 1) + s.glow;
  #endif
#endif
    UNITY_APPLY_FOG(i.fogCoord, c);
#if defined(HM_CLEAR)
    if (s.wet > .5) return float4(c, 0);     // nothing but what it mirrors, added to what is behind
    return float4(c, saturate(s.alpha + HmFresnel(saturate(dot(s.N, V)), s.f0) * .6));
#elif defined(HM_SOFT)
    return float4(c * s.alpha, s.alpha);
#else
    return float4(c, s.alpha);
#endif
}
struct HmShadow { V2F_SHADOW_CASTER; float2 uv : TEXCOORD1; };
HmShadow HmShadowVert(appdata_base v)
{
#if defined(HM_HAIR)
    v.vertex.xyz -= v.normal * .003;     // locks lie on one another: the next one must not draw its ragged shadow on this one
#endif
    HmShadow o; TRANSFER_SHADOW_CASTER_NORMALOFFSET(o) o.uv = v.texcoord.xy; return o;
}
float4 HmShadowFrag(HmShadow i) : SV_Target
{
#if defined(HM_CUT) || defined(HM_SOFT)
    clip(HM_TEX(_BaseMap, i.uv).a * _BaseColor.a - _Cutoff);
#endif
    SHADOW_CASTER_FRAGMENT(i)
}
#endif
