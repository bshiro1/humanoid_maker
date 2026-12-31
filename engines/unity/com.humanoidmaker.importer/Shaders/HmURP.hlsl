#ifndef HM_URP
#define HM_URP
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
#if defined(LOD_FADE_CROSSFADE)
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/LODCrossFade.hlsl"
#endif

TEXTURE2D(_BaseMap); SAMPLER(sampler_BaseMap);
TEXTURE2D(_BumpMap); TEXTURE2D(_MaskMap); TEXTURE2D(_SpecularMap); TEXTURE2D(_ScatterMap); TEXTURE2D(_FoldNormal); TEXTURE2D(_FoldMask); TEXTURE2D(_EmissionMap);
CBUFFER_START(UnityPerMaterial)
#include "HmProperties.hlsl"
CBUFFER_END
#define HM_TEX(t, uv) SAMPLE_TEXTURE2D(t, sampler_BaseMap, uv)
#define HM_TEX_LOD(t, uv, l) SAMPLE_TEXTURE2D_LOD(t, sampler_BaseMap, uv, l)
#define HM_TEX_BIAS(t, uv, l) SAMPLE_TEXTURE2D_BIAS(t, sampler_BaseMap, uv, l)
#define HM_TEX_GRAD(t, uv, x, y) SAMPLE_TEXTURE2D_GRAD(t, sampler_BaseMap, uv, x, y)
#include "HmShading.hlsl"
#include "HmSurface.hlsl"

struct HmIn { float4 pos : POSITION; float3 n : NORMAL; float4 t : TANGENT; float2 uv : TEXCOORD0; UNITY_VERTEX_INPUT_INSTANCE_ID };
struct HmVar { float4 cs : SV_POSITION; float2 uv : TEXCOORD0; float3 ws : TEXCOORD1; float3 n : TEXCOORD2; float4 t : TEXCOORD3; float fog : TEXCOORD4; UNITY_VERTEX_INPUT_INSTANCE_ID UNITY_VERTEX_OUTPUT_STEREO };

HmVar HmVert(HmIn i)
{
    HmVar o = (HmVar)0;
    UNITY_SETUP_INSTANCE_ID(i); UNITY_TRANSFER_INSTANCE_ID(i, o); UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
    o.ws = TransformObjectToWorld(i.pos.xyz);
    o.cs = TransformWorldToHClip(o.ws);
    o.n = TransformObjectToWorldNormal(i.n);
    o.t = float4(TransformObjectToWorldDir(i.t.xyz), i.t.w * GetOddNegativeScale());
    o.uv = i.uv;
    o.fog = ComputeFogFactor(o.cs.z);
    return o;
}

float HmClip(HmVar i, float alpha)
{
#if defined(LOD_FADE_CROSSFADE)
    LODFadeCrossFade(i.cs);
#endif
#if defined(HM_CUT)
    // the picture keeps its coverage in the distance (importer), the edge of a hair is one pixel wide
    if (_AlphaToMaskAvailable != 0) { alpha = saturate((alpha - _Cutoff) / max(fwidth(alpha), 1e-4) + .5); clip(alpha - .01); }
    else { clip(alpha - _Cutoff); alpha = 1; }
#endif
    return alpha;
}

float4 HmFrag(HmVar i) : SV_Target
{
    UNITY_SETUP_INSTANCE_ID(i); UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
    float3 V = GetWorldSpaceNormalizeViewDir(i.ws);
    HmSurface s = HmRead(i.uv, i.ws, normalize(i.n), i.t, V);
    s.alpha = HmClip(i, s.alpha);
    float2 screen = GetNormalizedScreenSpaceUV(i.cs);
    float ssao = 1, ssaoDirect = 1;
#if defined(_SCREEN_SPACE_OCCLUSION) && !defined(HM_CLEAR) && !defined(HM_SOFT)
    AmbientOcclusionFactor f = GetScreenSpaceAmbientOcclusion(screen);
    ssao = f.indirectAmbientOcclusion; ssaoDirect = f.directAmbientOcclusion;
#endif
#if defined(_MAIN_LIGHT_SHADOWS_SCREEN)
    float4 sc = float4(screen, 0, 1);
#else
    float4 sc = TransformWorldToShadowCoord(i.ws);
#endif
    Light l = GetMainLight(sc, i.ws, half4(1, 1, 1, 1));
    float lit = 0;
#if defined(HM_SKIN)
    lit = l.shadowAttenuation;
  #if !defined(_MAIN_LIGHT_SHADOWS_SCREEN) && defined(MAIN_LIGHT_CALCULATE_SHADOWS)
    lit = MainLightRealtimeShadow(TransformWorldToShadowCoord(i.ws + l.direction * .02 - s.calmR * .012));   // the far side of an ear, seen from the lamp
  #endif
#endif
    s.lamp = min(_Lamp, .035);               // the sun is smaller than a lamp in a room
    float3 c = HmDirect(s, l.direction, l.color * l.distanceAttenuation * ssaoDirect, l.shadowAttenuation, lit);

    s.lamp = _Lamp;
    InputData inputData = (InputData)0;     // the light loop of Forward+ reads these two
    inputData.positionWS = i.ws; inputData.normalizedScreenSpaceUV = screen;
#if defined(_ADDITIONAL_LIGHTS)
    uint count = GetAdditionalLightsCount();
  #if defined(USE_CLUSTER_LIGHT_LOOP)
    #if USE_CLUSTER_LIGHT_LOOP
    for (uint d = 0; d < min(URP_FP_DIRECTIONAL_LIGHTS_COUNT, MAX_VISIBLE_LIGHTS); d++)
    {
        Light a = GetAdditionalLight(d, i.ws, half4(1, 1, 1, 1));
        c += HmDirect(s, a.direction, a.color * a.distanceAttenuation * ssaoDirect, a.shadowAttenuation, a.shadowAttenuation);
    }
    #endif
  #endif
    LIGHT_LOOP_BEGIN(count)
        Light a = GetAdditionalLight(lightIndex, i.ws, half4(1, 1, 1, 1));
        c += HmDirect(s, a.direction, a.color * a.distanceAttenuation * ssaoDirect, a.shadowAttenuation, a.shadowAttenuation);
    LIGHT_LOOP_END
#endif
    float3 mirror = GlossyEnvironmentReflection(reflect(-V, s.N), i.ws, s.rough, 1, screen);
#if defined(HM_SKIN)
    c += HmAmbient(s, SampleSH(s.calmR), SampleSH(s.calmB), mirror, ssao);
#else
    c += HmAmbient(s, 0, SampleSH(s.N), mirror, ssao) + s.glow;
#endif
    c = MixFog(c, i.fog);
#if defined(HM_CLEAR)
    if (s.wet > .5) return float4(c, 0);     // nothing but what it mirrors, added to what is behind: drawn with a small alpha the lamp in the eye would be a grey spot
    return float4(c, saturate(s.alpha + HmFresnel(saturate(dot(s.N, V)), s.f0) * .6));
#elif defined(HM_SOFT)
    return float4(c * s.alpha, s.alpha);
#else
    return float4(c, s.alpha);
#endif
}

// ---- depth, normals and shadows
float3 _LightDirection, _LightPosition;
HmVar HmShadowVert(HmIn i)
{
    HmVar o = HmVert(i);
#if defined(_CASTING_PUNCTUAL_LIGHT_SHADOW)
    float3 dir = normalize(_LightPosition - o.ws);
#else
    float3 dir = _LightDirection;
#endif
#if defined(HM_HAIR)
    o.ws -= o.n * .003;                  // locks lie on one another: the next one must not draw its ragged shadow on this one
#endif
    o.cs = ApplyShadowClamping(TransformWorldToHClip(ApplyShadowBias(o.ws, o.n, dir)));
    return o;
}
void HmHoles(HmVar i)
{
#if defined(LOD_FADE_CROSSFADE)
    LODFadeCrossFade(i.cs);
#endif
#if defined(HM_CUT) || defined(HM_SOFT)
    clip(HM_TEX(_BaseMap, i.uv).a * _BaseColor.a - _Cutoff);
#endif
}
float4 HmDepthFrag(HmVar i) : SV_Target { HmHoles(i); return i.cs.z; }
float4 HmNormalFrag(HmVar i, bool front : SV_IsFrontFace) : SV_Target { HmHoles(i); return float4(NormalizeNormalPerPixel(front ? i.n : -i.n), 0); }
#endif
