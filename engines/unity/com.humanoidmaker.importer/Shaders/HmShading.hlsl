// Light on skin, eyes, hair and clear things. Pure mathematics without a render pipeline: HmURP.hlsl and HmBuiltin.hlsl feed it.
#ifndef HM_SHADING
#define HM_SHADING
#define HM_PI 3.14159265                // lamps of Unity are measured without the pi that a shine needs

struct HmSurface
{
    float3 albedo, N, T, V;             // T: direction of the hairs, from the root to the tip
    float rough, f0, ao, alpha;
    float3 calmR, calmG, calmB;         // skin: the surface as the light sees it that has travelled under it. The deeper a colour goes, the smoother: only the shine sees every pore
    float3 spread;                      // skin: angle over which light spreads, radius / radius of curvature, per colour
    float3 through;                     // skin: share of light that comes out on the other side; hair: glow with the lamp behind
    float3 stain, glow;                 // hair: its colour before the light has wandered; eye: light of its own
    float lot, gloss, polish;           // hair: every strand is a little lighter or darker and shines a little elsewhere; hairs of beards and brows shine less
    float3 leak;                        // hair: light that has gone through other hair is not gone, it takes the colour of the hair
    float dim;                          // hair: how far the occlusion of the picture darkens the light of lamps
    float3 across, up, facing;          // eye: the plane of the iris
    float2 place;                       // eye: -1 to 1 across the iris
    float inside, gather;               // eye: 1 on the iris; light that comes in on one side brightens the other
    float wet, lamp, pixel, lids;       // clear front of the eye: how large a lamp is in it (radians), how far the normal turns in one pixel, how much of the sky the lid hides
};

float HmGGX(float nh, float a) { float a2 = a * a, d = nh * nh * (a2 - 1) + 1; return a2 / max(HM_PI * d * d, 1e-7); }
float HmVis(float nl, float nv, float a) { return .5 / max(lerp(2 * nl * nv, nl + nv, a), 1e-4); }
float HmFresnel(float c, float f0) { return f0 + (1 - f0) * pow(1 - saturate(c), 5); }

// Light falling on a bent translucent surface: a clamped cosine smeared over the angle s. Closed form of what others read from a picture.
float3 HmWrap(float3 nl, float3 s)
{
    float3 c = nl * exp(-.5 * s * s);
    return .5 * (c + sqrt(c * c + .64 * s * s)) - .02 * s * s;
}

// specular light of one lamp, already multiplied by the cosine
float HmSpecular(HmSurface s, float3 L, float rough)
{
    float3 H = normalize(L + s.V);
    float nl = saturate(dot(s.N, L)), nv = saturate(abs(dot(s.N, s.V))) + 1e-4, nh = saturate(dot(s.N, H)), a = max(rough * rough, .002);
    return HM_PI * HmGGX(nh, a) * HmVis(nl, nv, a) * HmFresnel(dot(s.V, H), s.f0) * nl;
}

// Every hair is a clear thread: light is mirrored on it (pale shine, a little nearer to the root), passes through it (glow with the lamp behind)
// and comes back out of it (second shine in the colour of the hair, nearer to the tip).
float HmBell(float width, float x) { return exp(-.5 * x * x / (width * width)) / (2.5066 * width); }
float HmMirror(float c) { return .0465 + .9535 * pow(1 - saturate(c), 5); }
float3 HmHair(float3 t, float3 l, float3 v, float3 dye, float gloss, float3 glow)
{
    dye = max(dye, 1e-4);
    float sl = clamp(dot(t, l), -1, 1), sv = clamp(dot(t, v), -1, 1), vl = dot(v, l);
    float cd = max(cos(.5 * abs(asin(sv) - asin(sl))), .02);
    float3 lp = l - sl * t, vp = v - sv * t;
    float cp = dot(lp, vp) / sqrt(dot(lp, lp) * dot(vp, vp) + 1e-4), ch = sqrt(saturate(.5 + .5 * cp));
    const float w = .29 * .29;          // roughness along a hair
    float n = 1.19 / cd + .36 * cd, sum = sl + sv;
    float back = HmBell(max(w * 1.414 * ch, .02), sum + .07) * .25 * ch * HmMirror(sqrt(saturate(.5 + .5 * vl)));
    float a = 1 / n, h = ch * (1 + a * (.6 - .8 * cp)), f = 1 - HmMirror(cd * sqrt(saturate(1 - h * h)));
    float3 thru = HmBell(w * .5 + .03, sum - .035) * exp(-3.65 * cp - 3.98) * f * f * pow(dye, .5 * sqrt(max(1 - h * a * h * a, 0)) / cd);
    f = HmMirror(cd * .5);
    float3 inner = HmBell(w * 2, sum - .14) * exp(17 * cp - 16.78) * (1 - f) * (1 - f) * f * pow(dye, .8 / cd);
    return back * gloss * .42 + thru * glow + inner * gloss * 1.3;
}

// light: colour times falloff. shadow: 0 to 1. lit: how much light reaches the far side of thin parts
float3 HmDirect(HmSurface s, float3 L, float3 light, float shadow, float lit)
{
#if defined(HM_HAIR)
    float nl = dot(s.N, L), tl = dot(s.T, L), shade = lerp(1, s.ao, s.dim);
    float soft = lerp(saturate((nl + .45) / 2.1), sqrt(saturate(1 - tl * tl)) * saturate(nl * 1.2 + .35), .4);
    float3 shine = HmHair(s.T, L, s.V, s.stain, s.gloss, s.through) * HM_PI * smoothstep(-.35, .25, nl) * (1 + .6 * s.lot) * s.polish;
    return (s.albedo * soft + shine) * shade * light * lerp(s.leak, 1, shadow);
#elif defined(HM_EYE)
    float nl = dot(s.N, L);
    float3 white = max((nl + float3(.35, .22, .18)) / float3(1.35, 1.22, 1.18), 0);                // light creeps around under the white of the eye
    float2 side = float2(dot(L, s.across), dot(L, s.up));
    float ring = saturate(dot(s.N, normalize(L + s.facing * .45))) * clamp(1 - s.gather * dot(s.place, side), .25, 2.2) * smoothstep(-.25, .2, dot(s.facing, L)); // the dome turns light towards the iris
    return (s.albedo * lerp(white, ring, s.inside) + (1 - s.inside) * HmSpecular(s, L, s.rough)) * light * shadow;
#elif defined(HM_CLEAR)
    if (s.wet > .5)                     // the lamp as a small round picture of itself: a mere point would be lost between two pixels
    {
        float nh = saturate(dot(s.N, normalize(L + s.V))), edge = max(s.lamp * s.pixel, s.lamp * s.lamp * .18), disc = smoothstep(cos(s.lamp) - edge, cos(s.lamp) + edge, nh);
        return disc * s.wet * smoothstep(0, .1, dot(s.N, L)) * light * shadow;
    }
    return (HmSpecular(s, L, s.rough) + s.albedo * s.alpha * saturate(dot(s.N, L) * .6 + .4)) * light * shadow;
#else
    float3 under = float3(dot(s.calmR, L), dot(s.calmG, L), dot(s.calmB, L));
    float3 sh = pow(saturate(shadow), lerp(1, float3(.55, .88, 1), saturate(s.spread * 8)));       // red creeps into the edge of a shadow
    float3 diffuse = max(HmWrap(under, s.spread), 0) * sh + s.through * saturate(.2 - .8 * under) * lit;
    float spec = .85 * HmSpecular(s, L, s.rough) + .15 * HmSpecular(s, L, s.rough * .63);           // skin has a dull and an oily shine
    return (s.albedo * diffuse + spec * saturate(s.ao * 1.4) * shadow) * light;
#endif
}

// How much of the surroundings a surface mirrors (Karis' approximation)
float HmEnv(float f0, float rough, float nv)
{
    float4 r = rough * float4(-1, -.0275, -.572, .022) + float4(1, .0425, 1.04, -.04);
    float a = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    return f0 * (-1.04 * a + r.z) + 1.04 * a + r.w;
}
#endif
