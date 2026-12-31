// Reads the pictures of a material. Included by both pipelines after they declared the textures (HM_TEX, HM_TEX_LOD, HM_TEX_GRAD).
#ifndef HM_SURFACE
#define HM_SURFACE

float3 HmUnpack(float4 p, float k)
{
#if defined(UNITY_NO_DXT5nm)
    float3 n = p.xyz * 2 - 1;
#else
    p.a *= p.r;                          // DXT5nm keeps x in alpha, BC5 in red
    float3 n = float3(p.ag * 2 - 1, 0);
    n.z = sqrt(saturate(1 - dot(n.xy, n.xy)));
#endif
    n.xy *= k;
    return normalize(n);
}

#if defined(HM_SKIN)
float3 HmCalm(float2 uv, float level, float fold)
{
    float3 n = HmUnpack(HM_TEX_LOD(_BumpMap, uv, level), _BumpScale);
    if (_Folds > .5) n = normalize(lerp(n, HmUnpack(HM_TEX_LOD(_FoldNormal, uv, level), _BumpScale), fold));
    return n;
}
#endif

#if defined(HM_HAIR)
float HmDice(float2 p) { return frac(sin(dot(p, float2(12.9898, 78.233))) * 43758.5453); }
float HmThread(float k, float y)
{
    y += frac(k * .618);
    float m = floor(y);
    return lerp(HmDice(float2(k, m)), HmDice(float2(k, m + 1)), smoothstep(0, 1, y - m));
}
// threads of light and shade that begin and end along the hair: the finest are as thin as a pixel, every coarser kind is weaker, so that hair looks combed from far and near
float HmStrands(float2 uv, float px)
{
    float fit = log2(max(1.4 / max(90 * px, 1e-6), 1)), sum = 0, weight = 0;
    for (int i = 0; i < 5; i++)
    {
        float j = floor(fit) + 1 - i, d = fit - j, w = j < 0 ? 0 : smoothstep(-1, 0, d) * exp2(-.7 * max(d, 0));
        float x = uv.x * 90 * exp2(j) + sin(uv.y * (9 + 4 * j) + j * 2.1) * (.6 + .3 * j), k = floor(x), y = uv.y * 16 + j * 57;
        sum += (lerp(HmThread(k, y), HmThread(k + 1, y), smoothstep(0, 1, x - k)) * 2 - 1) * w;
        weight += w * w;
    }
    sum *= 1.6 / sqrt(max(weight, 1e-4));
    return sum / (1 + .5 * abs(sum)) * saturate(2 - 180 * px);
}
#endif

HmSurface HmRead(float2 uv, float3 ws, float3 N, float4 tangent, float3 V)
{
    HmSurface s = (HmSurface)0;
    float3 T = normalize(tangent.xyz), B = cross(N, T) * tangent.w;     // B runs up the picture. Hair: a lock is lit like the head it lies on, whichever side of the card one sees, so N is never turned round
    float2 ux = ddx(uv), uy = ddy(uv), at = uv;
    float3 vx = ddx(ws), vy = ddy(ws);
    float metres = sqrt((dot(vx, vx) + dot(vy, vy)) / max(dot(ux, ux) + dot(uy, uy), 1e-12));       // size of the whole picture on this part of the body
#if defined(HM_EYE)
    // the iris lies behind a clear dome that bends the view
    float2 d = uv - .5;
    float iris = _Iris * metres, r = length(d) / _Iris;
    s.inside = 1 - smoothstep(.96, 1.02, r);
    s.across = T; s.up = B; s.facing = N; s.gather = _Gather;
    if (s.inside > 0 && _Dome > 0)
    {
        float h = _Dome * iris, big = (iris * iris + h * h) / (2 * h);
        float3 middle = ws - (T * d.x + B * d.y) * metres, ball = middle + N * (h - big), from = ws - ball;
        float b = dot(from, V), c = dot(from, from) - big * big;
        float3 front = ws + V * (sqrt(max(b * b - c, 0)) - b), ray = refract(-V, normalize(front - ball), 1 / 1.336);
        float3 hit = front + ray * (dot(middle - front, N) / min(dot(ray, N), -.05)) - middle;
        float2 bent = float2(dot(hit, T), dot(hit, B)) / metres;
        at = .5 + lerp(d, bent * min(1, _Iris * .995 / max(length(bent), 1e-5)), s.inside);
    }
    s.place = (at - .5) / _Iris;
    float4 c = HM_TEX_GRAD(_BaseMap, at, ux, uy) * _BaseColor;
    c.rgb *= lerp(1, _Depth, s.inside) * (1 - .55 * smoothstep(.86, 1, r) * (1 - smoothstep(1, 1.16, r)));   // the iris lies deep, and its edge runs softly into the white
    s.glow = HM_TEX_GRAD(_EmissionMap, at, ux, uy).rgb * _EmissionColor.rgb;
    float3 n = HmUnpack(HM_TEX_GRAD(_BumpMap, at, ux, uy), _BumpScale);
#else
    float4 c = HM_TEX(_BaseMap, uv) * _BaseColor;
    float3 n = HmUnpack(HM_TEX(_BumpMap, uv), _BumpScale);
#endif
    s.albedo = c.rgb; s.alpha = c.a; s.V = V;
#if defined(HM_SOFT)
    if (_Fine < .5) s.alpha = 1 - pow(1 - saturate(c.a), 1.7);  // one layer of cards stands for several rows of brows and lashes
#endif
    float4 m = HM_TEX(_MaskMap, uv);
    s.rough = clamp(1 - m.a * _Smoothness, .03, 1);
    s.ao = lerp(1, m.g, _Occlusion);
#if defined(HM_SKIN)
    s.f0 = .034 * lerp(1, HM_TEX(_SpecularMap, uv).a, _HasSpecular) * _Specular;   // the refraction index of skin is 1.4
    float fold = 0;
    if (_Folds > .5)
    {
        fold = saturate(dot(HM_TEX(_FoldMask, uv), uv.x > .5 ? _FoldLeft : _FoldRight)) * _FoldStrength;
        n = normalize(lerp(n, HmUnpack(HM_TEX(_FoldNormal, uv), _BumpScale), fold));
    }
    float2 size = _BumpMap_TexelSize.zw;
    float mm = 1000 * metres / max(size.x, 1), own = .5 * log2(max(max(dot(ux * size, ux * size), dot(uy * size, uy * size)), 1e-9));   // millimetres of skin per point of the picture; the level this pixel would read anyway
    float3 level = max(log2(float3(1.4, 1, .8) * max(_Scatter / 1.3, .05) / max(mm, 1e-4)), max(own, 0));
    float3 q = HmCalm(uv, level.r, fold); s.calmR = normalize(q.x * T + q.y * B + q.z * N);
    q = HmCalm(uv, level.g, fold); s.calmG = normalize(q.x * T + q.y * B + q.z * N);
    q = HmCalm(uv, level.b, fold); s.calmB = normalize(q.x * T + q.y * B + q.z * N);
    float3 x = HM_TEX(_ScatterMap, uv).rgb;                     // curvature / 200 per metre, thickness / 30 mm, share of the radius
    s.spread = _ScatterRadius.rgb * .001 * (x.r * 200) * x.b * _Scatter;
    s.through = exp(-x.g * 30 / max(_ScatterRadius.rgb * 3, .01)) * _Translucency * (x.g < .999);
#elif defined(HM_HAIR)
    float px = length(float2(ux.x, uy.x));
    float2 spot = float2(uv.x, 1 - uv.y);                       // counted from the upper left, where the picture of a head of hair holds scalp, brows, lashes and beard
    bool corner = _Atlas > .5 && spot.x < .68 && spot.y < .46, scalp = spot.x < .4 && spot.y < .4, beard = spot.x > .4 && spot.y < .28;
    s.lot = corner && !beard ? 0 : HmStrands(uv, px) * clamp(.4 * log2(max(px * _BaseMap_TexelSize.z, 1)), .35, 1);       // close by, the picture has hairs of its own
    s.polish = corner && !scalp ? .35 : 1;                      // hairs of beards and brows are coarse and lie less in line
    float side = n.x;
    if (_Atlas > .5 && !corner)                                 // a lock. From close by the single hairs of the picture look like string: the threads of HmStrands are finer
    {
        c.rgb = lerp(c.rgb, HM_TEX_BIAS(_BaseMap, uv, 3).rgb * _BaseColor.rgb, .6);
        n.xy *= .35;
    }
    s.stain = _Atlas > .5 ? saturate(c.rgb * 2.5) : c.rgb;      // colour of one hair: the file darkens it, because in a head of hair every hair stands in the shade of others
    s.leak = s.stain * .2; s.dim = .8;
    s.albedo = s.stain * .92;
    if (_Atlas > .5)                                            // light wanders from hair to hair: blond and red hair get deeper by it (measured in traced pictures of 13 colours)
    {
        float top = max(max(s.stain.r, s.stain.g), max(s.stain.b, 1e-4));
        s.albedo = pow(max(s.stain, 1e-5), .8) * pow(max(s.stain, 1e-4) / top, .39 * saturate((top - .05) * 4) * saturate((s.stain.g - s.stain.b) / top * 8)) * .3;
        s.ao = lerp(s.ao, 1, .2 + .7 * smoothstep(.02, .5, top)); s.dim = .24;       // and it goes through pale hair
    }
    s.albedo *= 1 + .3 * s.lot;
    s.gloss = _Specular * 2.3;
    s.through = _Translucency * 1.3;
    s.T = normalize(-B * _Way + N * s.lot * _Spread + T * side * .25);  // the root is at the top of the picture, in the picture of fur at the bottom
#elif defined(HM_EYE)
    s.f0 = .025 * (1 - s.inside);
    s.rough = max(s.rough, .12);
#else
    s.f0 = _Wet > 0 ? .025 : .04 * _Specular;
    s.wet = _Wet; s.lamp = _Lamp; s.lids = _Lids;
#endif
    s.N = normalize(n.x * T + n.y * B + n.z * N);
    float3 dx = ddx(s.N), dy = ddy(s.N);                        // glitter of tiny relief far away becomes roughness
    s.pixel = sqrt(max(dot(dx, dx), dot(dy, dy)));
    float a = s.rough * s.rough;
    s.rough = sqrt(sqrt(saturate(a * a + min(.5 * (dot(dx, dx) + dot(dy, dy)), .18))));
    return s;
}

// light from everywhere: along the smooth and the sharp normal; mirror = blurred reflection
float3 HmAmbient(HmSurface s, float3 shSoft, float3 shSharp, float3 mirror, float screenAO)
{
    float ao = min(s.ao, screenAO), nv = saturate(dot(s.N, s.V));
#if defined(HM_CLEAR)
    if (s.wet > .5) return mirror * HmEnv(s.f0, s.rough, nv) * s.wet * (1 - s.lids * smoothstep(.35, .85, reflect(-s.V, s.N).y));     // the upper lid and its lashes hide the sky from the eye
    return mirror * HmEnv(s.f0, s.rough, nv) + shSharp * s.albedo * s.alpha;
#elif defined(HM_HAIR)
    return shSharp * s.albedo * ao + mirror * HmEnv(.002, max(s.rough, .55), .7) * .15 * ao * s.polish * sqrt(max(s.stain, 0));
#elif defined(HM_EYE)
    return shSharp * s.albedo * ao + mirror * HmEnv(s.f0, s.rough, nv) * (1 - s.inside) * ao;
#else
    float3 light = float3(shSoft.r, .5 * (shSoft.g + shSharp.g), shSharp.b);
    float3 bounce = pow(max(ao, .001), float3(.62, .88, 1));    // light in a corner of flesh is redder, not grey
    float hide = saturate(pow(nv + ao, exp2(-16 * s.rough - 1)) - 1 + ao);
    return light * s.albedo * bounce + mirror * HmEnv(s.f0, s.rough, nv) * hide * lerp(.35, 1, smoothstep(0, .45, nv));      // seen flat along the cheek, skin mirrors mostly other skin and down, not the open sky
#endif
}
#endif
