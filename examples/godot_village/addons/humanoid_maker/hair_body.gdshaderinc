float dice(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }

float thread(float k, float y) {
	y += fract(k * 0.618);
	float m = floor(y);
	return mix(dice(vec2(k, m)), dice(vec2(k, m + 1.0)), smoothstep(0.0, 1.0, y - m));
}

float strands(vec2 uv, float px) {	// threads of light and shade that begin and end along the hair: the finest are as thin as a pixel, every coarser kind is weaker, so hair looks combed from far and near
	float fit = log2(max(1.4 / max(90.0 * px, 1e-4), 1.0)), sum = 0.0, weight = 0.0;
	for (int i = 0; i < 5; i++) {
		float j = floor(fit) + 1.0 - float(i), d = fit - j, w = smoothstep(-1.0, 0.0, d) * exp2(-0.7 * max(d, 0.0));
		if (j < 0.0) break;
		float x = uv.x * 90.0 * exp2(j) + sin(uv.y * (9.0 + 4.0 * j) + j * 2.1) * (0.6 + 0.3 * j), k = floor(x), y = uv.y * 16.0 + j * 57.0;
		sum += (mix(thread(k, y), thread(k + 1.0, y), smoothstep(0.0, 1.0, x - k)) * 2.0 - 1.0) * w;
		weight += w * w;
	}
	sum *= 1.6 / sqrt(max(weight, 1e-4));
	return sum / (1.0 + 0.5 * abs(sum)) * clamp(2.0 - 180.0 * px, 0.0, 1.0);
}

void fragment() {
	vec4 c = texture(colour, UV) * tint;
	vec3 o = texture(orm, UV).rgb, n = texture(relief, UV).xyz;
	if (!FRONT_FACING) NORMAL = -NORMAL;	// a lock is lit like the head of hair it lies on, whichever side of the card one sees
	bool corner = atlas && UV.x < 0.68 && UV.y < 0.46, scalp = UV.x < 0.4 && UV.y < 0.4, beard = UV.x > 0.4 && UV.y < 0.28;	// here the picture holds scalp, brows, lashes and beard
	bool lock = atlas && !corner;
	if (lock) c.rgb = mix(c.rgb, texture(colour, UV, 3.0).rgb * tint.rgb, 0.6);	// from close by the single hairs of the picture look like string: the threads below are finer
	float px = length(vec2(dFdx(UV.x), dFdy(UV.x)));
	lot = corner && !beard ? 0.0 : strands(UV, px) * clamp(0.4 * log2(max(px * float(textureSize(colour, 0).x), 1.0)), 0.35, 1.0);	// close by, the picture has hairs of its own
	polish = corner && !scalp ? 0.35 : 1.0;	// hairs of beards and brows are coarse and lie less in line
	stain = min(c.rgb / shade, vec3(1.0));	// colour of one hair
	float top = max(max(stain.r, stain.g), max(stain.b, 1e-4)), light = smoothstep(0.02, 0.5, top);
	float rich = 0.39 * clamp((top - 0.05) * 4.0, 0.0, 1.0) * clamp((stain.g - stain.b) / top * 8.0, 0.0, 1.0);	// light wanders from hair to hair: blond and red hair get deeper by it (measured in traced pictures of 13 colours)
	ALBEDO = (shade > 0.9 ? stain * 0.92 : pow(stain, vec3(0.8)) * pow(max(stain, vec3(1e-4)) / top, vec3(rich)) * 0.3) * (1.0 + 0.3 * lot);
	along = normalize(-BINORMAL * way + NORMAL * lot * spread + TANGENT * (n.x * 2.0 - 1.0) * 0.25);
	NORMAL_MAP = n; NORMAL_MAP_DEPTH = lock ? 0.35 : 1.0;
	AO = mix(o.r, 1.0, atlas ? 0.2 + 0.7 * light : 0.0); AO_LIGHT_AFFECT = atlas ? 0.24 : 0.8;	// light goes through pale hair
	ROUGHNESS = o.g; SPECULAR = 0.05 * polish; ANISOTROPY = -0.6;
	ALPHA = c.a;
	CUT
}

void light() {
	float nl = dot(NORMAL, LIGHT), tl = dot(along, LIGHT);
	float soft = mix(clamp((nl + 0.45) / 2.1, 0.0, 1.0), sqrt(max(1.0 - tl * tl, 0.0)) * clamp(nl * 1.2 + 0.35, 0.0, 1.0), 0.4);
	vec3 lit = LIGHT_IS_DIRECTIONAL ? mix(stain * 0.2, vec3(1.0), ATTENUATION) : vec3(ATTENUATION);	// light that has gone through other hair is not gone, it takes the colour of the hair
	DIFFUSE_LIGHT += soft * lit * LIGHT_COLOR / PI;
	SPECULAR_LIGHT += hair_shine(along, LIGHT, VIEW, stain, 0.0) * smoothstep(-0.35, 0.25, nl) * (1.0 + 0.6 * lot) * polish * lit * LIGHT_COLOR * SPECULAR_AMOUNT;
}
