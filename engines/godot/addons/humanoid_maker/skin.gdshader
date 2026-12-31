shader_type spatial;
// Skin of Humanoid Maker: Godot's own light under the skin (Forward+), softer red shadows everywhere, folds that follow the expression.
render_mode blend_mix, depth_draw_opaque, cull_back, diffuse_burley, specular_schlick_ggx;
uniform sampler2D colour : source_color, filter_linear_mipmap_anisotropic;
uniform vec4 tint : source_color = vec4(1.0);
uniform sampler2D relief : hint_normal, filter_linear_mipmap_anisotropic;
uniform float relief_strength = 1.0;
uniform sampler2D orm : hint_default_white, filter_linear_mipmap_anisotropic;
uniform sampler2D scatter : hint_default_white, filter_linear_mipmap;	// curvature / 200 per metre, thickness / 30 mm, share of the radius
uniform vec3 radius = vec3(2.3, 0.9, 0.5);	// millimetres
uniform float softness : hint_range(0.0, 2.0) = 0.5;	// more, and the face looks like wax
uniform float shine : hint_range(0.0, 1.0) = 0.46;
uniform bool folds = false;
uniform sampler2D fold_relief : hint_normal, filter_linear_mipmap_anisotropic;
uniform sampler2D fold_mask : hint_default_black, filter_linear_mipmap;
instance uniform vec4 fold_left = vec4(0.0);
instance uniform vec4 fold_right = vec4(0.0);
varying vec3 spread;
varying vec3 through;
varying vec3 calm_red;	// light that has travelled under the skin sees no pores: the deeper a colour goes, the smoother its surface
varying vec3 calm_green;
varying vec3 calm_blue;

vec3 bump(vec2 uv, float level, float fold) {
	vec2 n = textureLod(relief, uv, level).xy;
	if (folds) n = mix(n, textureLod(fold_relief, uv, level).xy, fold);
	n = n * 2.0 - 1.0;
	return vec3(n, sqrt(max(1.0 - dot(n, n), 0.0)));
}

void fragment() {
	vec3 o = texture(orm, UV).rgb, s = texture(scatter, UV).rgb;
	ALBEDO = texture(colour, UV).rgb * tint.rgb;
	ROUGHNESS = o.g; AO = o.r; AO_LIGHT_AFFECT = 0.25; SPECULAR = shine;
	vec3 n = texture(relief, UV).xyz;
	float fold = 0.0;
	if (folds) {
		fold = clamp(dot(texture(fold_mask, UV), UV.x > 0.5 ? fold_left : fold_right), 0.0, 1.0);
		n = mix(n, texture(fold_relief, UV).xyz, fold);
	}
	NORMAL_MAP = n; NORMAL_MAP_DEPTH = relief_strength;
	vec2 size = vec2(textureSize(relief, 0)), ux = dFdx(UV) * size, uy = dFdy(UV) * size;
	vec3 vx = dFdx(VERTEX), vy = dFdy(VERTEX);
	float across = max(dot(ux, ux), dot(uy, uy)), own = 0.5 * log2(max(across, 1e-9));	// the level this pixel would read anyway
	float mm = 1000.0 * sqrt((dot(vx, vx) + dot(vy, vy)) / max(dot(ux, ux) + dot(uy, uy), 1e-9));	// millimetres of skin per point of the picture
	vec3 level = max(log2(vec3(1.4, 1.0, 0.8) * max(softness * 2.0, 0.05) / max(mm, 1e-4)), vec3(max(own, 0.0)));
	mat3 to_view = mat3(TANGENT, BINORMAL, NORMAL);
	calm_red = normalize(mix(NORMAL, to_view * bump(UV, level.r, fold), relief_strength));
	calm_green = normalize(mix(NORMAL, to_view * bump(UV, level.g, fold), relief_strength));
	calm_blue = normalize(mix(NORMAL, to_view * bump(UV, level.b, fold), relief_strength));
	SSS_STRENGTH = 0.18 * softness * s.b;
	spread = radius * 0.001 * s.r * 200.0 * s.b * softness;
	through = exp(-s.g * 30.0 / (radius * 3.0)) * 0.6 * step(s.g, 0.998);
}

void light() {
	float nl = dot(NORMAL, LIGHT);
	vec3 under = vec3(dot(calm_red, LIGHT), dot(calm_green, LIGHT), dot(calm_blue, LIGHT));
	vec3 c = under * exp(-0.5 * spread * spread);
	vec3 soft = max(0.5 * (c + sqrt(c * c + 0.64 * spread * spread)) - 0.02 * spread * spread, 0.0);
	DIFFUSE_LIGHT += (soft + through * clamp(0.2 - 0.8 * under, 0.0, 1.0)) * ATTENUATION * LIGHT_COLOR / PI;
	vec3 h = normalize(LIGHT + VIEW);
	float nh = max(dot(NORMAL, h), 0.0), nv = max(dot(NORMAL, VIEW), 1e-3), k = max(nl, 0.0);
	for (int i = 0; i < 2; i++) {	// a dull and an oily shine
		float a = max(ROUGHNESS * ROUGHNESS, 0.004) * (i == 0 ? 1.0 : 0.4), q = nh * nh * (a * a - 1.0) + 1.0;
		float f = 0.028 + 0.972 * pow(1.0 - max(dot(VIEW, h), 0.0), 5.0);
		SPECULAR_LIGHT += (i == 0 ? 0.85 : 0.15) * a * a / (PI * q * q) * 0.5 / max(mix(2.0 * k * nv, k + nv, a), 1e-3) * f * k * ATTENUATION * LIGHT_COLOR * shine * 2.85 * SPECULAR_AMOUNT;
	}
}
