shader_type spatial;
// Eyeball of Humanoid Maker: the iris lies behind a clear dome that bends the view and gathers the light on the far side; the white is soft and shaded by the lids.
render_mode blend_mix, depth_draw_opaque, cull_back, diffuse_burley, specular_schlick_ggx;
uniform sampler2D colour : source_color, filter_linear_mipmap_anisotropic;
uniform vec4 tint : source_color = vec4(1.0);
uniform sampler2D relief : hint_normal, filter_linear_mipmap_anisotropic;
uniform sampler2D orm : hint_default_white, filter_linear_mipmap;
uniform sampler2D glow : source_color, hint_default_black, filter_linear_mipmap;
uniform vec3 glow_tint = vec3(0.0);
uniform float iris : hint_range(0.0, 0.5) = 0.25;	// its size in the picture
uniform float dome : hint_range(0.0, 1.0) = 0.42;	// height of the clear dome, of the size of the iris
uniform float depth : hint_range(0.0, 1.0) = 0.68;	// how much light reaches the iris
uniform float gather : hint_range(0.0, 2.0) = 0.9;	// light that comes in on one side brightens the other
varying vec2 place;	// -1 to 1 across the iris
varying float inside;
varying vec3 across;
varying vec3 upward;
varying vec3 facing;

void fragment() {
	vec2 uv = UV;
	vec3 vx = dFdx(VERTEX), vy = dFdy(VERTEX);
	vec2 ux = dFdx(UV), uy = dFdy(UV);
	float k = sqrt((dot(vx, vx) + dot(vy, vy)) / max(dot(ux, ux) + dot(uy, uy), 1e-12)), size = iris * k;	// metres per picture, metres of the iris
	vec2 d = UV - 0.5;
	inside = 1.0 - smoothstep(iris * 0.96, iris * 1.02, length(d));
	across = TANGENT; upward = BINORMAL; facing = NORMAL;
	if (inside > 0.0 && dome > 0.0) {
		float h = dome * size, big = (size * size + h * h) / (2.0 * h);
		vec3 middle = VERTEX - (TANGENT * d.x - BINORMAL * d.y) * k, ball = middle + NORMAL * (h - big), from = VERTEX - ball;
		float b = dot(from, VIEW), c = dot(from, from) - big * big;
		vec3 at = VERTEX + VIEW * (sqrt(max(b * b - c, 0.0)) - b);
		vec3 ray = refract(-VIEW, normalize(at - ball), 1.0 / 1.336);
		vec3 hit = at + ray * (dot(middle - at, NORMAL) / min(dot(ray, NORMAL), -0.05)) - middle;
		vec2 bent = vec2(dot(hit, TANGENT), -dot(hit, BINORMAL)) / k;
		float far = length(bent);
		uv = 0.5 + mix(d, bent * min(1.0, iris * 0.995 / max(far, 1e-5)), inside);
	}
	place = (uv - 0.5) / iris;
	float r = length(d) / iris;
	ALBEDO = textureGrad(colour, uv, ux, uy).rgb * tint.rgb * mix(1.0, depth, inside) * (1.0 - 0.55 * smoothstep(0.86, 1.0, r) * (1.0 - smoothstep(1.0, 1.16, r)));	// the iris lies deep, and its edge runs softly into the white
	EMISSION = textureGrad(glow, uv, ux, uy).rgb * glow_tint;
	NORMAL_MAP = textureGrad(relief, uv, ux, uy).xyz; NORMAL_MAP_DEPTH = 1.0;
	ROUGHNESS = max(texture(orm, UV).g, 0.12); SPECULAR = mix(0.4, 0.0, inside);
}

void light() {
	float nl = dot(NORMAL, LIGHT);
	vec3 white = max((vec3(nl) + vec3(0.35, 0.22, 0.18)) / vec3(1.35, 1.22, 1.18), 0.0);	// light creeps around under the white of the eye
	vec2 side = vec2(dot(LIGHT, across), -dot(LIGHT, upward));
	vec3 bent = normalize(LIGHT + facing * 0.45);	// the dome turns light towards the iris
	float ring = max(dot(NORMAL, bent), 0.0) * clamp(1.0 - gather * dot(place, side), 0.25, 2.2) * smoothstep(-0.25, 0.2, dot(facing, LIGHT));
	DIFFUSE_LIGHT += mix(white, vec3(ring), inside) * ATTENUATION * LIGHT_COLOR / PI;
	if (inside < 1.0) {
		vec3 h = normalize(LIGHT + VIEW);
		float nh = max(dot(NORMAL, h), 0.0), nv = max(dot(NORMAL, VIEW), 1e-3), k = max(nl, 0.0), a = max(ROUGHNESS * ROUGHNESS, 0.004), q = nh * nh * (a * a - 1.0) + 1.0;
		SPECULAR_LIGHT += (1.0 - inside) * a * a / (PI * q * q) * 0.5 / max(mix(2.0 * k * nv, k + nv, a), 1e-3) * (0.025 + 0.975 * pow(1.0 - max(dot(VIEW, h), 0.0), 5.0)) * k * ATTENUATION * LIGHT_COLOR * SPECULAR_AMOUNT;
	}
}
