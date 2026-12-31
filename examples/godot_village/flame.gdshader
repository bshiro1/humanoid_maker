shader_type spatial;
// A small fire on a card that always turns to the camera.
render_mode unshaded, blend_add, cull_disabled, depth_draw_never, shadows_disabled;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
	vec2 i = floor(p), f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}

void vertex() {
	mat4 m = mat4(INV_VIEW_MATRIX[0], vec4(0.0, 1.0, 0.0, 0.0), INV_VIEW_MATRIX[2], MODEL_MATRIX[3]);
	MODELVIEW_MATRIX = VIEW_MATRIX * m;
}

void fragment() {
	vec2 p = vec2(UV.x * 2.0 - 1.0, 1.0 - UV.y);
	float id = NODE_POSITION_WORLD.x * 7.0 + NODE_POSITION_WORLD.z * 3.0;
	float n = noise(vec2(p.x * 2.5 + id, p.y * 3.0 - TIME * 3.4)) * 0.65 + noise(vec2(p.x * 6.0 - id, p.y * 7.0 - TIME * 6.0)) * 0.35;
	float width = 0.62 * (1.0 - p.y) * smoothstep(-0.05, 0.22, p.y);
	float body = smoothstep(width, width * 0.25, abs(p.x + (n - 0.5) * 0.7 * p.y)) * smoothstep(1.0, 0.45, p.y + n * 0.35);
	ALBEDO = mix(vec3(1.0, 0.25, 0.04), vec3(1.0, 0.8, 0.4), body) * body * 5.0;
	ALPHA = body;
}
