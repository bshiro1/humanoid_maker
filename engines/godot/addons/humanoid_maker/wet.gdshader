shader_type spatial;
// The clear front of the eye and the tear line: nothing but what they mirror, laid over what is behind. (Drawn with a small alpha the lamp in the eye would be a grey spot.)
render_mode blend_add, depth_draw_never, cull_back, specular_schlick_ggx, shadows_disabled;
uniform float rough : hint_range(0.0, 1.0) = 0.05;
uniform float strength : hint_range(0.0, 2.0) = 1.0;
uniform float lamp : hint_range(0.01, 0.2) = 0.065;	// how large a lamp is in the eye (radians)
uniform float lids : hint_range(0.0, 1.0) = 0.6;	// the upper lid and its lashes hide the sky from the eye
void fragment() {
	vec3 back = (INV_VIEW_MATRIX * vec4(reflect(-VIEW, NORMAL), 0.0)).xyz;
	ALBEDO = vec3(0.0); ROUGHNESS = rough; SPECULAR = 0.4 * strength;
	RADIANCE = vec4(vec3(0.0), lids * smoothstep(0.35, 0.85, back.y));
}

void light() {	// the lamp as a small round picture of itself: a mere point would be lost between two pixels
	float nh = clamp(dot(NORMAL, normalize(LIGHT + VIEW)), 0.0, 1.0), size = LIGHT_IS_DIRECTIONAL ? 0.035 : lamp;
	float edge = max(fwidth(nh), size * size * 0.18), disc = smoothstep(cos(size) - edge, cos(size) + edge, nh);
	SPECULAR_LIGHT += disc * 0.32 * strength * SPECULAR_AMOUNT * smoothstep(0.0, 0.1, dot(NORMAL, LIGHT)) * ATTENUATION * LIGHT_COLOR;
}
