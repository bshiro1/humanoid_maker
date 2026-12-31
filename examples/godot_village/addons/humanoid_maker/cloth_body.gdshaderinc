// Cloth, leather, metal and the whole person of tier 4, seen from both sides. Where a skirt or a sleeve folds over in a movement, its triangles
// turn round but the directions stored in them do not: Godot's own material then lights them from behind, in pale patches.
render_mode blend_mix, depth_draw_opaque, cull_disabled, diffuse_burley, specular_schlick_ggx;
uniform sampler2D colour : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform vec4 tint : source_color = vec4(1.0);
uniform sampler2D relief : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
uniform float relief_strength = 1.0;
uniform sampler2D orm : hint_default_white, filter_linear_mipmap_anisotropic, repeat_enable;	// shade, roughness, metal
uniform vec3 orm_strength = vec3(1.0);
uniform float gloss : hint_range(0.0, 1.0) = 0.5;
uniform sampler2D glow : source_color, hint_default_white, filter_linear_mipmap, repeat_enable;
uniform vec3 glow_tint = vec3(0.0);
uniform vec4 place = vec4(1.0, 1.0, 0.0, 0.0);	// how often the pictures repeat, and where they begin
#ifdef COAT
uniform float coat : hint_range(0.0, 1.0) = 0.0;
uniform float coat_roughness : hint_range(0.0, 1.0) = 0.3;
#endif

void vertex() {
	UV = UV * place.xy + place.zw;
}

void fragment() {
	if (dot(NORMAL, VIEW) < -0.2) NORMAL = -NORMAL;
	vec3 o = texture(orm, UV).rgb;
	ALBEDO = texture(colour, UV).rgb * tint.rgb;
	AO = mix(1.0, o.r, orm_strength.r); ROUGHNESS = o.g * orm_strength.g; METALLIC = o.b * orm_strength.b; SPECULAR = gloss;
	NORMAL_MAP = texture(relief, UV).xyz; NORMAL_MAP_DEPTH = relief_strength;
	EMISSION = texture(glow, UV).rgb * glow_tint;
#ifdef COAT
	CLEARCOAT = coat; CLEARCOAT_ROUGHNESS = coat_roughness;
#endif
}
