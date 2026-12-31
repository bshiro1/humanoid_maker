// Hair of Humanoid Maker, shared by the two passes (dense part, fine ends over it).
// Every hair is a clear thread: light is reflected on it (pale shine, a little nearer to the root), passes through it (glow with the lamp behind)
// and comes back out of it (second shine in the colour of the hair, nearer to the tip).
uniform sampler2D colour : source_color, filter_linear_mipmap_anisotropic;
uniform vec4 tint : source_color = vec4(1.0);
uniform sampler2D relief : hint_normal, filter_linear_mipmap_anisotropic;
uniform sampler2D orm : hint_default_white, filter_linear_mipmap_anisotropic;
uniform float cut : hint_range(0.0, 1.0) = 0.4;
uniform float gloss : hint_range(0.0, 3.0) = 0.64;
uniform float smooth_width : hint_range(0.05, 1.0) = 0.29;	// roughness across the length of a hair
uniform float spread : hint_range(0.0, 1.0) = 0.3;	// how far the shine of one strand lies from that of the next
uniform bool atlas = true;	// false for fur: its picture has other places
uniform float way = 1.0;	// -1 where the roots are at the lower end of the picture
uniform float shade : hint_range(0.1, 1.0) = 0.4;	// the file darkens hair by this number, because in a head of hair every hair stands in the shade of others
uniform float glow : hint_range(0.0, 1.0) = 0.4;	// light from behind
varying vec3 along;	// from the root to the tip
varying vec3 stain;
varying float lot;	// every strand shines a little elsewhere
varying float polish;

float bell(float width, float x) { return exp(-0.5 * x * x / (width * width)) / (2.5066 * width); }
float mirror(float c) { return 0.0465 + 0.9535 * pow(1.0 - clamp(c, 0.0, 1.0), 5.0); }

vec3 hair_shine(vec3 t, vec3 l, vec3 v, vec3 dye, float shift) {
	dye = max(dye, vec3(1e-4));
	float sl = clamp(dot(t, l), -1.0, 1.0), sv = clamp(dot(t, v), -1.0, 1.0), vl = dot(v, l);
	float cd = max(cos(0.5 * abs(asin(sv) - asin(sl))), 0.02);
	vec3 lp = l - sl * t, vp = v - sv * t;
	float cp = dot(lp, vp) / sqrt(dot(lp, lp) * dot(vp, vp) + 1e-4), ch = sqrt(clamp(0.5 + 0.5 * cp, 0.0, 1.0));
	float w = smooth_width * smooth_width, n = 1.19 / cd + 0.36 * cd, along_sum = sl + sv + shift;
	vec3 back = vec3(bell(max(w * 1.414 * ch, 0.02), along_sum + 0.07) * 0.25 * ch * mirror(sqrt(clamp(0.5 + 0.5 * vl, 0.0, 1.0))));
	float a = 1.0 / n, h = ch * (1.0 + a * (0.6 - 0.8 * cp)), f = 1.0 - mirror(cd * sqrt(clamp(1.0 - h * h, 0.0, 1.0)));
	vec3 pass = bell(w * 0.5 + 0.03, along_sum - 0.035) * exp(-3.65 * cp - 3.98) * f * f * pow(dye, vec3(0.5 * sqrt(max(1.0 - h * a * h * a, 0.0)) / cd));
	f = mirror(cd * 0.5);
	vec3 inner = bell(w * 2.0, along_sum - 0.14) * exp(17.0 * cp - 16.78) * (1.0 - f) * (1.0 - f) * f * pow(dye, vec3(0.8 / cd));
	return back * gloss * 0.42 + pass * glow + inner * gloss * 1.3;
}
