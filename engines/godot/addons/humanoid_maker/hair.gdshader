shader_type spatial;
render_mode cull_disabled, depth_draw_opaque, alpha_to_coverage;
#include "hair.gdshaderinc"

void vertex() {	// hair casts its shadow from a few millimetres deeper: a ragged shadow of every lock on the next one looks like dirt
	if (distance(INV_VIEW_MATRIX[3].xyz, MAIN_CAM_INV_VIEW_MATRIX[3].xyz) > 0.001) VERTEX -= NORMAL * 0.003;
}

#define CUT ALPHA_SCISSOR_THRESHOLD = cut; ALPHA_ANTIALIASING_EDGE = 0.3; ALPHA_TEXTURE_COORDINATE = UV * vec2(textureSize(colour, 0));
#include "hair_body.gdshaderinc"
