shader_type spatial;
render_mode cull_disabled, blend_mix, depth_draw_never;
#include "hair.gdshaderinc"
#define CUT
#include "hair_body.gdshaderinc"
