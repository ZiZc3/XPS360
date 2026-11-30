#version 450
// XPS360 ui1: the launcher's one uber pipeline (xui360/renderer.cc).
// Positions are render-target pixels; everything else passes through.
layout(push_constant) uniform PC { vec2 inv_size; } pc;
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
layout(location = 2) in vec2 a_local;
layout(location = 3) in vec4 a_color;  // R8G8B8A8_UNORM, straight alpha
layout(location = 4) in uint a_kind;
layout(location = 5) in vec4 a_p;
layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec2 v_local;
layout(location = 2) out vec4 v_color;
layout(location = 3) flat out uint v_kind;
layout(location = 4) flat out vec4 v_p;
void main() {
  v_uv = a_uv;
  v_local = a_local;
  v_color = a_color;
  v_kind = a_kind;
  v_p = a_p;
  gl_Position = vec4(a_pos * pc.inv_size * 2.0 - 1.0, 0.0, 1.0);
}
