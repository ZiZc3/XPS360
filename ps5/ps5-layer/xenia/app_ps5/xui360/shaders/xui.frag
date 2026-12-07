#version 450
// XPS360 ui1: the launcher's uber fragment shader. Every edge is analytic
// (signed distance in render-target pixels), so no MSAA. Output is
// premultiplied alpha (blend ONE, ONE_MINUS_SRC_ALPHA).
// Kinds (renderer.h, xui::Kind):
//   0 fill      round rect          p = half w, half h, radius, -
//   1 shadow    gaussian round rect p = half w, half h, radius, sigma
//   2 image     texture * colour, rounded clip  p = half w, half h, radius, -
//   3 msdf      text                p = screen px range, softness, -, -
//   4 ring      circle outline      p = radius, half thickness, -, -
//   5 line      capsule a->b        p = ax, ay, bx, by; uv.x = half thickness
//   6 stroke    round rect outline  p = half w, half h, radius, half thickness
//   7 blur      texture, 3x3 tent   p = texel u, texel v (ui4 backdrop)
layout(set = 0, binding = 0) uniform sampler2D tex;
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec2 v_local;
layout(location = 2) in vec4 v_color;
layout(location = 3) flat in uint v_kind;
layout(location = 4) flat in vec4 v_p;
layout(location = 0) out vec4 o_color;

float SdRoundBox(vec2 p, vec2 b, float r) {
  r = min(r, min(b.x, b.y));
  vec2 q = abs(p) - b + r;
  return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}

float Cover(float d) { return clamp(0.5 - d, 0.0, 1.0); }

// Gaussian-blurred round rect (closed form along x with an erf
// approximation, 4 samples along y).
vec2 Erf2(vec2 x) {
  vec2 s = sign(x), a = abs(x);
  x = 1.0 + (0.278393 + (0.230389 + 0.078108 * (a * a)) * a) * a;
  x *= x;
  return s - s / (x * x);
}
float Gauss(float x, float sigma) {
  return exp(-(x * x) / (2.0 * sigma * sigma)) / (2.5066283 * sigma);
}
float ShadowX(float x, float y, float sigma, float corner, vec2 half_size) {
  float delta = min(half_size.y - corner - abs(y), 0.0);
  float curved =
      half_size.x - corner + sqrt(max(0.0, corner * corner - delta * delta));
  vec2 integral =
      0.5 + 0.5 * Erf2((x + vec2(-curved, curved)) * (0.70710678 / sigma));
  return integral.y - integral.x;
}
float Shadow(vec2 p, vec2 half_size, float corner, float sigma) {
  float low = p.y - half_size.y, high = p.y + half_size.y;
  float start = clamp(-3.0 * sigma, low, high);
  float end = clamp(3.0 * sigma, low, high);
  float step = (end - start) / 4.0;
  float y = start + step * 0.5;
  float value = 0.0;
  for (int i = 0; i < 4; ++i) {
    value += ShadowX(p.x, p.y - y, sigma, corner, half_size) * Gauss(y, sigma) *
             step;
    y += step;
  }
  return value;
}

float Median(vec3 c) { return max(min(c.r, c.g), min(max(c.r, c.g), c.b)); }

void main() {
  vec4 c = v_color;
  float a = 1.0;
  switch (v_kind) {
    case 0u:
      a = Cover(SdRoundBox(v_local, v_p.xy, v_p.z));
      break;
    case 1u:
      a = Shadow(v_local, v_p.xy, v_p.z, max(v_p.w, 0.5));
      break;
    case 2u:
      c *= texture(tex, v_uv);
      a = Cover(SdRoundBox(v_local, v_p.xy, v_p.z));
      break;
    case 3u: {
      float sd = Median(texture(tex, v_uv).rgb) - 0.5;
      a = clamp(sd * v_p.x / max(v_p.y, 1.0) + 0.5, 0.0, 1.0);
      break;
    }
    case 4u:
      a = Cover(abs(length(v_local) - v_p.x) - v_p.y);
      break;
    case 5u: {
      vec2 pa = v_local - v_p.xy, ba = v_p.zw - v_p.xy;
      float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
      a = Cover(length(pa - ba * h) - v_uv.x);
      break;
    }
    case 6u:
      a = Cover(abs(SdRoundBox(v_local, v_p.xy, v_p.z)) - v_p.w);
      break;
    case 7u: {
      // ui4 frosted backdrop: 3x3 tent over the small copy of the frame
      // (p.xy = one texel in uv), on top of the bilinear magnification.
      vec2 t = v_p.xy;
      vec4 s = texture(tex, v_uv) * 0.25;
      s += (texture(tex, v_uv + vec2(t.x, 0.0)) + texture(tex, v_uv - vec2(t.x, 0.0)) +
            texture(tex, v_uv + vec2(0.0, t.y)) + texture(tex, v_uv - vec2(0.0, t.y))) * 0.125;
      s += (texture(tex, v_uv + t) + texture(tex, v_uv - t) +
            texture(tex, v_uv + vec2(t.x, -t.y)) + texture(tex, v_uv + vec2(-t.x, t.y))) * 0.0625;
      c *= vec4(s.rgb, 1.0);
      break;
    }
    case 9u: {
      // XPS360 crt: black with an alpha - scanlines on the game's lines
      // (p.x = TV pixels per line, p.w = the picture's top) and darker
      // corners (uv over the picture), strengths p.y / p.z.
      float ph = fract((gl_FragCoord.y - v_p.w) / v_p.x);
      float s = 0.5 + 0.5 * cos(ph * 6.2831853);
      float dark = v_p.y * s * s;
      vec2 q = (v_uv - 0.5) * 2.0;
      float vig = v_p.z * clamp(pow(dot(q, q) * 0.5, 2.0), 0.0, 1.0);
      float al = clamp(dark + vig * (1.0 - dark), 0.0, 1.0);
      o_color = vec4(0.0, 0.0, 0.0, al);
      return;
    }
    case 8u:
      // XPS360 olay: a picture already in premultiplied alpha (the in-game
      // overlay's own layer): drawn as it is, faded by the vertex alpha.
      o_color = texture(tex, v_uv) * v_color.a;
      return;
    default:
      break;
  }
  float alpha = c.a * a;
  o_color = vec4(c.rgb * alpha, alpha);
}
