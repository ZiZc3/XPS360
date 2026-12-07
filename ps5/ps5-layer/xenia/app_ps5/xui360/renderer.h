/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * xui360 renderer (ui1, UI-PLAN.md U1): the new launcher's own small Vulkan  *
 * 2D renderer. One uber pipeline (shaders/xui.vert + xui.frag, SPIR-V in     *
 * assets/xui_shaders.h): analytic round rects, gaussian shadows, gradients   *
 * (per-vertex colour), images, MSDF text, rings, lines, outlines. It renders *
 * straight into the presenter's guest-output image (Presenter::              *
 * RefreshGuestOutput, the path a game frame takes), so pacing, 4K output     *
 * and the guest-output capture (live.png) work unchanged.                     *
 * Theme / screen code never touches Vulkan: it fills a DrawList (canvas.h).  *
 ******************************************************************************
 */

#ifndef XENIA_APP_PS5_XUI360_RENDERER_H_
#define XENIA_APP_PS5_XUI360_RENDERER_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "xenia/ui/vulkan/vulkan_api.h"

namespace xe::ui::vulkan {
class VulkanDevice;
}  // namespace xe::ui::vulkan

namespace xps360::xui {

enum Kind : uint32_t {
  kFill = 0,    // round rect, p = half w, half h, radius
  kShadow = 1,  // gaussian round rect, p = half w, half h, radius, sigma
  kImage = 2,   // texture * colour, p = half w, half h, radius
  kMsdf = 3,    // text, p = screen px range, softness
  kRing = 4,    // circle outline, p = radius, half thickness
  kLine = 5,    // capsule, p = ax ay bx by, u = half thickness
  kStroke = 6,  // round rect outline, p = half w, half h, radius, half thick
  kBlur = 7,    // ui4: texture, 9-tap tent, p = texel u, texel v (frosted)
  kPremul = 8,  // XPS360 olay: premultiplied-alpha texture as it is
  kCrt = 9,     // XPS360 crt: scanlines + corners, p = px per line, line, corner, top
};

// 48 bytes, the pipeline's one vertex binding.
struct Vertex {
  float x, y;    // render-target pixels
  float u, v;    // texture coordinates (or kLine: u = half thickness)
  float lx, ly;  // pixels from the shape's centre
  uint32_t rgba;  // R8G8B8A8, straight alpha
  uint32_t kind;
  float p[4];
};
static_assert(sizeof(Vertex) == 48, "xui vertex layout");

using TextureId = uint32_t;  // 0 = the text atlas (also "any" for shapes)
inline constexpr TextureId kIconAtlas = 1;  // ui3: assets/icons_atlas.h
inline constexpr TextureId kAnyTexture = UINT32_MAX;

struct Batch {
  TextureId texture;
  uint32_t first, count;  // vertices
};

struct DrawList {
  std::vector<Vertex> vertices;
  std::vector<Batch> batches;
  void Clear() {
    vertices.clear();
    batches.clear();
  }
  // Six vertices (two triangles) of one quad, in the batch for |texture|.
  Vertex* AddQuad(TextureId texture);
};

class Renderer {
 public:
  // ui4: |overlay| = draws ON TOP of an image someone else wrote (the game's
  // guest output): loads it instead of clearing, and leaves it in the
  // presenter's layout. The launcher uses the default (clear).
  explicit Renderer(xe::ui::vulkan::VulkanDevice* device, bool overlay = false);
  ~Renderer();
  // Pipeline, sampler, pools, the text atlas (TextureId 0). Any thread, but
  // then only that thread uses the renderer.
  bool Initialize();
  // RGBA8 picture -> texture; uploaded with the next frame.
  TextureId CreateTexture(int width, int height, const uint8_t* rgba);
  // ui3: frees a texture once no frame in flight can use it (the id and its
  // descriptor set are reused later). Not drawn again by the caller.
  void DestroyTexture(TextureId id);
  int texture_count() const { return int(textures_.size()); }
  uint64_t texture_bytes() const { return texture_bytes_; }

  // Records and submits |list| into the guest-output image (cast from the
  // presenter's GuestOutputRefreshContext). Waits for the frame 3 back.
  bool Render(VkImage image, VkImageView view, uint64_t image_version,
              uint32_t width, uint32_t height, const DrawList& list);
  // ui4: Render in two steps - Record (one thread at a time) and Submit
  // (queue 0, possibly another thread, after the image's writer submitted).
  // |snapshot| (overlay): first copies |image| down to the backdrop texture
  // (halving blits, ~240 px wide), which |list| may draw (kBlur).
  // XPS360 xbla: |copy_frame| (overlay): first also copies |image| whole to
  // frame() - the overlay's own repaints draw it under the Guide, so they
  // look like the game's frames (the repainted image holds an older one).
  // XPS360 olay: |layer| (overlay only): the list is drawn into that RGBA8
  // image instead (cleared to transparent, left SHADER_READ_ONLY, its own
  // size); |image| is still the game's frame the snapshot / copy read.
  struct LayerTarget {
    VkImage image;
    VkImageView view;
    uint64_t version;
    uint32_t width, height;
  };
  bool Record(VkImage image, VkImageView view, uint64_t image_version,
              uint32_t width, uint32_t height, const DrawList& list,
              bool snapshot = false, bool copy_frame = false,
              const LayerTarget* layer = nullptr);
  // XPS360 olay: an image someone else owns (SHADER_READ_ONLY when drawn)
  // as a texture of this renderer; the view is never destroyed here.
  TextureId AddExternalTexture(VkImageView view, int width, int height);
  bool Submit();
  // ui4: the backdrop texture (kAnyTexture until a snapshot was recorded).
  TextureId backdrop() const {
    return backdrop_ready_ ? backdrop_id_ : kAnyTexture;
  }
  // XPS360 xbla: the last copied frame (kAnyTexture before the first copy).
  TextureId frame() const { return frame_ready_ ? frame_id_ : kAnyTexture; }
  int frame_width() const { return int(frame_copy_.w); }
  int frame_height() const { return int(frame_copy_.h); }
  int backdrop_width() const { return backdrop_w_; }
  int backdrop_height() const { return backdrop_h_; }

  // The GPU time of the newest finished frame (ms, 0 if unknown), and the
  // last frame's draw calls.
  float gpu_ms() const { return gpu_ms_; }
  uint32_t draws() const { return draws_; }

  // XPS360 gset: the performance overlay - drawn INSIDE someone else's
  // render pass (the presenter's swapchain pass, after the picture, so it is
  // at the TV's resolution and never part of a generated frame).
  // UploadNow: the pending texture uploads (the atlases), submitted and
  // waited for on the calling thread. DrawInPass: |pass| gets its own
  // pipeline (a new pass, e.g. a new swapchain, makes a new one); |ring|
  // picks one of kHudRing vertex buffers (the caller's submission index -
  // the presenter has at most 3 paints in flight). No uploads in a pass:
  // false while any are pending. Both from one thread (the paint thread).
  static constexpr uint32_t kHudRing = 8;
  bool UploadNow();
  // XPS360 lang: whether glyphs arrived (glyph_cache.h) that this
  // renderer's copy of the glyph atlas lacks.
  bool GlyphsStale() const;
  bool DrawInPass(VkCommandBuffer cmd, VkRenderPass pass, uint32_t width,
                  uint32_t height, const DrawList& list, uint64_t ring);
  // GPU timing of DrawInPass (outside the pass: query reset + the result of
  // the paint kHudRing back). gpu ms of the newest finished one.
  void HudPrepare(VkCommandBuffer cmd, uint64_t ring);
  float hud_gpu_ms() const { return hud_gpu_ms_; }

 private:
  struct Texture;
  struct Slot;
  bool CreatePipeline();
  bool CreatePipelineFor(VkRenderPass pass, VkPipeline* out);  // XPS360 gset
  void RecordUploads(VkCommandBuffer cmd, Slot& slot);         // XPS360 gset
  bool EnsureBackdrop(uint32_t width, uint32_t height);
  void RecordBackdrop(VkCommandBuffer cmd, VkImage image);
  bool EnsureVertexCapacity(Slot& slot, size_t bytes);
  VkFramebuffer FramebufferFor(VkImageView view, uint64_t version,
                               uint32_t width, uint32_t height,
                               VkRenderPass pass = VK_NULL_HANDLE);
  bool EnsureLayerPass();  // XPS360 olay
  VkRenderPass layer_pass_ = VK_NULL_HANDLE;
  VkPipeline layer_pipeline_ = VK_NULL_HANDLE;
  void WaitAllSlots();
  void SyncGlyphs();          // XPS360 lang
  bool CreateGlyphTexture();  // XPS360 lang
  uint64_t glyph_version_ = 0;

  xe::ui::vulkan::VulkanDevice* device_;
  VkRenderPass render_pass_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  VkSampler sampler_ = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
  VkQueryPool query_pool_ = VK_NULL_HANDLE;
  std::vector<std::unique_ptr<Texture>> textures_;
  std::vector<TextureId> pending_uploads_;
  std::vector<std::pair<TextureId, uint64_t>> pending_destroys_;
  std::vector<TextureId> free_ids_;
  std::vector<VkDescriptorSet> free_sets_;
  void ReleaseTextures(bool all);
  std::vector<std::unique_ptr<Slot>> slots_;
  struct Framebuffer {
    VkImageView view;
    uint64_t version;
    uint32_t width, height;
    VkFramebuffer framebuffer;
    VkRenderPass pass;  // XPS360 olay
  };
  std::vector<Framebuffer> framebuffers_;
  uint64_t frame_ = 0;
  uint64_t texture_bytes_ = 0;
  float gpu_ms_ = 0.0f;
  uint32_t draws_ = 0;
  // ui4 overlay mode.
  bool overlay_ = false;
  bool recorded_ = false;
  uint32_t recorded_slot_ = 0;
  struct Level {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint32_t w = 0, h = 0;
  };
  std::vector<Level> levels_;  // halving chain; the last one is the backdrop
  uint32_t backdrop_src_w_ = 0, backdrop_src_h_ = 0;
  TextureId backdrop_id_ = kAnyTexture;
  int backdrop_w_ = 0, backdrop_h_ = 0;
  bool backdrop_ready_ = false;
  // XPS360 xbla: the whole frame (the guest output's format), for repaints.
  bool EnsureFrameCopy(uint32_t width, uint32_t height);
  void RecordFrameCopy(VkCommandBuffer cmd, VkImage image);
  Level frame_copy_;
  TextureId frame_id_ = kAnyTexture;
  bool frame_ready_ = false;
  // XPS360 gset: DrawInPass's pipeline, vertex ring and GPU timer.
  VkRenderPass hud_pass_ = VK_NULL_HANDLE;
  VkPipeline hud_pipeline_ = VK_NULL_HANDLE;
  std::vector<VkPipeline> hud_retired_;
  struct HudBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint32_t memory_type = 0;
    VkDeviceSize capacity = 0, memory_size = 0;
    void* mapping = nullptr;
    bool timed = false;  // its two queries were written
  };
  HudBuffer hud_buffers_[kHudRing];
  VkQueryPool hud_query_pool_ = VK_NULL_HANDLE;
  float hud_gpu_ms_ = 0.0f;
};

}  // namespace xps360::xui

#endif  // XENIA_APP_PS5_XUI360_RENDERER_H_
