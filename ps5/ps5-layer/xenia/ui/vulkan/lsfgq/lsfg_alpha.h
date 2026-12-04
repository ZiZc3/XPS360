// XPS360 lsfgq (2026-12-02): this folder is lsfg/ with LSFG 3.1's quality shader set (four channels
// through alpha..delta; from the GTA VI port's lsfg_quality, GPL-3.0-or-later), in namespace lsfgq.
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2025 lsfg-vk
// SPDX-License-Identifier: GPL-3.0-or-later

// GTA VI quality (2026-11-28, AI-assisted): the LSFG 3.1 QUALITY alpha pass (lsfg-vk v1.0.0 framegen/v3.1_src/shaders/
// alpha.cpp) in the port's form (lsfg_alpha.h of the performance set: shared passes, staged dispatch across the levels).
// What differs from the performance pass: two images per half-size temp, four quarter-size temps, and four outputs per
// history slot (LsfgImageHistory is four wide with G6_LSFG_QUALITY=1, patch_lsfg_quality.py).

#pragma once

#include <array>

#include "lsfg_common.h"

namespace lsfgq {

class LsfgShaders;

constexpr size_t LSFG_ALPHA_STAGES = 4;

class LsfgAlphaPasses {
public:
    LsfgAlphaPasses() = default;
    LsfgAlphaPasses(const Device& device, const LsfgShaders& shaders);

    [[nodiscard]] const LsfgPass& Get(size_t stage) const {
        return passes[stage];
    }

private:
    std::array<LsfgPass, LSFG_ALPHA_STAGES> passes;
};

class LsfgAlpha {
public:
    LsfgAlpha() = default;
    LsfgAlpha(const Device& device,
              const LsfgAlphaPasses& passes_, LsfgResources& resources,
              DescriptorPool& descriptor_pool, LsfgImage& input);

    void PushBarriers(LsfgBarriers& barriers, u64 frame_count, size_t stage);
    void DispatchStage(CommandBuffer cmdbuf, u64 frame_count, size_t stage);

    [[nodiscard]] LsfgImageHistory& Outputs() {
        return out_images;
    }

private:
    const LsfgAlphaPasses* passes{};
    LsfgImage* input{};

    std::array<VkDescriptorSet, LSFG_ALPHA_STAGES - 1> descriptor_sets{};
    std::array<VkDescriptorSet, LSFG_HISTORY_SLOTS> last_descriptor_sets{};
    DescriptorSets owned_sets;

    LsfgImagePair temp1;
    LsfgImagePair temp2;
    LsfgImageQuad temp3;
    LsfgImageHistory out_images;
};

} // namespace lsfgq
