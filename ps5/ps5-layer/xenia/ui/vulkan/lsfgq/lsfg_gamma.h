// XPS360 lsfgq (2026-12-02): this folder is lsfg/ with LSFG 3.1's quality shader set (four channels
// through alpha..delta; from the GTA VI port's lsfg_quality, GPL-3.0-or-later), in namespace lsfgq.
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2025 lsfg-vk
// SPDX-License-Identifier: GPL-3.0-or-later

// GTA VI quality (2026-11-28, AI-assisted): the LSFG 3.1 QUALITY gamma pass (lsfg-vk v1.0.0 framegen/v3.1_src/shaders/
// gamma.cpp) in the port's form (lsfg_gamma.h of the performance set: one descriptor group per generation slot). What
// differs from the performance pass: four-wide alpha inputs, and four images in each of the two temps.

#pragma once

#include <array>

#include "lsfg_common.h"

namespace lsfgq {

class LsfgShaders;

constexpr size_t LSFG_GAMMA_STAGES = 5;
constexpr size_t LSFG_GAMMA_TEMPS = 4;

class LsfgGamma {
public:
    LsfgGamma() = default;
    LsfgGamma(const Device& device, const LsfgShaders& shaders,
              LsfgResources& resources, DescriptorPool& descriptor_pool,
              LsfgImageHistory& inputs, LsfgImage& flow_input, LsfgImage* previous);

    void Dispatch(CommandBuffer cmdbuf, u64 frame_count, size_t slot);

    [[nodiscard]] LsfgImage& Output() {
        return out_image;
    }

private:
    struct Generation {
        std::array<VkDescriptorSet, LSFG_HISTORY_SLOTS> first_descriptor_sets{};
        std::array<VkDescriptorSet, LSFG_GAMMA_STAGES - 1> descriptor_sets{};
    };

    LsfgImageHistory* inputs{};
    LsfgImage* flow_input{};
    LsfgImage* previous{};

    std::array<LsfgPass, LSFG_GAMMA_STAGES> passes;
    std::array<Generation, LSFG_GENERATION_SLOTS> generations{};
    DescriptorSets owned_sets;

    std::array<LsfgImage, LSFG_GAMMA_TEMPS> temp1;
    std::array<LsfgImage, LSFG_GAMMA_TEMPS> temp2;
    LsfgImage out_image;
};

} // namespace lsfgq
