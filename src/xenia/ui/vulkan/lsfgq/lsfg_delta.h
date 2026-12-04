// XPS360 lsfgq (2026-12-02): this folder is lsfg/ with LSFG 3.1's quality shader set (four channels
// through alpha..delta; from the GTA VI port's lsfg_quality, GPL-3.0-or-later), in namespace lsfgq.
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2025 lsfg-vk
// SPDX-License-Identifier: GPL-3.0-or-later

// GTA VI quality (2026-11-28, AI-assisted): the LSFG 3.1 QUALITY delta pass (lsfg-vk v1.0.0 framegen/v3.1_src/shaders/
// delta.cpp) in the port's form (lsfg_delta.h of the performance set). What differs from the performance pass:
// four-wide alpha inputs, four images in each of the two temps, and the second half (passes 6-9) runs on two of them.

#pragma once

#include <array>

#include "lsfg_common.h"

namespace lsfgq {

class LsfgShaders;

constexpr size_t LSFG_DELTA_STAGES = 10;
constexpr size_t LSFG_DELTA_TEMPS = 4;

class LsfgDelta {
public:
    LsfgDelta() = default;
    LsfgDelta(const Device& device, const LsfgShaders& shaders,
              LsfgResources& resources, DescriptorPool& descriptor_pool,
              LsfgImageHistory& inputs, LsfgImage& flow_input, LsfgImage* previous_gamma,
              LsfgImage* previous1, LsfgImage* previous2);

    void Dispatch(CommandBuffer cmdbuf, u64 frame_count, size_t slot);

    [[nodiscard]] LsfgImage& Output1() {
        return out_image1;
    }

    [[nodiscard]] LsfgImage& Output2() {
        return out_image2;
    }

private:
    struct Generation {
        std::array<VkDescriptorSet, LSFG_HISTORY_SLOTS> first_descriptor_sets{};
        std::array<VkDescriptorSet, LSFG_HISTORY_SLOTS> sixth_descriptor_sets{};
        std::array<VkDescriptorSet, LSFG_DELTA_STAGES - 2> descriptor_sets{};
    };

    LsfgImageHistory* inputs{};
    LsfgImage* flow_input{};
    LsfgImage* previous_gamma{};
    LsfgImage* previous1{};
    LsfgImage* previous2{};

    std::array<LsfgPass, LSFG_DELTA_STAGES> passes;
    std::array<Generation, LSFG_GENERATION_SLOTS> generations{};
    DescriptorSets owned_sets;

    std::array<LsfgImage, LSFG_DELTA_TEMPS> temp1;
    std::array<LsfgImage, LSFG_DELTA_TEMPS> temp2;
    LsfgImage out_image1;
    LsfgImage out_image2;
};

} // namespace lsfgq
