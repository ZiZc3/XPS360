// XPS360 lsfgq (2026-12-02): this folder is lsfg/ with LSFG 3.1's quality shader set (four channels
// through alpha..delta; from the GTA VI port's lsfg_quality, GPL-3.0-or-later), in namespace lsfgq.
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// PS5SX2 (2026-11-14, AI-assisted): Eden's renderer_vulkan/present/lsfg_shaders.cpp (lsfg_shaders.h says what changed).

// XPS360 (2026-11-30): adapted from PS5SX2 by Swordpdf (ps5/coreorbis/orbis-shims/lsfg/lsfg_shaders.cpp, GPL-3.0-or-later)
// for XPS360's frame generation (ui/vulkan/xps360_fgen.inc); XPS360 changes are marked "XPS360".

#include "lsfg_shaders.h"
#include "lsfg_translate.h"

namespace lsfgq
{
LsfgShaders::LsfgShaders(const Device& device, const ShaderModules& code)
{
	for (const auto& [id, words] : code)
	{
		Module m;
		m.module = CreateShaderModule(device, words);
		if (!m.module)
		{
			if (device.Ok())
				device.Fail("vkCreateShaderModule", VK_ERROR_INITIALIZATION_FAILED);
			device.error += " for shader " + std::to_string(id);
			return;
		}
		m.entry_point = DescribeSpirv(words).entry_point;
		modules.emplace(id, std::move(m));
	}
	valid = !modules.empty() && device.Ok();
}

VkShaderModule LsfgShaders::Get(u32 shader_id) const
{
	const auto hit = modules.find(shader_id);
	return hit == modules.end() ? VK_NULL_HANDLE : *hit->second.module;
}

const char* LsfgShaders::EntryPoint(u32 shader_id) const
{
	const auto hit = modules.find(shader_id);
	return hit == modules.end() ? "main" : hit->second.entry_point.c_str();
}
} // namespace lsfgq
