// XPS360 lsfgq (2026-12-02): this folder is lsfg/ with LSFG 3.1's quality shader set (four channels
// through alpha..delta; from the GTA VI port's lsfg_quality, GPL-3.0-or-later), in namespace lsfgq.
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// PS5SX2 (2026-11-14, AI-assisted): Eden's renderer_vulkan/present/lsfg_shaders.h. Eden loads the DLL here and checks the
// device's features; in PS5SX2 the caller does both (GSDeviceVK.cpp, so that the log can say which one stopped it) and
// hands the modules in. Each module's entry point is read from its SPIR-V.

// XPS360 (2026-11-30): adapted from PS5SX2 by Swordpdf (ps5/coreorbis/orbis-shims/lsfg/lsfg_shaders.h, GPL-3.0-or-later)
// for XPS360's frame generation (ui/vulkan/xps360_fgen.inc); XPS360 changes are marked "XPS360".

#pragma once

#include <map>
#include <string>

#include "lossless_dll.h"
#include "lsfg_vk.h"

namespace lsfgq
{
class LsfgShaders
{
public:
	LsfgShaders(const Device& device, const ShaderModules& code);

	[[nodiscard]] bool IsValid() const { return valid; }
	[[nodiscard]] VkShaderModule Get(u32 shader_id) const;
	[[nodiscard]] const char* EntryPoint(u32 shader_id) const;

private:
	struct Module
	{
		ShaderModule module;
		std::string entry_point;
	};
	std::map<u32, Module> modules;
	bool valid{};
};
} // namespace lsfgq
