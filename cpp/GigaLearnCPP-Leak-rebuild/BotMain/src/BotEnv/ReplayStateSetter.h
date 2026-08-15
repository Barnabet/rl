#pragma once
// Port of rlgym_tools ReplayMutator: reset to a uniformly random replay frame.
#include "ReplayFrames.h"

#include <RLGymCPP/StateSetters/StateSetter.h>

namespace BotEnv {
	class ReplayStateSetter : public RLGC::StateSetter {
	public:
		ReplayFrameSet* frames; // Shared, owned by the global registry

		ReplayStateSetter(const std::filesystem::path& binPath, const std::filesystem::path& metaJsonPath) {
			frames = ReplayFrameSet::GetOrLoad(binPath, metaJsonPath);
		}

		virtual void ResetArena(Arena* arena) override {
			RG_ASSERT(arena->_cars.size() == frames->playersPerTeam * 2);
			size_t idx = (size_t)RocketSim::Math::RandInt(0, frames->numFrames);
			ApplyReplayFrame(arena, frames->GetFrame(idx), frames->playersPerTeam);
		}
	};
}
