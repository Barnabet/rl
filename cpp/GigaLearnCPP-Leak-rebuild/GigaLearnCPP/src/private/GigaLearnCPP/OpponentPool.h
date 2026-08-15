#pragma once

// BotEnv patch: per-arena frozen-opponent pool for training (see /workspace/cpp/PORT_PLAN.md).
// Loads frozen past policies from numbered checkpoint dirs (<dir>/<timesteps>/POLICY.lt)
// and keeps the newest N in device memory for batched frozen inference during collection.
// Follows the same ModelSet clone-template+Load pattern as PolicyVersionManager.

#include "Util/Models.h"

namespace GGL {

	struct OpponentPoolEntry {
		int64_t timesteps;
		ModelSet models;
	};

	struct OpponentPool {
		std::filesystem::path dir;
		int maxSize;

		// Sorted ascending by timesteps
		std::vector<OpponentPoolEntry> entries = {};

		// Checkpoints that failed load-time validation (non-finite weights/output);
		// never retried
		std::set<int64_t> badTimesteps = {};

		OpponentPool(std::filesystem::path dir, int maxSize) : dir(dir), maxSize(maxSize) {}

		// Re-list the checkpoint dir and sync entries to the newest maxSize checkpoints
		// strictly older than curTimesteps. Loads newly-appeared models (cloning
		// modelsTemplate for architecture), frees dropped ones.
		void Rescan(ModelSet modelsTemplate, int64_t curTimesteps);

		RG_NO_COPY(OpponentPool);

		~OpponentPool();
	};
}
