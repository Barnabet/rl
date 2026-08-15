#include "OpponentPool.h"

#include <GigaLearnCPP/Util/Utils.h>

void GGL::OpponentPool::Rescan(ModelSet modelsTemplate, int64_t curTimesteps) {
	RG_NO_GRAD;

	std::set<int64_t> savedTimesteps = Utils::FindNumberedDirs(dir);

	// Want: the newest maxSize checkpoints that are strictly older than the current
	// policy (the newest saved checkpoint is typically identical to the live policy).
	// Skip checkpoints that look mid-write (Model::Load hard-exits on torn files, and
	// another process may be saving into this dir right now).
	std::set<int64_t> wanted = {};
	for (auto itr = savedTimesteps.rbegin(); itr != savedTimesteps.rend() && (int)wanted.size() < maxSize; itr++) {
		if (*itr >= curTimesteps)
			continue;

		if (badTimesteps.contains(*itr))
			continue;

		bool alreadyLoaded = false;
		for (auto& entry : entries)
			alreadyLoaded |= (entry.timesteps == *itr);

		if (!alreadyLoaded) {
			auto policyPath = dir / std::to_string(*itr) / "POLICY.lt";
			std::error_code ec = {};
			if (!std::filesystem::exists(policyPath, ec)) {
				RG_LOG("OpponentPool: skipping " << (dir / std::to_string(*itr)) << " (no POLICY.lt yet)");
				continue;
			}
			auto age = std::filesystem::file_time_type::clock::now() - std::filesystem::last_write_time(policyPath, ec);
			if (!ec && age < std::chrono::seconds(30)) {
				RG_LOG("OpponentPool: skipping " << policyPath << " (written <30s ago, may be mid-write)");
				continue;
			}
		}

		wanted.insert(*itr);
	}

	bool changed = false;

	// Drop entries no longer wanted
	for (int i = (int)entries.size() - 1; i >= 0; i--) {
		if (!wanted.contains(entries[i].timesteps)) {
			entries[i].models.Free();
			entries.erase(entries.begin() + i);
			changed = true;
		}
	}

	// Load newly-wanted entries
	for (int64_t ts : wanted) {
		bool alreadyLoaded = false;
		for (auto& entry : entries)
			alreadyLoaded |= (entry.timesteps == ts);
		if (alreadyLoaded)
			continue;

		OpponentPoolEntry entry = { ts, modelsTemplate.CloneAll() };
		entry.models.Load(dir / std::to_string(ts), false, false);

		// Load-time validation: a frozen policy with non-finite weights or output
		// must never reach the training arenas (NaN logits would trip the CUDA
		// multinomial assert probabilistically at some later step). Checked ONCE
		// per load — the syncs here are rare and cheap.
		bool valid = true;
		for (Model* model : entry.models) {
			for (auto& param : model->parameters()) {
				if (!torch::isfinite(param).all().item<bool>()) {
					valid = false;
					break;
				}
			}
			if (valid) {
				auto dummyIn = torch::zeros(
					{ 1, (int64_t)model->config.numInputs },
					torch::TensorOptions().dtype(torch::kFloat32).device(model->device));
				if (!torch::isfinite(model->Forward(dummyIn, false)).all().item<bool>())
					valid = false;
			}
			if (!valid)
				break;
		}
		if (!valid) {
			RG_LOG("OpponentPool: checkpoint " << ts << " has non-finite weights/output, permanently skipping");
			badTimesteps.insert(ts);
			entry.models.Free();
			continue;
		}

		entries.push_back(entry);
		changed = true;
	}

	std::sort(entries.begin(), entries.end(),
		[](const OpponentPoolEntry& a, const OpponentPoolEntry& b) { return a.timesteps < b.timesteps; });

	if (changed) {
		std::stringstream tsList;
		for (auto& entry : entries)
			tsList << " " << entry.timesteps;
		RG_LOG("OpponentPool: " << entries.size() << " frozen policies from " << dir << ":" << tsList.str());
	}
}

GGL::OpponentPool::~OpponentPool() {
	for (auto& entry : entries)
		entry.models.Free();
	entries.clear();
}
