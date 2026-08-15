#include "ReplayFrames.h"

#include <RLGymCPP/CommonValues.h>

#include <nlohmann/json.hpp>

#include <fstream>
#include <map>
#include <mutex>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace RLGC;

namespace BotEnv {

	//////////////// Frame set loading ////////////////

	static std::map<std::string, ReplayFrameSet*> g_FrameSets = {};
	static std::mutex g_FrameSetsMutex = {};

	ReplayFrameSet* ReplayFrameSet::GetOrLoad(const std::filesystem::path& binPath, const std::filesystem::path& metaJsonPath) {
		std::lock_guard lock(g_FrameSetsMutex);

		std::string key = binPath.string();
		auto itr = g_FrameSets.find(key);
		if (itr != g_FrameSets.end())
			return itr->second;

		constexpr const char* ERROR_PREFIX = "ReplayFrameSet::GetOrLoad(): ";

		std::ifstream metaIn = std::ifstream(metaJsonPath);
		if (!metaIn.good())
			RG_ERR_CLOSE(ERROR_PREFIX << "Can't open meta json at " << metaJsonPath);
		nlohmann::json meta = nlohmann::json::parse(metaIn);

		auto set = new ReplayFrameSet();
		set->numFrames = meta["num_frames"];
		set->frameWidth = meta["frame_width"];
		set->playersPerTeam = meta["players_per_team"];

		RG_ASSERT(set->frameWidth == FrameLayout(set->playersPerTeam * 2).Width());

		int fd = open(binPath.c_str(), O_RDONLY);
		if (fd < 0)
			RG_ERR_CLOSE(ERROR_PREFIX << "Can't open replay bin at " << binPath);

		struct stat st = {};
		fstat(fd, &st);
		size_t expectedLen = set->numFrames * set->frameWidth * sizeof(float);
		if ((size_t)st.st_size != expectedLen)
			RG_ERR_CLOSE(
				ERROR_PREFIX << "Bad file size for " << binPath <<
				" (expected " << expectedLen << " from meta, got " << st.st_size << ")");

		void* map = mmap(NULL, expectedLen, PROT_READ, MAP_SHARED, fd, 0);
		if (map == MAP_FAILED)
			RG_ERR_CLOSE(ERROR_PREFIX << "mmap failed for " << binPath);
		close(fd); // Mapping stays valid

		madvise(map, expectedLen, MADV_RANDOM);

		set->data = (const float*)map;
		set->mapLen = expectedLen;

		RG_LOG("Loaded replay frame set " << binPath << " (" << set->numFrames << " frames, " <<
			set->playersPerTeam << "v" << set->playersPerTeam << ")");

		g_FrameSets[key] = set;
		return set;
	}

	//////////////// Frame application ////////////////

	// Map from CommonValues::BOOST_LOCATIONS index -> arena boost pad index.
	// (Duplicates the file-static _BuildBoostPadIndexMap in RLGC GameState.cpp)
	static int g_BoostPadIndexMap[CommonValues::BOOST_LOCATIONS_AMOUNT] = {};
	static bool g_BoostPadIndexMapBuilt = false;
	static std::mutex g_BoostPadIndexMapMutex = {};

	static void BuildBoostPadIndexMap(Arena* arena) {
		RG_ASSERT(arena->_boostPads.size() == CommonValues::BOOST_LOCATIONS_AMOUNT);
		for (int i = 0; i < CommonValues::BOOST_LOCATIONS_AMOUNT; i++) {
			Vec targetPos = CommonValues::BOOST_LOCATIONS[i];
			bool found = false;
			for (int j = 0; j < arena->_boostPads.size(); j++) {
				// DistSq2D < 10 handles the (-940, 3310) vs (940, 3308) asymmetric entry
				if (arena->_boostPads[j]->config.pos.DistSq2D(targetPos) < 10) {
					g_BoostPadIndexMap[i] = j;
					found = true;
					break;
				}
			}
			if (!found)
				RG_ERR_CLOSE("BotEnv::BuildBoostPadIndexMap(): Failed to find matching pad at " << targetPos);
		}
		g_BoostPadIndexMapBuilt = true;
	}

	// numpy 3x3 row-major with columns = (forward, right, up)  ->  RocketSim RotMat
	static RotMat RotMatFromNumpy(const float* m) {
		RotMat result = {};
		result.forward = Vec(m[0], m[3], m[6]);
		result.right = Vec(m[1], m[4], m[7]);
		result.up = Vec(m[2], m[5], m[8]);
		return result;
	}

	void ApplyReplayFrame(Arena* arena, const float* frame, int playersPerTeam) {
		int n = playersPerTeam * 2;
		FrameLayout layout = FrameLayout(n);

		// Reset pads/ball/cars cleanly first
		arena->ResetToRandomKickoff();

		{ // Ball
			const float* b = frame + layout.Ball();
			BallState bs = {};
			bs.pos = Vec(b[0], b[1], b[2]);
			bs.vel = Vec(b[3], b[4], b[5]);
			bs.angVel = Vec(b[6], b[7], b[8]);
			bs.rotMat = RotMatFromNumpy(b + 9);
			arena->ball->SetState(bs);
		}

		{ // Cars
			// Arena cars by team, sorted by id (== creation order)
			std::vector<Car*> arenaCars[2] = {};
			for (Car* car : arena->_cars)
				arenaCars[(int)car->team].push_back(car);
			for (int t = 0; t < 2; t++) {
				RG_ASSERT(arenaCars[t].size() == playersPerTeam);
				std::sort(arenaCars[t].begin(), arenaCars[t].end(),
					[](Car* a, Car* b) { return a->id < b->id; });
			}

			int teamCounts[2] = { 0, 0 };
			for (int i = 0; i < n; i++) {
				const float* c = frame + layout.Car(i) + 1; // Skip agent id
				int team = (int)c[CarOffsets::TEAM_NUM];
				RG_ASSERT(team == 0 || team == 1);
				RG_ASSERT(teamCounts[team] < playersPerTeam);
				Car* car = arenaCars[team][teamCounts[team]++];

				CarState cs = {};
				const float* phys = c + CarOffsets::PHYSICS;
				cs.pos = Vec(phys[0], phys[1], phys[2]);
				cs.vel = Vec(phys[3], phys[4], phys[5]);
				cs.angVel = Vec(phys[6], phys[7], phys[8]);
				cs.rotMat = RotMatFromNumpy(phys + 9);

				cs.demoRespawnTimer = c[CarOffsets::DEMO_RESPAWN_TIMER];
				cs.isDemoed = cs.demoRespawnTimer > 0;
				int numWheels = 0;
				for (int w = 0; w < 4; w++) {
					cs.wheelsWithContact[w] = c[CarOffsets::WHEELS_WITH_CONTACT + w] != 0;
					numWheels += cs.wheelsWithContact[w];
				}
				cs.isOnGround = numWheels >= 3;
				cs.supersonicTime = c[CarOffsets::SUPERSONIC_TIME];
				cs.isSupersonic = cs.supersonicTime > 0;
				cs.boost = c[CarOffsets::BOOST_AMOUNT];
				cs.timeSpentBoosting = c[CarOffsets::BOOST_ACTIVE_TIME];
				cs.handbrakeVal = c[CarOffsets::HANDBRAKE];

				cs.hasJumped = c[CarOffsets::HAS_JUMPED] != 0;
				// Python's engine only restores last_controls.jump (is_holding_jump); rest stay 0
				cs.lastControls = CarControls();
				cs.lastControls.jump = c[CarOffsets::IS_HOLDING_JUMP] != 0;
				cs.isJumping = c[CarOffsets::IS_JUMPING] != 0;
				cs.jumpTime = c[CarOffsets::JUMP_TIME];

				cs.hasFlipped = c[CarOffsets::HAS_FLIPPED] != 0;
				cs.hasDoubleJumped = c[CarOffsets::HAS_DOUBLE_JUMPED] != 0;
				cs.airTimeSinceJump = c[CarOffsets::AIR_TIME_SINCE_JUMP];
				cs.flipTime = c[CarOffsets::FLIP_TIME];
				cs.flipRelTorque = Vec(
					c[CarOffsets::FLIP_TORQUE], c[CarOffsets::FLIP_TORQUE + 1], c[CarOffsets::FLIP_TORQUE + 2]);
				// Match python is_flipping property semantics on restore (engine sets is_flipping too,
				// but RocketSim CarState has no separate isFlipping restore need beyond these fields)
				cs.isFlipping = cs.hasFlipped && cs.flipTime < RLConst::FLIP_TORQUE_TIME;

				cs.isAutoFlipping = c[CarOffsets::IS_AUTOFLIPPING] != 0;
				cs.autoFlipTimer = c[CarOffsets::AUTOFLIP_TIMER];
				cs.autoFlipTorqueScale = c[CarOffsets::AUTOFLIP_DIRECTION];

				car->SetState(cs);
			}
			RG_ASSERT(teamCounts[0] == playersPerTeam && teamCounts[1] == playersPerTeam);
		}

		{ // Boost pads
			if (!g_BoostPadIndexMapBuilt) {
				std::lock_guard lock(g_BoostPadIndexMapMutex);
				if (!g_BoostPadIndexMapBuilt)
					BuildBoostPadIndexMap(arena);
			}

			const float* pads = frame + layout.Pads();
			for (int i = 0; i < CommonValues::BOOST_LOCATIONS_AMOUNT; i++) {
				float t = pads[i];
				BoostPadState ps = {};
				ps.isActive = (t == 0);
				ps.cooldown = t;
				arena->_boostPads[g_BoostPadIndexMap[i]]->SetState(ps);
			}
		}
	}
}
