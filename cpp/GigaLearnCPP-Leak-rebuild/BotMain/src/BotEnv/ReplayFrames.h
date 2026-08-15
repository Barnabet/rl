#pragma once
// Flat replay-frame dataset (dumped by /workspace/bot/tools/dump_replay_frames.py)
// and frame -> Arena state application.
//
// Per-frame layout (float32, from rlgym_tools serialize.py; n = total players):
//   [0..6)    scoreboard
//   [6]       episode_seconds_remaining
//   [7]       next_scoring_team
//   [8]       winning_team
//   [9]       num_players (== n for all dumped frames)
//   [10..10+n)        agent ids
//   [10+n..10+2n)     update ages
//   [10+2n..10+10n)   actions (n x 8)
//   G = 10+10n:       serialized GameState:
//     [G+0] tick_count, [G+1] goal_scored, [G+2..5) config
//     [G+5..23)  ball physics (pos, vel, angvel, rot 3x3 row-major numpy, columns = f/r/u)
//     [G+23..57) boost pad timers (rlgym BOOST_LOCATIONS order == RLGC::CommonValues order)
//     [G+57..)   cars: n x [agent_id(1), car(45)]
#include <RLGymCPP/Framework.h>

#include <filesystem>

namespace BotEnv {

	struct ReplayFrameSet {
		const float* data = NULL; // mmap'd, read-only
		size_t numFrames = 0, frameWidth = 0;
		int playersPerTeam = 0;
		size_t mapLen = 0;

		// Loads (or returns cached) frame set; mmap is shared per path
		static ReplayFrameSet* GetOrLoad(const std::filesystem::path& binPath, const std::filesystem::path& metaJsonPath);

		const float* GetFrame(size_t idx) const {
			return data + idx * frameWidth;
		}
	};

	// Frame layout helper for n total players
	struct FrameLayout {
		int n;
		FrameLayout(int numPlayers) : n(numPlayers) {}
		int ActionsStart() const { return 10 + 2 * n; }        // + carIdx*8
		int G() const { return 10 + 10 * n; }
		int Ball() const { return G() + 5; }
		int Pads() const { return G() + 23; }
		int Car(int carIdx) const { return G() + 57 + carIdx * 46; } // agent id at +0, car at +1
		int Width() const { return 67 + 56 * n; }
	};

	// Serialized car field offsets (within the 45-float car block)
	namespace CarOffsets {
		constexpr int
			TEAM_NUM = 0, HITBOX_TYPE = 1, BALL_TOUCHES = 2, BUMP_VICTIM_ID = 3,
			DEMO_RESPAWN_TIMER = 4, WHEELS_WITH_CONTACT = 5, // 4 floats
			SUPERSONIC_TIME = 9, BOOST_AMOUNT = 10, BOOST_ACTIVE_TIME = 11, HANDBRAKE = 12,
			HAS_JUMPED = 13, IS_HOLDING_JUMP = 14, IS_JUMPING = 15, JUMP_TIME = 16,
			HAS_FLIPPED = 17, HAS_DOUBLE_JUMPED = 18, AIR_TIME_SINCE_JUMP = 19, FLIP_TIME = 20,
			FLIP_TORQUE = 21, // 3 floats
			IS_AUTOFLIPPING = 24, AUTOFLIP_TIMER = 25, AUTOFLIP_DIRECTION = 26,
			PHYSICS = 27; // 18 floats: pos(3), vel(3), angvel(3), rot 3x3 row-major
	}

	// Applies one frame to the arena (ball + cars + boost pads).
	// Frame cars are partitioned by team (preserving file order) and assigned to the
	// arena's blue/orange cars sorted by car id (= creation order).
	void ApplyReplayFrame(Arena* arena, const float* frame, int playersPerTeam);
}
