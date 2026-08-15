#pragma once
// Nexto's attention obs, ported from the vendored Python builder at
// /workspace/bot/botlib/nexto/nexto_obs.py (NextoObsBuilder.batched_build_obs +
// add_actions) and the rlgym-2.0 bridge at /workspace/bot/botlib/nexto/adapter.py.
//
// Nexto's model takes a TUPLE (q, kv, m):
//   q  : [1, 32]            the acting car's own row (24 feats) + its previous 8 controls
//   kv : [n_entities, 24]   one row per entity: players, then ball, then 34 boost pads
//   m  : [n_entities]       key-padding mask, all zeros when n_players == lim_players
//
// The ObsBuilder interface returns a flat FList, so we emit the concatenation
//   [ q (32) | kv (n_entities * 24) | m (n_entities) ]
// and EvalMatch reshapes it into the three tensors. 1v1 ONLY (n_entities is a
// compile-time constant so the batch can be stacked across arenas).
#include <RLGymCPP/ObsBuilders/ObsBuilder.h>

namespace BotEnv {

	class NextoObs : public RLGC::ObsBuilder {
	public:
		// Per-entity feature layout (nexto_obs.py lines 51-58)
		enum FeatIdx : int {
			IS_SELF = 0, IS_MATE = 1, IS_OPP = 2, IS_BALL = 3, IS_BOOST = 4,
			POS = 5,      // 5..7
			LIN_VEL = 8,  // 8..10
			FW = 11,      // 11..13
			UP = 14,      // 14..16
			ANG_VEL = 17, // 17..19
			BOOST = 20, DEMO = 21, ON_GROUND = 22, HAS_FLIP = 23
		};

		static constexpr int KV_F = 24;
		static constexpr int Q_F = 32; // KV_F + 8 previous controls
		static constexpr int NUM_PADS = 34;

		// Nexto is only wired up for 1v1 here (see EvalMatch)
		static constexpr int NUM_PLAYERS = 2;
		static constexpr int NUM_ENTITIES = NUM_PLAYERS + 1 + NUM_PADS; // 37

		static constexpr int OBS_SIZE = Q_F + NUM_ENTITIES * KV_F + NUM_ENTITIES; // 957

		// Offsets into the flat obs
		static constexpr int Q_OFF = 0;
		static constexpr int KV_OFF = Q_F;
		static constexpr int M_OFF = KV_OFF + NUM_ENTITIES * KV_F;

		virtual void Reset(const RLGC::GameState& initialState) override {}
		virtual RLGC::FList BuildObs(const RLGC::Player& player, const RLGC::GameState& state) override;
	};
}
