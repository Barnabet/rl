#include "NextoObs.h"

#include <RLGymCPP/CommonValues.h>

#include <cmath>

using namespace RLGC;

namespace BotEnv {

	// Python-property equivalents (py-rlgym rocket_league/api/car.py), identical to
	// the helpers in AttnObs.cpp / V2Obs.cpp. adapter.py feeds car.on_ground /
	// car.has_flip / car.is_demoed / car.boost_amount into the encoded state row.
	static bool Nexto_OnGround(const CarState& c) {
		int wheels = c.wheelsWithContact[0] + c.wheelsWithContact[1] + c.wheelsWithContact[2] + c.wheelsWithContact[3];
		return wheels >= 3;
	}
	static bool Nexto_HasFlip(const CarState& c) {
		return !c.hasDoubleJumped && !c.hasFlipped && c.airTimeSinceJump < RLConst::DOUBLEJUMP_MAX_DELAY;
	}

	// NextoObsBuilder._invert: [1]*5 + [-1,-1,1]*5 + [1]*4
	static float InvertCoef(int f) {
		if (f < NextoObs::POS || f >= NextoObs::BOOST)
			return 1.f;
		return ((f - NextoObs::POS) % 3 == 2) ? 1.f : -1.f;
	}

	// NextoObsBuilder._norm: [1]*5 + [2300]*6 + [1]*6 + [5.5]*3 + [1]*4
	static float NormCoef(int f) {
		if (f >= NextoObs::POS && f < NextoObs::FW)
			return 2300.f;
		if (f >= NextoObs::ANG_VEL && f < NextoObs::BOOST)
			return 5.5f;
		return 1.f;
	}

	FList NextoObs::BuildObs(const Player& player, const GameState& state) {
		if ((int)state.players.size() != NUM_PLAYERS)
			RG_ERR_CLOSE("NextoObs: the Nexto opponent is wired up for 1v1 only, got "
				<< state.players.size() << " players");
		RG_ASSERT((int)state.boostPadTimers.size() == NUM_PADS);

		FList obs = FList(OBS_SIZE, 0.f);
		float* q = obs.data() + Q_OFF;
		float* kv = obs.data() + KV_OFF; // row-major [NUM_ENTITIES][KV_F]
		// m stays all-zero: lim_players == n_players, so nothing is masked

		auto Row = [&](int e) { return kv + (size_t)e * KV_F; };
		auto SetVec = [](float* row, int base, const Vec& v) {
			row[base + 0] = v.x; row[base + 1] = v.y; row[base + 2] = v.z;
		};

		// --- PLAYERS (entities 0 .. NUM_PLAYERS-1, in GameState order) ---
		int selfIdx = -1;
		for (int i = 0; i < NUM_PLAYERS; i++) {
			const Player& p = state.players[i];
			float* row = Row(i);

			// kv[:,:,:n_players, IS_MATE] = 1 - teams; IS_OPP = teams
			// (blue is the default team; the orange observer swaps them below)
			bool isOrange = (p.team == Team::ORANGE);
			row[IS_MATE] = isOrange ? 0.f : 1.f;
			row[IS_OPP] = isOrange ? 1.f : 0.f;
			if (p.carId == player.carId) {
				row[IS_SELF] = 1.f;
				selfIdx = i;
			}

			SetVec(row, POS, p.pos);
			SetVec(row, LIN_VEL, p.vel);
			SetVec(row, FW, p.rotMat.forward); // quat_to_rot_mtx column 0
			SetVec(row, UP, p.rotMat.up);      // quat_to_rot_mtx column 2
			SetVec(row, ANG_VEL, p.angVel);
			row[BOOST] = p.boost / 100.f; // adapter.py: v2 is 0-100, Nexto wants 0-1
			row[DEMO] = (float)p.isDemoed;
			row[ON_GROUND] = (float)Nexto_OnGround(p);
			row[HAS_FLIP] = (float)Nexto_HasFlip(p);
		}
		RG_ASSERT(selfIdx >= 0);

		// --- BALL (entity NUM_PLAYERS) ---
		{
			float* row = Row(NUM_PLAYERS);
			row[IS_BALL] = 1.f;
			SetVec(row, POS, state.ball.pos);
			SetVec(row, LIN_VEL, state.ball.vel);
			SetVec(row, ANG_VEL, state.ball.angVel);
		}

		// --- BOOST PADS (entities NUM_PLAYERS+1 ..) ---
		// Pad order is CommonValues::BOOST_LOCATIONS, verified identical to Nexto's
		// BOOST_LOCATIONS table. Pads are NEVER re-indexed for orange: only their
		// positions get mirrored below (matches upstream, which feeds the
		// non-inverted pad array to every player).
		for (int j = 0; j < NUM_PADS; j++) {
			float* row = Row(NUM_PLAYERS + 1 + j);
			const Vec& loc = CommonValues::BOOST_LOCATIONS[j];
			row[IS_BOOST] = 1.f;
			SetVec(row, POS, loc);
			row[BOOST] = 0.12f + 0.88f * (float)(loc.z > 72);
			// adapter.py: v1 pad flag is 1.0 while active; v2 exposes a cooldown timer
			row[DEMO] = (float)(state.boostPadTimers[j] == 0.f);
		}

		// --- MIRROR + TEAM SWAP for an orange observer ---
		// kv[teams == 1] *= _invert, then IS_MATE <-> IS_OPP
		if (player.team == Team::ORANGE) {
			for (int e = 0; e < NUM_ENTITIES; e++) {
				float* row = Row(e);
				for (int f = POS; f < BOOST; f++)
					row[f] *= InvertCoef(f);
				std::swap(row[IS_MATE], row[IS_OPP]);
			}
		}

		// --- NORMALIZE (kv /= _norm) ---
		for (int e = 0; e < NUM_ENTITIES; e++) {
			float* row = Row(e);
			for (int f = POS; f < BOOST; f++)
				row[f] /= NormCoef(f);
		}

		// --- q: the self row (post-normalization, PRE-relativization) + prev action ---
		for (int f = 0; f < KV_F; f++)
			q[f] = Row(selfIdx)[f];
		for (int f = 0; f < 8; f++)
			q[KV_F + f] = player.prevAction[f];

		// --- convert_to_relative(q, kv) ---
		// kv POS -= q POS, then rotate every x/y pair in [POS .. ANG_VEL] into the
		// self car's yaw frame. q itself is left untouched.
		{
			float theta = std::atan2(q[FW + 0], q[FW + 1]);
			float ct = std::cos(theta), st = std::sin(theta);
			for (int e = 0; e < NUM_ENTITIES; e++) {
				float* row = Row(e);
				for (int k = 0; k < 3; k++)
					row[POS + k] -= q[POS + k];
				for (int base = POS; base <= ANG_VEL; base += 3) {
					float x = row[base + 0], y = row[base + 1];
					row[base + 0] = ct * x - st * y;
					row[base + 1] = st * x + ct * y;
				}
			}
		}

		return obs;
	}
}
