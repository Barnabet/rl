#include "AttnObs.h"

#include <algorithm>

using namespace RLGC;

namespace BotEnv {

	// Python-property equivalents (py-rlgym rocket_league/api/car.py), same as V2Obs.cpp
	static bool Attn_OnGround(const CarState& c) {
		int wheels = c.wheelsWithContact[0] + c.wheelsWithContact[1] + c.wheelsWithContact[2] + c.wheelsWithContact[3];
		return wheels >= 3;
	}
	static bool Attn_HasFlip(const CarState& c) {
		return !c.hasDoubleJumped && !c.hasFlipped && c.airTimeSinceJump < RLConst::DOUBLEJUMP_MAX_DELAY;
	}

	static Vec AttnInvertVec(const Vec& v) { return Vec(-v.x, -v.y, v.z); }

	// Entity type indices for the one-hot
	enum EntityType : int {
		ENT_SELF = 0,
		ENT_BALL = 1,
		ENT_TEAMMATE = 2,
		ENT_OPPONENT = 3
	};

	// One ENT_F-float entity block. All vectors already in the mirrored frame.
	static void AddEntity(
		FList& obs, int typeIdx,
		const Vec& pos, const Vec& vel, const Vec& angVel, const Vec& forward, const Vec& up,
		float boost, bool onGround, bool hasJump, bool hasFlip, bool isDemoed,
		const Vec& relPos, const Vec& relVel) {

		obs += 1.f; // exists
		for (int t = 0; t < 4; t++)
			obs += (float)(t == typeIdx);
		obs += pos * AttnObs::POS_COEF;
		obs += vel * AttnObs::LIN_VEL_COEF;
		obs += angVel * AttnObs::ANG_VEL_COEF;
		obs += forward;
		obs += up;
		obs += boost * AttnObs::BOOST_COEF;
		obs += (float)onGround;
		obs += (float)hasJump;
		obs += (float)hasFlip;
		obs += (float)isDemoed;
		obs += relPos * AttnObs::POS_COEF;
		obs += relVel * AttnObs::LIN_VEL_COEF;
	}

	static void AddCarEntity(FList& obs, int typeIdx, const Player& car, const Player& self, bool inverted) {
		Vec pos = car.pos, vel = car.vel, angVel = car.angVel;
		Vec forward = car.rotMat.forward, up = car.rotMat.up;
		Vec relPos = car.pos - self.pos, relVel = car.vel - self.vel;
		if (inverted) {
			pos = AttnInvertVec(pos); vel = AttnInvertVec(vel); angVel = AttnInvertVec(angVel);
			forward = AttnInvertVec(forward); up = AttnInvertVec(up);
			relPos = AttnInvertVec(relPos); relVel = AttnInvertVec(relVel);
		}
		AddEntity(
			obs, typeIdx,
			pos, vel, angVel, forward, up,
			car.boost, Attn_OnGround(car), !car.hasJumped, Attn_HasFlip(car), car.isDemoed,
			relPos, relVel
		);
	}

	void AttnObs::Reset(const GameState& initialState) {
		if (!predTracker) {
			if (initialState.lastArena)
				predTracker = new RocketSim::BallPredTracker(initialState.lastArena, NUM_PRED_TICKS);
		} else {
			predTracker->ForceUpdateAllPred(initialState.ball);
		}
		lastPredTickCount = initialState.lastTickCount;
	}

	FList AttnObs::BuildObs(const Player& player, const GameState& state) {

		// Update ball prediction once per step (not once per player)
		if (!predTracker) {
			RG_ASSERT(state.lastArena);
			predTracker = new RocketSim::BallPredTracker(state.lastArena, NUM_PRED_TICKS);
			lastPredTickCount = state.lastTickCount;
		} else if (state.lastTickCount != lastPredTickCount) {
			predTracker->UpdatePredFromArena(state.lastArena);
			lastPredTickCount = state.lastTickCount;
		}

		bool inverted = (player.team == Team::ORANGE);

		FList obs = {};
		obs.reserve(OBS_SIZE);

		// [0] Self entity (relative-to-self fields are zero)
		AddCarEntity(obs, ENT_SELF, player, player, inverted);

		// [1] Ball entity (car-only fields zero)
		{
			Vec pos = state.ball.pos, vel = state.ball.vel, angVel = state.ball.angVel;
			Vec relPos = state.ball.pos - player.pos, relVel = state.ball.vel - player.vel;
			if (inverted) {
				pos = AttnInvertVec(pos); vel = AttnInvertVec(vel); angVel = AttnInvertVec(angVel);
				relPos = AttnInvertVec(relPos); relVel = AttnInvertVec(relVel);
			}
			AddEntity(
				obs, ENT_BALL,
				pos, vel, angVel, Vec(0, 0, 0), Vec(0, 0, 0),
				0, false, false, false, false,
				relPos, relVel
			);
		}

		// [2..3] Teammates, [4..6] opponents.
		// Deterministic ordering: sort by (team, carId) = blue creation order first
		// (same convention as V2Obs; matches Python's state.cars dict order).
		{
			std::vector<const Player*> mates = {}, opps = {};
			for (auto& p : state.players) {
				if (p.carId == player.carId)
					continue;
				((p.team == player.team) ? mates : opps).push_back(&p);
			}
			auto byCarId = [](const Player* a, const Player* b) { return a->carId < b->carId; };
			std::sort(mates.begin(), mates.end(), byCarId);
			std::sort(opps.begin(), opps.end(), byCarId);

			RG_ASSERT(mates.size() <= 2 && opps.size() <= 3);

			for (int i = 0; i < 2; i++) {
				if (i < mates.size())
					AddCarEntity(obs, ENT_TEAMMATE, *mates[i], player, inverted);
				else
					obs.resize(obs.size() + ENT_F, 0.f); // Absent slot: zeros, exists = 0
			}
			for (int i = 0; i < 3; i++) {
				if (i < opps.size())
					AddCarEntity(obs, ENT_OPPONENT, *opps[i], player, inverted);
				else
					obs.resize(obs.size() + ENT_F, 0.f);
			}
		}

		// Globals tail //

		// Boost pad cooldown timers (inverted pad order for orange).
		// NOTE: Using the fields directly; GameState::GetBoostPadTimers() has its
		// inverted/normal branches swapped in this GigaLearn version (see V2Obs.cpp).
		{
			const auto& timers = inverted ? state.boostPadTimersInv : state.boostPadTimers;
			for (float t : timers)
				obs += t * PAD_TIMER_COEF;
		}

		// Previous parsed action (8)
		for (float v : player.prevAction)
			obs += v;

		// Ball prediction samples: absolute frame, mirrored for orange
		for (int i = 0; i < NUM_PRED_SAMPLES; i++) {
			int tick = PRED_SAMPLE_TICKS[i];
			RG_ASSERT(tick < predTracker->predData.size());
			const BallState& bs = predTracker->predData[tick];
			Vec pos = bs.pos, vel = bs.vel;
			if (inverted) {
				pos = AttnInvertVec(pos);
				vel = AttnInvertVec(vel);
			}
			obs += pos * POS_COEF;
			obs += vel * LIN_VEL_COEF;
		}

		RG_ASSERT(obs.size() == OBS_SIZE);

		return obs;
	}
}
