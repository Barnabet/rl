#include "AttnObsV3.h"

#include <RLGymCPP/CommonValues.h>

#include <algorithm>

using namespace RLGC;

namespace BotEnv {

	constexpr int AttnObsV3::BIG_PAD_IDX[AttnObsV3::NUM_BIG_PADS];

	// Python-property equivalents, same as AttnObs.cpp
	static bool ObsV3_OnGround(const CarState& c) {
		int wheels = c.wheelsWithContact[0] + c.wheelsWithContact[1] + c.wheelsWithContact[2] + c.wheelsWithContact[3];
		return wheels >= 3;
	}
	static bool ObsV3_HasFlip(const CarState& c) {
		return !c.hasDoubleJumped && !c.hasFlipped && c.airTimeSinceJump < RLConst::DOUBLEJUMP_MAX_DELAY;
	}

	static Vec ObsV3InvertVec(const Vec& v) { return Vec(-v.x, -v.y, v.z); }

	enum EntityType : int {
		ENT_SELF = 0,
		ENT_BALL = 1,
		ENT_TEAMMATE = 2,
		ENT_OPPONENT = 3,
		ENT_PAD = 4
	};
	static constexpr int NUM_ENT_TYPES = 5;

	static void AddEntity(
		FList& obs, int typeIdx,
		const Vec& pos, const Vec& vel, const Vec& angVel, const Vec& forward, const Vec& up,
		float boostOrTimer, bool groundOrActive, bool hasJump, bool hasFlip, bool isDemoed,
		const Vec& relPos, const Vec& relVel, float boostCoef) {

		obs += 1.f; // exists
		for (int t = 0; t < NUM_ENT_TYPES; t++)
			obs += (float)(t == typeIdx);
		obs += pos * AttnObsV3::POS_COEF;
		obs += vel * AttnObsV3::LIN_VEL_COEF;
		obs += angVel * AttnObsV3::ANG_VEL_COEF;
		obs += forward;
		obs += up;
		obs += boostOrTimer * boostCoef;
		obs += (float)groundOrActive;
		obs += (float)hasJump;
		obs += (float)hasFlip;
		obs += (float)isDemoed;
		obs += relPos * AttnObsV3::POS_COEF;
		obs += relVel * AttnObsV3::LIN_VEL_COEF;
	}

	static void AddCarEntity(FList& obs, int typeIdx, const Player& car, const Player& self, bool inverted) {
		Vec pos = car.pos, vel = car.vel, angVel = car.angVel;
		Vec forward = car.rotMat.forward, up = car.rotMat.up;
		Vec relPos = car.pos - self.pos, relVel = car.vel - self.vel;
		if (inverted) {
			pos = ObsV3InvertVec(pos); vel = ObsV3InvertVec(vel); angVel = ObsV3InvertVec(angVel);
			forward = ObsV3InvertVec(forward); up = ObsV3InvertVec(up);
			relPos = ObsV3InvertVec(relPos); relVel = ObsV3InvertVec(relVel);
		}
		AddEntity(
			obs, typeIdx,
			pos, vel, angVel, forward, up,
			car.boost, ObsV3_OnGround(car), !car.hasJumped, ObsV3_HasFlip(car), car.isDemoed,
			relPos, relVel, AttnObsV3::BOOST_COEF
		);
	}

	void AttnObsV3::Reset(const GameState& initialState) {
		if (!predTracker) {
			if (initialState.lastArena)
				predTracker = new RocketSim::BallPredTracker(initialState.lastArena, NUM_PRED_TICKS);
		} else {
			predTracker->ForceUpdateAllPred(initialState.ball);
		}
		lastPredTickCount = initialState.lastTickCount;
	}

	FList AttnObsV3::BuildObs(const Player& player, const GameState& state) {

		if (!predTracker) {
			RG_ASSERT(state.lastArena);
			predTracker = new RocketSim::BallPredTracker(state.lastArena, NUM_PRED_TICKS);
			lastPredTickCount = state.lastTickCount;
		} else if (state.lastTickCount != lastPredTickCount) {
			predTracker->UpdatePredFromArena(state.lastArena);
			lastPredTickCount = state.lastTickCount;
		}

		bool inverted = (player.team == Team::ORANGE);
		Vec selfPos = inverted ? ObsV3InvertVec(player.pos) : player.pos;
		Vec selfVel = inverted ? ObsV3InvertVec(player.vel) : player.vel;

		FList obs = {};
		obs.reserve(OBS_SIZE);

		// [0] Self entity
		AddCarEntity(obs, ENT_SELF, player, player, inverted);

		// [1] Ball entity
		{
			Vec pos = state.ball.pos, vel = state.ball.vel, angVel = state.ball.angVel;
			Vec relPos = state.ball.pos - player.pos, relVel = state.ball.vel - player.vel;
			if (inverted) {
				pos = ObsV3InvertVec(pos); vel = ObsV3InvertVec(vel); angVel = ObsV3InvertVec(angVel);
				relPos = ObsV3InvertVec(relPos); relVel = ObsV3InvertVec(relVel);
			}
			AddEntity(
				obs, ENT_BALL,
				pos, vel, angVel, Vec(0, 0, 0), Vec(0, 0, 0),
				0, false, false, false, false,
				relPos, relVel, BOOST_COEF
			);
		}

		// [2..3] Teammates, [4..6] opponents (sort by (team, carId), as AttnObs)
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
					obs.resize(obs.size() + ENT_F, 0.f);
			}
			for (int i = 0; i < 3; i++) {
				if (i < opps.size())
					AddCarEntity(obs, ENT_OPPONENT, *opps[i], player, inverted);
				else
					obs.resize(obs.size() + ENT_F, 0.f);
			}
		}

		// [7..12] Big pad entities. Slot k is the FIXED mirrored-frame location
		// BOOST_LOCATIONS[BIG_PAD_IDX[k]]; for orange the timer comes from the
		// physically-mirrored pad, which is exactly boostPadTimersInv[idx]
		// (Inv[i] == timers[33-i], and invert(loc[33-i]) == loc[i]).
		{
			const auto& timers = inverted ? state.boostPadTimersInv : state.boostPadTimers;
			for (int k = 0; k < NUM_BIG_PADS; k++) {
				int idx = BIG_PAD_IDX[k];
				Vec pos = CommonValues::BOOST_LOCATIONS[idx];
				float timer = timers[idx];
				AddEntity(
					obs, ENT_PAD,
					pos, Vec(0, 0, 0), Vec(0, 0, 0), Vec(0, 0, 0), Vec(0, 0, 0),
					timer, timer == 0.f, false, false, false,
					pos - selfPos, Vec(0, 0, 0) - selfVel, PAD_TIMER_COEF
				);
			}
		}

		// Globals tail //

		// Raw pad cooldown timers (inverted order for orange), as AttnObs
		{
			const auto& timers = inverted ? state.boostPadTimersInv : state.boostPadTimers;
			for (float t : timers)
				obs += t * PAD_TIMER_COEF;
		}

		// Nearest-4 small pads in the mirrored frame: relPos, timer, active.
		// Physical pad i keeps its physical timer; only the position is mirrored.
		{
			struct NearPad { float dist2; int idx; Vec relPos; float timer; };
			std::vector<NearPad> pads;
			pads.reserve(NUM_PADS - NUM_BIG_PADS);
			for (int i = 0; i < NUM_PADS; i++) {
				bool isBig = false;
				for (int k = 0; k < NUM_BIG_PADS; k++)
					isBig |= (BIG_PAD_IDX[k] == i);
				if (isBig)
					continue;
				Vec framePos = inverted ? ObsV3InvertVec(CommonValues::BOOST_LOCATIONS[i])
				                        : (Vec)CommonValues::BOOST_LOCATIONS[i];
				Vec rel = framePos - selfPos;
				float d2 = rel.x * rel.x + rel.y * rel.y; // 2D: pads are floor objects
				pads.push_back({ d2, i, rel, state.boostPadTimers[i] });
			}
			// Index tie-break: exact distance ties happen at symmetric self
			// positions (kickoffs) and partial_sort is unstable -> Python parity
			// requires a deterministic order.
			std::partial_sort(pads.begin(), pads.begin() + NUM_NEAR_SMALL, pads.end(),
				[](const NearPad& a, const NearPad& b) {
					return (a.dist2 != b.dist2) ? (a.dist2 < b.dist2) : (a.idx < b.idx);
				});
			for (int k = 0; k < NUM_NEAR_SMALL; k++) {
				obs += pads[k].relPos * POS_COEF;
				obs += pads[k].timer * PAD_TIMER_COEF;
				obs += (float)(pads[k].timer == 0.f);
			}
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
				pos = ObsV3InvertVec(pos);
				vel = ObsV3InvertVec(vel);
			}
			obs += pos * POS_COEF;
			obs += vel * LIN_VEL_COEF;
		}

		RG_ASSERT(obs.size() == OBS_SIZE);

		return obs;
	}
}
