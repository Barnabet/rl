#include "AttnObsV4.h"

#include <RLGymCPP/CommonValues.h>

#include <algorithm>

using namespace RLGC;

namespace BotEnv {

	constexpr int AttnObsV4::BIG_PAD_IDX[AttnObsV4::NUM_BIG_PADS];
	constexpr int AttnObsV4::PRED_SAMPLE_TICKS[AttnObsV4::NUM_PRED_SAMPLES];

	// Python-property equivalents, same as AttnObs.cpp
	static bool ObsV4_OnGround(const CarState& c) {
		int wheels = c.wheelsWithContact[0] + c.wheelsWithContact[1] + c.wheelsWithContact[2] + c.wheelsWithContact[3];
		return wheels >= 3;
	}
	static bool ObsV4_HasFlip(const CarState& c) {
		return !c.hasDoubleJumped && !c.hasFlipped && c.airTimeSinceJump < RLConst::DOUBLEJUMP_MAX_DELAY;
	}

	static Vec ObsV4InvertVec(const Vec& v) { return Vec(-v.x, -v.y, v.z); }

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
		obs += pos * AttnObsV4::POS_COEF;
		obs += vel * AttnObsV4::LIN_VEL_COEF;
		obs += angVel * AttnObsV4::ANG_VEL_COEF;
		obs += forward;
		obs += up;
		obs += boostOrTimer * boostCoef;
		obs += (float)groundOrActive;
		obs += (float)hasJump;
		obs += (float)hasFlip;
		obs += (float)isDemoed;
		obs += relPos * AttnObsV4::POS_COEF;
		obs += relVel * AttnObsV4::LIN_VEL_COEF;
	}

	static void AddCarEntity(FList& obs, int typeIdx, const Player& car, const Player& self, bool inverted) {
		Vec pos = car.pos, vel = car.vel, angVel = car.angVel;
		Vec forward = car.rotMat.forward, up = car.rotMat.up;
		Vec relPos = car.pos - self.pos, relVel = car.vel - self.vel;
		if (inverted) {
			pos = ObsV4InvertVec(pos); vel = ObsV4InvertVec(vel); angVel = ObsV4InvertVec(angVel);
			forward = ObsV4InvertVec(forward); up = ObsV4InvertVec(up);
			relPos = ObsV4InvertVec(relPos); relVel = ObsV4InvertVec(relVel);
		}
		AddEntity(
			obs, typeIdx,
			pos, vel, angVel, forward, up,
			car.boost, ObsV4_OnGround(car), !car.hasJumped, ObsV4_HasFlip(car), car.isDemoed,
			relPos, relVel, AttnObsV4::BOOST_COEF
		);
	}

	void AttnObsV4::AppendBallPredGlobals(FList& obs,
		const std::vector<RocketSim::BallState>& predData, bool inverted) {

		RG_ASSERT(predData.size() > PRED_SCAN_END);

		// First tick where the pred crosses the goal plane (Arena::IsBallScored
		// condition). Everything downstream freezes there: the episode ends at
		// the crossing, so post-goal pred states are unreachable fiction.
		int scoreIdx = -1;
		for (int i = 0; i <= PRED_SCAN_END; i++) {
			if (fabsf(predData[i].pos.y) > GOAL_SCORE_Y) {
				scoreIdx = i;
				break;
			}
		}

		// Pred samples: absolute frame, mirrored for orange, frozen at goal
		for (int i = 0; i < NUM_PRED_SAMPLES; i++) {
			int tick = PRED_SAMPLE_TICKS[i];
			if (scoreIdx >= 0 && tick > scoreIdx)
				tick = scoreIdx;
			const BallState& bs = predData[tick];
			Vec pos = bs.pos, vel = bs.vel;
			if (inverted) {
				pos = ObsV4InvertVec(pos);
				vel = ObsV4InvertVec(vel);
			}
			obs += pos * POS_COEF;
			obs += vel * LIN_VEL_COEF;
		}

		// First floor contact within the pred horizon (stopping at the goal
		// crossing if any): [hasBounce, time, landX, landY, postBounceSpeed]
		{
			bool hasBounce = false;
			float bounceTime = 0.f, postSpeed = 0.f;
			Vec landPos = Vec(0, 0, 0);
			int scanEnd = (scoreIdx >= 0) ? std::min(scoreIdx, PRED_SCAN_END) : PRED_SCAN_END;

			if (predData[0].pos.z < GROUNDED_Z) {
				// Rolling/sitting on the floor right now
				hasBounce = true;
				bounceTime = 0.f;
				landPos = predData[0].pos;
				postSpeed = predData[0].vel.Length();
			} else {
				for (int i = 1; i <= scanEnd; i++) {
					if (predData[i - 1].vel.z < 0 && predData[i].vel.z >= 0
						&& predData[i].pos.z < BOUNCE_MAX_Z) {
						hasBounce = true;
						bounceTime = i / 120.f;
						landPos = predData[i].pos;
						postSpeed = predData[i].vel.Length();
						break;
					}
				}
			}

			if (inverted)
				landPos = ObsV4InvertVec(landPos);
			obs += (float)hasBounce;
			obs += bounceTime * BOUNCE_TIME_COEF;
			obs += landPos.x * POS_COEF;
			obs += landPos.y * POS_COEF;
			obs += postSpeed * LIN_VEL_COEF;
		}

		obs += (float)(scoreIdx >= 0);
	}

	void AttnObsV4::Reset(const GameState& initialState) {
		if (!predTracker) {
			if (initialState.lastArena)
				predTracker = new RocketSim::BallPredTracker(initialState.lastArena, NUM_PRED_TICKS);
		} else {
			predTracker->ForceUpdateAllPred(initialState.ball);
		}
		lastPredTickCount = initialState.lastTickCount;
	}

	FList AttnObsV4::BuildObs(const Player& player, const GameState& state) {

		if (!predTracker) {
			RG_ASSERT(state.lastArena);
			predTracker = new RocketSim::BallPredTracker(state.lastArena, NUM_PRED_TICKS);
			lastPredTickCount = state.lastTickCount;
		} else if (state.lastTickCount != lastPredTickCount) {
			predTracker->UpdatePredFromArena(state.lastArena);
			lastPredTickCount = state.lastTickCount;
		}

		bool inverted = (player.team == Team::ORANGE);
		Vec selfPos = inverted ? ObsV4InvertVec(player.pos) : player.pos;
		Vec selfVel = inverted ? ObsV4InvertVec(player.vel) : player.vel;

		FList obs = {};
		obs.reserve(OBS_SIZE);

		// [0] Self entity
		AddCarEntity(obs, ENT_SELF, player, player, inverted);

		// [1] Ball entity
		{
			Vec pos = state.ball.pos, vel = state.ball.vel, angVel = state.ball.angVel;
			Vec relPos = state.ball.pos - player.pos, relVel = state.ball.vel - player.vel;
			if (inverted) {
				pos = ObsV4InvertVec(pos); vel = ObsV4InvertVec(vel); angVel = ObsV4InvertVec(angVel);
				relPos = ObsV4InvertVec(relPos); relVel = ObsV4InvertVec(relVel);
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
				Vec framePos = inverted ? ObsV4InvertVec(CommonValues::BOOST_LOCATIONS[i])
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

		// [pred30, bounce5, scored1] -- shared with the distill regen tool
		AppendBallPredGlobals(obs, predTracker->predData, inverted);

		// Arena geometry for SELF, mirrored frame (own goal at -y). Signed so
		// "inside the cavity / past the plane" is visible, not clamped away.
		obs += (4096.f - fabsf(selfPos.x)) * POS_COEF;              // side wall
		obs += (selfPos.y + 5120.f) * POS_COEF;                     // own back wall/goal plane (negative = inside own cavity)
		obs += (5120.f - selfPos.y) * POS_COEF;                     // opponent back wall/goal plane
		obs += (2044.f - selfPos.z) * POS_COEF;                     // ceiling
		obs += (float)(fabsf(selfPos.y) > 5120.f);                  // in a goal cavity

		// Wheel-contact count: disambiguates the 2-wheel goal-seam states that
		// the 3-of-4 onGround bit reads as fully airborne.
		{
			int wheels = player.wheelsWithContact[0] + player.wheelsWithContact[1]
				+ player.wheelsWithContact[2] + player.wheelsWithContact[3];
			obs += wheels / 4.f;
		}

		RG_ASSERT(obs.size() == OBS_SIZE);

		return obs;
	}
}
