#pragma once
// Ports of the "mid" phase reward components (botlib/rewards.py + rlgym_tools),
// see /workspace/cpp/PORT_PLAN.md section 3.1.
#include <RLGymCPP/Rewards/Reward.h>
#include <RLGymCPP/CommonValues.h>
#include <RLGymCPP/ActionParsers/DefaultAction.h>

#include <unordered_map>

namespace BotEnv {

	// Port of rlgym_tools AdvancedTouchReward(touch_reward, acceleration_reward).
	// Known deviation (plan risk R6): python multiplies touch_reward by the per-step
	// tick-touch COUNT; RLGymCPP only exposes a boolean, so the count is 1.
	class AdvancedTouchReward : public RLGC::Reward {
	public:
		float touchReward, accelReward;
		Vec resetBallVel = {};

		AdvancedTouchReward(float touchReward = 1.0f, float accelReward = 0.0f)
			: touchReward(touchReward), accelReward(accelReward) {}

		virtual void Reset(const RLGC::GameState& initialState) override {
			resetBallVel = initialState.ball.vel;
		}

		virtual float GetReward(const RLGC::Player& p, const RLGC::GameState& s, bool isFinal) override {
			if (!p.ballTouchedStep)
				return 0;
			Vec prevBallVel = s.prev ? s.prev->ball.vel : resetBallVel;
			float accel = (s.ball.vel - prevBallVel).Length() / RLGC::CommonValues::BALL_MAX_SPEED;
			return touchReward + accel * accelReward;
		}
	};

	// Seer thesis eq. 3.1 (Walo 2022, sec. 3.6.1): goal reward scaled by how fast
	// the ball was moving when it went in.
	//     R = 1.0 + speedBonus * ||v_ball||^2 / BALL_MAX_SPEED^2   (scored)
	//     R = concedeScale                                          (conceded)
	// This is the UNFARMABLE power signal: it pays for hitting hard, but only ever
	// pays on a goal, so unlike a touch reward there is nothing to farm. Louis
	// rejected AdvancedTouch for enabling touch-farming; this gives the same
	// "hit it hard" gradient with no farmable surface. See REWARD_SPEC_V2.md.
	class GoalSpeedReward : public RLGC::Reward {
	public:
		float concedeScale, speedBonus;
		GoalSpeedReward(float concedeScale = -1.f, float speedBonus = 0.5f)
			: concedeScale(concedeScale), speedBonus(speedBonus) {}

		virtual float GetReward(const RLGC::Player& p, const RLGC::GameState& s, bool isFinal) override {
			if (!s.goalScored)
				return 0;
			bool scored = (p.team != RS_TEAM_FROM_Y(s.ball.pos.y));
			if (!scored)
				return concedeScale;
			float v = s.ball.vel.Length() / RLGC::CommonValues::BALL_MAX_SPEED;
			return 1.f + speedBonus * v * v;
		}
	};

	// Lucy-SKG (arXiv 2305.15801) — "Touch Ball-to-Goal Acceleration", their
	// replacement for Necto's Touch Ball Acceleration. Credits the change in the
	// ball's velocity COMPONENT TOWARD the opponent goal, and only on a touch.
	//
	// Strictly better than the two things we already have:
	//  - plain |delta v| (AdvancedTouch accel) is maximised by REVERSING a fast
	//    ball, i.e. clearing and saving, not shooting. It would read as "power up"
	//    while teaching defensive swatting.
	//  - VelocityBallToGoalRewardV2 pays every step for a ball rolling goalward
	//    that you never touched, and pays the same for blasting at the keeper as
	//    for placing it in an open corner.
	// This pays only for goalward velocity YOU caused. A clear still scores
	// (reversing an incoming ball does increase its velocity toward their end),
	// which is correct -- clearing is good play. Knocking it back toward our own
	// net is negative, also correct.
	// Output is (delta v_goalward)/BALL_MAX_SPEED, so roughly [-1, 1].
	// IMPLEMENTATION NOTE (2026-08-13): the first version of this class cached its
	// own prevBallVel inside a GetAllRewards() override and reported EXACTLY
	// 0.000000 magnitude in a side-by-side run where AdvancedTouch (0.000054) and
	// VelocityBallToGoal (0.030) were both fine. Rather than debug that, this now
	// follows the pattern every working reward here uses: GetReward() per player,
	// reading the previous ball velocity from s.prev exactly as AdvancedTouchReward
	// does. Do not "simplify" this back to a self-cached previous state.
	class TouchBallToGoalAccelReward : public RLGC::Reward {
	public:
		Vec resetBallVel = {};

		virtual void Reset(const RLGC::GameState& initialState) override {
			resetBallVel = initialState.ball.vel;
		}

		virtual float GetReward(const RLGC::Player& p, const RLGC::GameState& s, bool isFinal) override {
			if (!p.ballTouchedStep)
				return 0;
			Vec prevBallVel = s.prev ? s.prev->ball.vel : resetBallVel;
			// Same target point as VelocityBallToGoalRewardV2, for consistency
			float goalY = (p.team == Team::BLUE)
				? RLGC::CommonValues::BACK_WALL_Y : -RLGC::CommonValues::BACK_WALL_Y;
			Vec toGoal = Vec(0, goalY, 93.f) - s.ball.pos;
			float dist = toGoal.Length();
			if (dist < 1e-6f)
				return 0;
			Vec dir = toGoal / dist;
			float before = prevBallVel.Dot(dir);
			float after = s.ball.vel.Dot(dir);
			return (after - before) / RLGC::CommonValues::BALL_MAX_SPEED;
		}
	};

	// Port of rlgym-tools AerialDistanceReward.
	//   - FIRST aerial touch is rewarded by HEIGHT above RAMP_HEIGHT
	//   - CONSECUTIVE touches by the same player are rewarded by the distance
	//     travelled (car + ball) since that player's last aerial touch
	//   - resets when that player drops below RAMP_HEIGHT, or another player touches
	// The distance clause is what makes this an AIR-DRIBBLE signal rather than a
	// height signal: a pure height reward is farmable by whacking high balls off the
	// wall, this is not — it only pays if you stay up AND keep travelling with the
	// ball. Distances are tracked here rather than read from state.prev so the
	// reward does not depend on prev-state lifetime.
	class AerialDistanceReward : public RLGC::Reward {
	public:
		static constexpr float RAMP_HEIGHT = 256.f;
		float touchHeightWeight, carDistWeight, ballDistWeight, distNorm;

		std::unordered_map<int, float> distances;
		std::unordered_map<int, Vec> prevCarPos;
		Vec prevBallPos = {};
		int lastTouchCarId = -1;

		AerialDistanceReward(float touchHeightWeight = 1.f, float carDistWeight = 1.f,
			float ballDistWeight = 1.f)
			: touchHeightWeight(touchHeightWeight), carDistWeight(carDistWeight),
			  ballDistWeight(ballDistWeight),
			  distNorm(1.f / RLGC::CommonValues::BACK_WALL_Y) {}

		bool havePrev = false;

		virtual void Reset(const RLGC::GameState& s) override {
			distances.clear();
			prevCarPos.clear();
			for (auto& p : s.players) {
				distances[p.carId] = 0;
				prevCarPos[p.carId] = p.pos;
			}
			prevBallPos = s.ball.pos;
			lastTouchCarId = -1;
			havePrev = true;
		}

		// All cross-player, once-per-step bookkeeping lives in PreStep, because
		// EnvSet calls PreStep exactly once per step per reward and only THEN calls
		// GetAllRewards -> GetReward per player. (The previous version did this work
		// inside a GetAllRewards override and silently returned 0.000000; see the
		// note on TouchBallToGoalAccelReward. Do not move this back.)
		virtual void PreStep(const RLGC::GameState& s) override {
			if (havePrev) {
				float ballDist = (s.ball.pos - prevBallPos).Length();
				for (auto& p : s.players) {
					if (lastTouchCarId != p.carId)
						continue;
					if (p.pos.z < RAMP_HEIGHT) {
						distances[p.carId] = 0;
						lastTouchCarId = -1;
					} else {
						auto itPrev = prevCarPos.find(p.carId);
						float carDist = (itPrev != prevCarPos.end())
							? (p.pos - itPrev->second).Length() : 0.f;
						distances[p.carId] += carDist * carDistWeight + ballDist * ballDistWeight;
					}
				}
			}
			for (auto& p : s.players)
				prevCarPos[p.carId] = p.pos;
			prevBallPos = s.ball.pos;
			havePrev = true;
		}

		virtual float GetReward(const RLGC::Player& p, const RLGC::GameState& s, bool isFinal) override {
			if (!p.ballTouchedStep)
				return 0;
			float reward;
			if (lastTouchCarId == p.carId) {
				// Consecutive aerial touch: pay for distance travelled since the last one
				reward = distances[p.carId] * distNorm;
			} else {
				float w1 = carDistWeight, w2 = ballDistWeight;
				if (w1 == 0 && w2 == 0)
					w1 = w2 = 1;
				float touchHeight = (w1 * p.pos.z + w2 * s.ball.pos.z) / (w1 + w2);
				touchHeight = RS_MAX(0.f, touchHeight - RAMP_HEIGHT);
				reward = touchHeight * distNorm * touchHeightWeight;
				lastTouchCarId = p.carId;
			}
			distances[p.carId] = 0;
			return reward;
		}
	};

	// botlib/rewards.py SpeedTowardBallReward (include_negative=False by default)
	class SpeedTowardBallReward : public RLGC::Reward {
	public:
		bool includeNegative;
		SpeedTowardBallReward(bool includeNegative = false) : includeNegative(includeNegative) {}

		virtual float GetReward(const RLGC::Player& p, const RLGC::GameState& s, bool isFinal) override {
			Vec toBall = s.ball.pos - p.pos;
			float dist = toBall.Length();
			if (dist < 1e-6f)
				return 0;
			float speed = p.vel.Dot(toBall / dist) / RLGC::CommonValues::CAR_MAX_SPEED;
			return includeNegative ? speed : RS_MAX(0.f, speed);
		}
	};

	// botlib/rewards.py VelocityBallToGoalReward — target point (0, +-BACK_WALL_Y, 93),
	// NOT the GOAL_BACK consts the built-in reward uses.
	class VelocityBallToGoalRewardV2 : public RLGC::Reward {
	public:
		virtual float GetReward(const RLGC::Player& p, const RLGC::GameState& s, bool isFinal) override {
			float goalY = (p.team == Team::BLUE) ? RLGC::CommonValues::BACK_WALL_Y : -RLGC::CommonValues::BACK_WALL_Y;
			Vec toGoal = Vec(0, goalY, 93.f) - s.ball.pos;
			float dist = toGoal.Length();
			if (dist < 1e-6f)
				return 0;
			return s.ball.vel.Dot(toGoal / dist) / RLGC::CommonValues::BALL_MAX_SPEED;
		}
	};

	// MECHANISM-DEBUG ONLY: pure bandit reward, +1 iff the just-applied action had
	// throttle == 1. Needs zero state information; any working PPO loop collapses
	// onto throttle actions within a few iterations (with entropy bonus 0).
	class BanditDebugReward : public RLGC::Reward {
	public:
		virtual float GetReward(const RLGC::Player& p, const RLGC::GameState& s, bool isFinal) override {
			return (p.prevAction.throttle == 1.0f) ? 1.0f : 0.0f;
		}
	};

	// MECHANISM-DEBUG ONLY: state-CONDITIONAL bandit. +1 iff (throttle == 1) matches
	// (ball on the attacking half, team-normalized). Optimal policy = 1.0 but requires
	// correctly-paired states; any state<->(action,advantage) row misalignment caps
	// the score near the unconditional optimum (~0.5).
	class StateBanditDebugReward : public RLGC::Reward {
	public:
		virtual float GetReward(const RLGC::Player& p, const RLGC::GameState& s, bool isFinal) override {
			float teamY = (p.team == Team::BLUE) ? s.ball.pos.y : -s.ball.pos.y;
			bool wantThrottle = teamY > 0;
			return ((p.prevAction.throttle == 1.0f) == wantThrottle) ? 1.0f : 0.0f;
		}
	};

	// MECHANISM-DEBUG ONLY: action-INDEX bandit per coordinator spec. Recovers the LUT
	// index from the executed controls (first matching row; note the table contains a
	// few duplicate control-tuples, so the reward is really a function of controls).
	// mode "half": +1 if idx < 45 else -1  (entropy floor = log(45)/log(90) = 0.846!)
	// mode "single": +1 if idx == 17 else -1 (floor ~ log(2)/log(90) = 0.15)
	class IndexBanditDebugReward : public RLGC::Reward {
	public:
		bool single;
		std::vector<RLGC::Action> table;

		IndexBanditDebugReward(bool single) : single(single) {
			RLGC::DefaultAction parser = {};
			table = parser.actions;
		}

		int IndexOf(const RLGC::Action& a) const {
			for (int i = 0; i < (int)table.size(); i++) {
				bool same = true;
				for (int j = 0; j < 8; j++)
					same &= (table[i][j] == a[j]);
				if (same)
					return i;
			}
			return -1;
		}

		virtual float GetReward(const RLGC::Player& p, const RLGC::GameState& s, bool isFinal) override {
			int idx = IndexOf(p.prevAction);
			if (single)
				return (idx == 17) ? 1.0f : -1.0f;
			else
				return (idx >= 0 && idx < 45) ? 1.0f : -1.0f;
		}
	};

	// Port of rlgym_tools BoostChangeReward (sqrt(0.01 * boost) activation; boost is 0-100 both sides)
	class BoostChangeReward : public RLGC::Reward {
	public:
		float gainWeight, loseWeight;
		std::unordered_map<uint32_t, float> resetVals = {}; // carId -> activation at reset

		BoostChangeReward(float gainWeight = 1.0f, float loseWeight = 1.0f)
			: gainWeight(gainWeight), loseWeight(loseWeight) {}

		virtual void Reset(const RLGC::GameState& initialState) override {
			resetVals.clear();
			for (auto& p : initialState.players)
				resetVals[p.carId] = sqrtf(0.01f * p.boost);
		}

		virtual float GetReward(const RLGC::Player& p, const RLGC::GameState& s, bool isFinal) override {
			float prevVal;
			if (p.prev) {
				prevVal = sqrtf(0.01f * p.prev->boost);
			} else {
				auto itr = resetVals.find(p.carId);
				prevVal = (itr != resetVals.end()) ? itr->second : sqrtf(0.01f * p.boost);
			}
			float delta = sqrtf(0.01f * p.boost) - prevVal;
			return delta * (delta > 0 ? gainWeight : loseWeight);
		}
	};

	// PAD_PERCEPTION era replacement for BoostChangeReward: linear, gain-only.
	// No spend term, no sqrt -> no mint-and-starve exploit (BoostChange's
	// asymmetric potential paid +0.65 per pickup->spend cycle and made
	// potential-per-boost maximal near zero, so living starved was optimal).
	class BoostPickupReward : public RLGC::Reward {
	public:
		std::unordered_map<uint32_t, float> resetBoost = {}; // carId -> boost at reset

		virtual void Reset(const RLGC::GameState& initialState) override {
			resetBoost.clear();
			for (auto& p : initialState.players)
				resetBoost[p.carId] = p.boost;
		}

		virtual float GetReward(const RLGC::Player& p, const RLGC::GameState& s, bool isFinal) override {
			float prevBoost;
			if (p.prev) {
				prevBoost = p.prev->boost;
			} else {
				auto itr = resetBoost.find(p.carId);
				prevBoost = (itr != resetBoost.end()) ? itr->second : p.boost;
			}
			float delta = 0.01f * (p.boost - prevBoost);
			return delta > 0 ? delta : 0.0f;
		}
	};

	// Per-step payout proportional to boost currently held (0..1). Unlike the
	// potential-shaped BoostChange, holding steady keeps paying — this is the
	// only compiled reward that can express "save your boost". Added for the
	// 2026-08-14 learning-capability probe; weight 0 / key absent in era files.
	class BoostHoldReward : public RLGC::Reward {
	public:
		virtual float GetReward(const RLGC::Player& p, const RLGC::GameState& s, bool isFinal) override {
			return 0.01f * p.boost;
		}
	};
}
