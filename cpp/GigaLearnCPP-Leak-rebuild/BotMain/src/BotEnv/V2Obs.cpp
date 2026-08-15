#include "V2Obs.h"

#include <algorithm>

using namespace RLGC;

namespace BotEnv {

	// Python-property equivalents (py-rlgym rocket_league/api/car.py)
	static bool Py_OnGround(const CarState& c) {
		int wheels = c.wheelsWithContact[0] + c.wheelsWithContact[1] + c.wheelsWithContact[2] + c.wheelsWithContact[3];
		return wheels >= 3;
	}
	static bool Py_IsBoosting(const CarState& c) { return c.timeSpentBoosting > 0; }
	static bool Py_IsSupersonic(const CarState& c) { return c.supersonicTime > 0; }
	static bool Py_HasFlip(const CarState& c) {
		return !c.hasDoubleJumped && !c.hasFlipped && c.airTimeSinceJump < RLConst::DOUBLEJUMP_MAX_DELAY;
	}
	static bool Py_CanFlip(const CarState& c) {
		return !Py_OnGround(c) && !c.lastControls.jump && Py_HasFlip(c);
	}
	static bool Py_IsFlipping(const CarState& c) {
		return c.hasFlipped && c.flipTime < RLConst::FLIP_TORQUE_TIME;
	}

	// Rotate world vector v into the origin car's frame:
	// python: v @ rot_mtx, with numpy rot_mtx columns = (forward, right, up)
	static Vec ToLocal(const Vec& v, const RotMat& origin) {
		return Vec(v.Dot(origin.forward), v.Dot(origin.right), v.Dot(origin.up));
	}

	// Column j of M_rel = M_target @ M_origin^T (numpy convention, columns = f/r/u).
	// M_rel[i][j] = sum_k basis_t_k[i] * basis_o_k[j]
	static Vec RelRotColumn(const RotMat& target, const RotMat& origin, int j) {
		return target.forward * origin.forward[j]
			 + target.right * origin.right[j]
			 + target.up * origin.up[j];
	}

	static Vec InvertVec(const Vec& v) { return Vec(-v.x, -v.y, v.z); }

	// 20-float car block (relative_default_obs.py _make_player_obs).
	// physics passed pre-transformed (absolute/inverted for self, relative for others).
	static void AddPlayerBlock(
		FList& obs,
		const Vec& pos, const Vec& forward, const Vec& up, const Vec& vel, const Vec& angVel,
		const CarState& car) {

		obs += pos * V2Obs::POS_COEF;
		obs += forward;
		obs += up;
		obs += vel * V2Obs::LIN_VEL_COEF;
		obs += angVel * V2Obs::ANG_VEL_COEF;
		obs += car.boost * V2Obs::BOOST_COEF;
		obs += car.demoRespawnTimer;
		obs += (float)Py_OnGround(car);
		obs += (float)Py_IsBoosting(car);
		obs += (float)Py_IsSupersonic(car);
	}

	void V2Obs::Reset(const GameState& initialState) {
		if (!predTracker) {
			if (initialState.lastArena)
				predTracker = new RocketSim::BallPredTracker(initialState.lastArena, NUM_PRED_TICKS);
		} else {
			predTracker->ForceUpdateAllPred(initialState.ball);
		}
		lastPredTickCount = initialState.lastTickCount;
	}

	FList V2Obs::BuildObs(const Player& player, const GameState& state) {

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

		// Ball relative to the agent's car (ALWAYS the non-inverted physics, even for orange)
		{
			obs += ToLocal(state.ball.pos - player.pos, player.rotMat) * POS_COEF;
			obs += ToLocal(state.ball.vel - player.vel, player.rotMat) * LIN_VEL_COEF;
			obs += ToLocal(state.ball.angVel, player.rotMat) * ANG_VEL_COEF;
		}

		// Boost pad cooldown timers (inverted pad order for orange)
		// NOTE: Using the fields directly; GameState::GetBoostPadTimers() has its
		// inverted/normal branches swapped in this GigaLearn version.
		{
			const auto& timers = inverted ? state.boostPadTimersInv : state.boostPadTimers;
			for (float t : timers)
				obs += t * PAD_TIMER_COEF;
		}

		// Partially-observable flags of self
		{
			obs += (float)player.lastControls.jump; // is_holding_jump
			obs += player.handbrakeVal;             // handbrake (float 0..1)
			obs += (float)player.hasJumped;
			obs += (float)player.isJumping;
			obs += (float)player.hasFlipped;
			obs += (float)Py_IsFlipping(player);
			obs += (float)player.hasDoubleJumped;
			obs += (float)Py_CanFlip(player);
			obs += player.airTimeSinceJump;
		}

		// Self car block: absolute frame, mirrored for orange
		{
			Vec pos = player.pos, vel = player.vel, angVel = player.angVel;
			Vec forward = player.rotMat.forward, up = player.rotMat.up;
			if (inverted) {
				pos = InvertVec(pos); vel = InvertVec(vel); angVel = InvertVec(angVel);
				forward = InvertVec(forward); up = InvertVec(up);
			}
			AddPlayerBlock(obs, pos, forward, up, vel, angVel, player);
		}

		// Other cars: relative frame (origin = agent's actual physics, never inverted).
		// Deterministic ordering: sort by (team, carId) = blue creation order first.
		{
			std::vector<const Player*> others = {};
			for (auto& p : state.players)
				if (p.carId != player.carId)
					others.push_back(&p);
			std::sort(others.begin(), others.end(),
				[](const Player* a, const Player* b) {
					if (a->team != b->team)
						return (int)a->team < (int)b->team;
					return a->carId < b->carId;
				}
			);

			FList allies = {}, enemies = {};
			allies.reserve(20 * (ZERO_PADDING - 1));
			enemies.reserve(20 * ZERO_PADDING);
			for (const Player* other : others) {
				FList& target = (other->team == player.team) ? allies : enemies;
				Vec relPos = ToLocal(other->pos - player.pos, player.rotMat);
				Vec relVel = ToLocal(other->vel - player.vel, player.rotMat);
				Vec relAngVel = ToLocal(other->angVel, player.rotMat);
				Vec relForward = RelRotColumn(other->rotMat, player.rotMat, 0);
				Vec relUp = RelRotColumn(other->rotMat, player.rotMat, 2);
				AddPlayerBlock(target, relPos, relForward, relUp, relVel, relAngVel, *other);
			}

			allies.resize(20 * (ZERO_PADDING - 1), 0.f);  // Zero-pad to 2 allies
			enemies.resize(20 * ZERO_PADDING, 0.f);       // Zero-pad to 3 enemies
			obs += allies;
			obs += enemies;
		}

		// Previous parsed action (8)
		for (float v : player.prevAction)
			obs += v;

		// Ball prediction samples: absolute frame, mirrored for orange
		{
			for (int i = 0; i < NUM_PRED_SAMPLES; i++) {
				int tick = PRED_SAMPLE_TICKS[i];
				RG_ASSERT(tick < predTracker->predData.size());
				const BallState& bs = predTracker->predData[tick];
				Vec pos = bs.pos, vel = bs.vel;
				if (inverted) {
					pos = InvertVec(pos);
					vel = InvertVec(vel);
				}
				obs += pos * POS_COEF;
				obs += vel * LIN_VEL_COEF;
			}
		}

		RG_ASSERT(obs.size() == OBS_SIZE);

		// Frozen rlgym-ppo scalar standardization
		if (!isnan(obsMean0)) {
			for (float& v : obs)
				v = RS_CLAMP((v - obsMean0) / obsStd0, -5.f, 5.f);
		}

		return obs;
	}
}
