#pragma once
// Seer thesis sec. 3.10.1 (Walo 2022, ETH): "The game is reset to a state in which
// the ball is flying in the air and the cars are positioned on the ground. This
// reset is intended to promote aerial training."
//
// WHY THIS EXISTS: measured on the 1230M checkpoint, the bot had touched the ball
// above RAMP_HEIGHT exactly 0 times out of 22 touch events, with a mean touch
// height of 107 -- i.e. the ball is resting on the ground at every single touch.
// A reward for aerial play produces no gradient if the situation never arises;
// this setter makes it arise. See REWARD_SPEC_V2.md.
//
// Cars spawn with generous boost ON PURPOSE: an aerial is impossible without it,
// so a drill state that spawns kickoff boost would teach nothing.
//
// CAVEAT worth remembering (Louis, 2026-08-12): this is copied from a bot that
// reached Platinum I, and we already draw 70% of states from high-rank replays
// which contain airborne balls of their own. Whether this adds anything over the
// replay states is exactly what arm B1 is meant to answer -- do not assume it does.
#include <RLGymCPP/StateSetters/StateSetter.h>

namespace BotEnv {
	class AirPracticeState : public RLGC::StateSetter {
	public:
		virtual void ResetArena(Arena* arena) override {
			using RocketSim::Math::RandFloat;

			// Resets boost pads, scores and everything else to a clean slate
			arena->ResetToRandomKickoff();

			constexpr float
				BALL_X_MAX = 2500, BALL_Y_MAX = 3200,
				BALL_Z_MIN = 600, BALL_Z_MAX = 1700;

			BallState bs = {};
			bs.pos = Vec(
				RandFloat(-BALL_X_MAX, BALL_X_MAX),
				RandFloat(-BALL_Y_MAX, BALL_Y_MAX),
				RandFloat(BALL_Z_MIN, BALL_Z_MAX));
			// Mild velocity so the ball is genuinely in flight rather than hanging
			// motionless, which would be a physically impossible state to learn from.
			bs.vel = Vec(RandFloat(-400, 400), RandFloat(-700, 700), RandFloat(-300, 250));
			arena->ball->SetState(bs);

			for (Car* car : arena->_cars) {
				CarState cs = {};
				// On the ground, offset from the ball so the aerial has to be driven to
				// rather than simply jumped into.
				cs.pos = Vec(
					RS_CLAMP(bs.pos.x + RandFloat(-1600, 1600), -3900.f, 3900.f),
					RS_CLAMP(bs.pos.y + RandFloat(-2400, 2400), -4800.f, 4800.f),
					17.f);

				// Face roughly toward the ball (with jitter) so the drill starts
				// solvable -- a car spawned facing away spends the whole episode turning.
				Vec toBall = bs.pos - cs.pos;
				float yaw = atan2f(toBall.y, toBall.x) + RandFloat(-0.4f, 0.4f);
				cs.rotMat = Angle(yaw, 0, 0).ToRotMat();

				cs.vel = Vec(0, 0, 0);
				cs.angVel = Vec(0, 0, 0);
				cs.boost = RandFloat(50, 100);
				car->SetState(cs);
			}
		}
	};
}
