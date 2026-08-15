#pragma once
// Port of rlgym TimeoutCondition (truncation). No equivalent exists in RLGymCPP.
#include <RLGymCPP/TerminalConditions/TerminalCondition.h>

namespace BotEnv {
	class TimeoutCondition : public RLGC::TerminalCondition {
	public:
		float maxTime; // Seconds
		float elapsed = 0;

		TimeoutCondition(float maxTimeSeconds) : maxTime(maxTimeSeconds) {}

		virtual void Reset(const RLGC::GameState& initialState) override {
			elapsed = 0;
		}

		virtual bool IsTerminal(const RLGC::GameState& currentState) override {
			elapsed += currentState.deltaTime;
			return elapsed >= maxTime;
		}

		virtual bool IsTruncation() override {
			return true;
		}
	};
}
