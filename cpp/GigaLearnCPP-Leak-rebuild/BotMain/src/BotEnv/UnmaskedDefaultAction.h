#pragma once
// DefaultAction's 90-entry table is verified identical to rlgym's LookupTableAction,
// but Python training never used action masking — so disable the mask for parity.
#include <RLGymCPP/ActionParsers/DefaultAction.h>

namespace BotEnv {
	class UnmaskedDefaultAction : public RLGC::DefaultAction {
	public:
		virtual std::vector<uint8_t> GetActionMask(const RLGC::Player& player, const RLGC::GameState& state) override {
			return std::vector<uint8_t>(GetActionAmount(), true);
		}
	};
}
