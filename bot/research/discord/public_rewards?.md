are there any public rewards?
biw [.net], 
OP
 — 19:12
looking for ones made for gigalearn, but if yall got any made for rlgym ppo or stuff like that then i could try translating it to ggl.
biw [.net], 
OP
 — 19:12
maybe something that could make my bot speedflip or airdribble
id love to get my hands on rewards that could make my bot do that
redd on the track ⚔ | Daimon's [FICS], Icône de rôle, Verified — 19:12
no
biw [.net], 
OP
 — 19:12
ok
redd on the track ⚔ | Daimon's [FICS], Icône de rôle, Verified — 19:12
there aren't
biw [.net], 
OP
 — 19:13
sad
redd on the track ⚔ | Daimon's [FICS], Icône de rôle, Verified — 19:13
https://github.com/RLGym/rlgym-tools/tree/main/rlgym_tools/rocket_league/reward_functions
GitHub
rlgym-tools/rlgym_tools/rocket_league/reward_functions at main · R...
Extra tools for RLGym. Contribute to RLGym/rlgym-tools development by creating an account on GitHub.
Extra tools for RLGym. Contribute to RLGym/rlgym-tools development by creating an account on GitHub.
biw [.net], 
OP
 — 19:13
how would one go about making a reward for airdribbles?
ooo
ok
redd on the track ⚔ | Daimon's [FICS], Icône de rôle, Verified — 19:13
try rewarding for touch height
or something
a bunch of touches high up along an arc from the air dribble start pos
biw [.net], 
OP
 — 19:13
woah what is this
 class FlipResetReward(RewardFunction[AgentID, GameState, float]):
    def __init__(self, obtain_flip_weight: float = 1.0, hit_ball_weight: float = 1.0):
        self.obtain_flip_weight = obtain_flip_weight
        self.hit_ball_weight = hit_ball_weight

        self.prev_state = None
        self.has_reset = None
        self.has_flipped = None

    def reset(self, agents: List[AgentID], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        self.prev_state = initial_state
        self.has_reset = set()
        self.has_flipped = set()

    def get_rewards(self, agents: List[AgentID], state: GameState, is_terminated: Dict[AgentID, bool],
                    is_truncated: Dict[AgentID, bool], shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        rewards = {k: 0.0 for k in agents}
        for agent in agents:
            car = state.cars[agent]
            if car.ball_touches > 0 and car.has_flip and not self.prev_state.cars[agent].has_flip:
                down = -car.physics.up
                car_ball = state.ball.position - car.physics.position
                cossim_down_ball = cosine_similarity(down, car_ball)
                if cossim_down_ball > 0.5 ** 0.5:  # 45 degrees
                    self.has_reset.add(agent)
                    rewards[agent] = self.obtain_flip_weight
            elif car.on_ground:
                self.has_reset.discard(agent)
                self.has_flipped.discard(agent)
            elif car.is_flipping and agent in self.has_reset:
                self.has_reset.remove(agent)
                self.has_flipped.add(agent)
            if car.ball_touches > 0 and agent in self.has_flipped:
                self.has_flipped.remove(agent)
                rewards[agent] = self.hit_ball_weight
        self.prev_state = state
        return rewards
 
redd on the track ⚔ | Daimon's [FICS], Icône de rôle, Verified — 19:13
if your reward can measure where the bot started the air dribble you could reward following an arc
into the opponent goal
 [.net], 
biw [.net], 
OP
 — 19:14
does this work?
redd on the track ⚔ | Daimon's [FICS], Icône de rôle, Verified — 19:15
https://tryitands.ee/

 [FICS], 
biw [.net], 
OP
 — 19:16
trying it might fry bot but ok
oooo
u think this would work as a air dribble reward? dont you dare say try it and see, i need a expert opinion
from typing import List, Dict, Any

import numpy as np
from rlgym.api import RewardFunction, AgentID
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import BACK_WALL_Y

message.txt
4 Ko
redd on the track ⚔ | Daimon's [FICS], Icône de rôle, Verified — 19:18
https://tryitands.ee/

i don't know what works for you
 [FICS], 
biw [.net], 
OP
 — 19:18
bro 😭
redd on the track ⚔ | Daimon's [FICS], Icône de rôle, Verified — 19:19
i'm not making your bot
biw [.net], 
OP
 — 19:19
ok bro
redd on the track ⚔ | Daimon's [FICS], Icône de rôle, Verified — 19:19
i hear @eiddor isn't maestro has had success with it
biw [.net], 
OP
 — 19:19
woahhhh, hes nexto nillier
redd on the track ⚔ | Daimon's [FICS], Icône de rôle, Verified — 19:22
hi eiddor :3
biw [.net], 
OP
 — 19:23
shhhh]
i think hes putting his rewards here
 [.net], 
eiddor isn't maestro [OLD],  — 19:24
Everything is try it and see because everything works with or against everything else.  A reward can be good but if you have another reward that is telling the agent something different, then you will have a problem.

Don't bother trying to vet an air dribble reward until you have enough experience to evaluate it yourself.   All of this stuff is trial-and-error and that's your job.  That particular reward can be effective but you need to tune it carefully with the rest of your rewards, especially if you already have aerial stuff.
hi @redd on the track ⚔ | Daimon's  ❤️
 [OLD], 
biw [.net], 
OP
 — 19:24
hey this isnt a reward

 [OLD], 
redd on the track ⚔ | Daimon's [FICS], Icône de rôle, Verified — 19:25
hii :3
hope you're doing good man
eiddor isn't maestro [OLD],  — 19:25
sos man sos
 [OLD], 
biw [.net], 
OP
 — 19:26
@redd on the track ⚔ | Daimon's i think he needs help
hes saying sos



