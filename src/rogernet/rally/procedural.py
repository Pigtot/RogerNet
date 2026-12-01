# ------------------------------------------------------------
# procedural.py — PROCEDURAL event-based rally continuation (a labelled baseline, not learned).
#
# Steps, for each of K candidate futures ("sampled rally continuations"):
#   1. start from the state estimated from the observed prefix (estimate.py)
#   2. fly the ball with physics + explicit bounces; decide whether the point ends (net / out /
#      unreachable) or who can reach the ball, when and where
#   3. move BOTH players consistently with that event (receiver runs to the contact spot after
#      a reaction delay; the last hitter recovers toward the middle)
#   4. at a racket contact, choose an outgoing ball velocity (shot) and continue
#   5. stop at the point's end, after `max_contacts` future contacts, or at the time limit
#
# Coupling: one shared random stream per candidate drives ALL of its choices, and every player
# movement is computed from that candidate's own ball path, so a candidate is one coherent
# future — never a ball from one sample glued to players from another.
#
# Candidate rule (declared before seeing any truth): candidate k fixes the class of the NEXT
# predicted shot (A = cross-court, B = down-the-line, C = middle; the first shot is the intended
# shot without execution error); later shots are sampled from the simulator's own policy with
# the fixed seed (seed, k). Candidates are UNWEIGHTED: no probabilities are claimed.
#
# Honesty note: on synthetic data this baseline shares the simulator's rules (physics, shot
# families, running model). It is a reference for what perfect rule-knowledge gives, not
# evidence that the rules match real tennis.
# ------------------------------------------------------------

from __future__ import annotations

import numpy as np

from rogernet.rally.estimate import StateEstimate
from rogernet.rally.world import SHOT_CLASSES, Rally, WorldConfig, continue_rally, policy_shot

SCENARIO_NAMES = ("A", "B", "C", "D", "E")


def procedural_candidates(est: StateEstimate, cfg: WorldConfig, *, K: int = 3, seed: int = 0,
                          max_contacts: int = 3, horizon_s: float = 3.0) -> list[tuple[str, Rally, str]]:
    """K coupled futures → [(scenario id, rollout, description of the rule)]."""
    out = []
    for k in range(K):
        rng = np.random.default_rng([seed, k])
        first_cls = SHOT_CLASSES[k % len(SHOT_CLASSES)]

        def choose(ctx, rng=rng, first_cls=first_cls):
            if ctx.index == 0:
                return policy_shot(ctx, rng, cfg, cls=first_cls, noise=False)
            return policy_shot(ctx, rng, cfg)

        roll = continue_rally(est.state, cfg, choose, max_contacts=max_contacts, horizon_s=horizon_s)
        out.append((SCENARIO_NAMES[k], roll,
                    f"next predicted shot = intended {first_cls} (no execution error); later shots "
                    f"sampled from the simulator policy with seed ({seed}, {k})"))
    return out
