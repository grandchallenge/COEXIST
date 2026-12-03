# A relational mathematics of agency

## Robust recourse

A finite turn-based transition system has states, directed edges, and an owner for each state. For a chosen agent i and relief set R, start with W(0)=R. At step n+1 retain W(n), add states controlled by i with at least one successor in W(n), and add states controlled by others with all successors in W(n). Assume each state has a successor (terminal self-loops). The increasing sequence stabilizes at exactly the states from which i can force finite-time reachability of R: induction yields a bounded winning strategy, and the complement of the fixed point admits an obstruction strategy.

An illustrative preservation lemma: a map preserves owners and relief, preserves forward edges at i-owned states, and lifts all target successors at other-owned states. Induction on n shows it maps W(n) into the corresponding W(n). Such maps compose. This is standard alternating-simulation-style reasoning, not a novel certified theorem.

## Generative agency

For a given relational state s, define the experimental empowerment dividend as the expected difference between the actor's cumulative return after a capability transfer and after private work, holding the partner fixed and pairing random inputs. Measure the recipient's independent capability changes separately. Positive values on both axes are evidence of a bounded mutually beneficial action, not proof of universal welfare improvement. A policy comparison and a single-action causal contrast are different estimands.

## Scope

These candidate constructions do not define consciousness, prove the existence of suffering, or confer legitimate authority on every available action. They motivate future constructive verification in Agda after the mechanisms have been isolated empirically. No machine-checked theorem is asserted here.
