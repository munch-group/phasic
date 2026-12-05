"""nbscan patterns (copied from experiments/core_ssot/p0b_plan/nbscan_p0b.py) for refactor phase 0b (determinism, rule R14: address order
-> index order in src/c/phasic.c). Used with
  pixi run python scripts/nbscan.py --src /Users/kmt/phasic \
      --patterns scripts/nbscan_patterns/core_ssot_p0b.py
All labels are listed per notebook.
- B1: reward-transformed graphs (edge order, serialize(), weights' last digits,
  read-outs and seeded sample() on them all change).
- B2: model builders / fits given rewards (the FFI rewarded path reward-
  transforms per theta, so pdf/moments change in the last digits and fits and
  FD gradients amplify that).
- B3: moment-type read-outs (last digits change on CONSTANT graphs only; the
  scan cannot tell constant from parameterized graphs, so this over-lists).
- B4: method_of_moments / probability_matching (moment-based estimators on
  constant read-outs; review 1 m9).
Limitation: B1 lists cells that CALL reward_transform, not later cells that
use the transformed graph.
"""
PATS = {
    'B1 reward_transform': r'reward_transform',
    'B2 rewards given to a model/fit': r'(pmf_from_graph|pmf_and_moments_from_graph|moments_from_graph|\.svgd\(|SVGD\(|mcmc|MCMC\(|reward_visit_probability|zero_inflat)[\s\S]*rewards\s*=',
    'B4 moment-matching estimators': r'method_of_moments|probability_matching',
    'B3 moment read-outs': r'\.(expectation|variance|covariance|moments|expected_waiting_time|expected_sojourn_time|expectation_discrete|variance_discrete|covariance_discrete|moments_discrete)\(',
}
LIST_PREFIXES = ('B1', 'B2', 'B3', 'B4')
