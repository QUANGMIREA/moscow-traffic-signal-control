"""Deterministic development-only selection for the preregistered 5.42 grid."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from statistics import mean

from teacher_revision_common import LB, SEEDS, need

DEMANDS = tuple(range(85001, 85011))


@dataclass(frozen=True)
class Candidate:
    family: str
    beta: float
    spillback_weight: float

    @property
    def id(self):
        return f'{self.family}_b{self.beta:.2f}_l{self.spillback_weight:.2f}'


SIGNED = tuple(Candidate('signed', b, 0.) for b in (0., .03, .05, .10, .20, .30))
ABS = tuple(Candidate('ABS', b, 0.) for b in (.05, .10, .20))
SP = tuple(Candidate('SP', 0., weight) for weight in (.10, .30))
RULE = ('Find the minimum mean T_LB using all cases. Shortlist candidates no more than 1.0 s '
        'above that minimum. Select highest completion, then lowest mean teleports, then fixed grid order.')


def pick(candidates, indexed, demands=DEMANDS, seeds=SEEDS):
    scores = []
    for candidate in candidates:
        rows = [indexed[candidate.id, d, s] for d, s in product(demands, seeds)]
        scores.append({'id': candidate.id, 'T_LB_s': mean(row[LB] for row in rows),
                       'completion_pct': mean(row['cohort_completion_pct'] for row in rows),
                       'teleports_per_run': mean(row['teleports'] for row in rows)})
    cutoff = min(s['T_LB_s'] for s in scores) + 1.
    for score in scores:
        score['shortlisted'] = score['T_LB_s'] <= cutoff
    eligible = [s for s in scores if s['shortlisted']]
    chosen = min(eligible, key=lambda s: (-s['completion_pct'], s['teleports_per_run']))
    return next(c for c in candidates if c.id == chosen['id']), scores


def index(rows, candidates):
    expected = {(c.id, d, s) for c, d, s in product(candidates, DEMANDS, SEEDS)}
    indexed = {}
    for row in rows:
        key = (row['candidate'], row['demand'], row['seed'])
        need(key in expected and key not in indexed and row['scale'] == 4,
             f'Unexpected, non-dev, or duplicate case {key}')
        indexed[key] = row
    need(set(indexed) == expected, 'Incomplete development selection grid')
    return indexed


def choose_combo(rows):
    indexed = index(rows, (*SIGNED, *ABS, *SP))
    best_abs, abs_scores = pick(ABS, indexed)
    best_sp, sp_scores = pick(SP, indexed)
    combo = Candidate('ABS-SP', best_abs.beta, best_sp.spillback_weight)
    return combo, {'ABS': abs_scores, 'SP': sp_scores, 'rule': RULE, 'development_only': True}


def choose_modified(rows, combo):
    candidates = (*ABS, *SP, combo)
    indexed = index(rows, (*SIGNED, *candidates))
    best, scores = pick(candidates, indexed)
    _, signed_scores = pick(SIGNED, indexed)
    omit_demand = {d: pick(candidates, indexed, demands=tuple(i for i in DEMANDS if i != d))[0].id
                   for d in DEMANDS}
    omit_model_seed = {s: pick(candidates, indexed, seeds=tuple(i for i in SEEDS if i != s))[0].id
                       for s in SEEDS}
    return best, {'modified_scores': scores, 'signed_scores': signed_scores,
                  'leave_one_demand_out': omit_demand, 'leave_one_model_seed_out': omit_model_seed,
                  'rule': RULE, 'development_only': True}


def self_test():
    rows = {(c.id, DEMANDS[0], SEEDS[0]): {LB: val, 'cohort_completion_pct': completion,
                                         'teleports': teleports}
            for c, val, completion, teleports in zip(ABS, (200., 201., 201.01), (90., 95., 100.), (0, 0, 0))}
    picked, scores = pick(ABS, rows, DEMANDS[:1], SEEDS[:1])
    assert picked == ABS[1] and [s['shortlisted'] for s in scores] == [True, True, False]
    assert len((*SIGNED, *ABS, *SP)) * len(DEMANDS) * len(SEEDS) == 550
    print('PASS 5.42 development-only selection rule and grid size')


if __name__ == '__main__':
    self_test()
