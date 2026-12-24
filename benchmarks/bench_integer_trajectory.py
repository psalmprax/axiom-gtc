"""Exact cubic and quadratically coupled integer dynamics with held-out initial states."""
import argparse
import json
from pathlib import Path
from math import prod
from scientia_x.polynomial_trajectory import infer, state_at
from metrology.integer_trajectory import certify


def step(state, transition):
    return [sum(c*prod(x**e for x,e in zip(state,powers)) for c,powers in terms)
            for terms in transition]


def run():
    rows = []
    for power in (2,3):
        transition = [[[1,[1,0,0]],[1,[0,0,0]]],
                      [[1,[0,1,0]],[1,[power,0,0]]],
                      [[1,[0,0,1]],[1,[1,1,0]]]]
        for initial in ([0,0,0],[2,-3,1],[-4,2,7]):
            observations = [initial]
            for _ in range(15):
                observations.append(step(observations[-1],transition))
            fitted = infer(observations)
            receipt = certify(initial,transition,fitted)
            state = initial
            for _ in range(1000):
                state = step(state,transition)
            if state_at(fitted,1000)!=state:
                raise ArithmeticError("trajectory disagreement")
            rows.append(dict(power=power,initial=initial,coordinates=fitted,proof=receipt,
                             state_1e9=state_at(fitted,10**9)))
    # Incorrect transition with the same initial value must fail independently.
    try:
        certify(initial,transition[:-1]+[[[1,[0,0,1]]]],fitted)
    except ValueError:
        return dict(cases=rows,altered_transition_rejected=True)
    raise ArithmeticError("incorrect transition accepted")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.parse_args().output.write_text(json.dumps(run(),indent=2)+"\n")
