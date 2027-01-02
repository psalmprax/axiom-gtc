"""Bounded exact one-observable XOR posterior, for independent fault locations.

The error is the sum of *nonnegative* min(P(s,0), P(s,1)) terms,
not the difference of numbers near one. No probabilities are quantized,
discarded or renormalized. This certifies the supplied categorical model,
not its physical fidelity. Use Fraction for intended decimal probabilities;
float inputs are interpreted as their exact binary values.
"""
from fractions import Fraction
from math import isfinite, lcm


class ExactMassBudgetExceeded(ValueError):
    """The exact verifier refused a model exceeding its work budget."""


def exact_logical_mass(
    locations, n, selected=None, *, max_states=65536,
    max_updates=2000000, max_locations=10000, max_denominator_bits=16384,
):
    """Return (sparse MAP decisions, exact Fraction failure).

    A missing syndrome is unreachable, so its decision is conventionally 0.
    Ties are resolved to 0. If selected is supplied, use only those detector
    bits, in their given order, preserving the logical bit.
    """
    if type(n) is not int or not 0 <= n <= 24:
        raise ValueError("syndrome dimension")
    budgets = (max_states, max_updates, max_locations, max_denominator_bits)
    if any(type(x) is not int or x < 1 for x in budgets):
        raise ValueError("exact mass budgets")
    ids = list(range(n)) if selected is None else list(selected)
    if any(type(i) is not int or not 0 <= i < n for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("projection")
    logical_bit = 1 << len(ids)
    dist = {0: 1}
    denominator_bound = 1
    updates = 0
    for i, loc in enumerate(locations, 1):
        if i > max_locations:
            raise ExactMassBudgetExceeded("location budget")
        factor = {}
        total = Fraction()
        local_denominator = 1
        for mask, p in loc:
            updates += 1
            if updates > max_updates:
                raise ExactMassBudgetExceeded("update budget")
            if type(mask) is not int or not 0 <= mask < 1 << (n + 1):
                raise ValueError("signature")
            if isinstance(p, bool) or not isinstance(p, (int, float, Fraction)):
                raise ValueError("probability")
            if isinstance(p, float) and not isfinite(p):
                raise ValueError("probability")
            if not 0 <= p <= 1:
                raise ValueError("probability")
            p = Fraction(p)
            local_denominator = lcm(local_denominator, p.denominator)
            if local_denominator.bit_length() > max_denominator_bits:
                raise ExactMassBudgetExceeded("denominator budget")
            total += p
            if total > 1:
                raise ValueError("simplex")
            if p:
                mapped = ((mask >> n) * logical_bit
                          + sum(((mask >> q) & 1) << j for j, q in enumerate(ids)))
                factor[mapped] = factor.get(mapped, Fraction()) + p
                if len(factor) > max_states:
                    raise ExactMassBudgetExceeded("state budget")
        if total < 1:
            factor[0] = factor.get(0, Fraction()) + 1 - total
        if len(factor) > max_states:
            raise ExactMassBudgetExceeded("state budget")
        if factor == {0: Fraction(1)}:
            continue
        denominator_bound *= local_denominator
        if denominator_bound.bit_length() > max_denominator_bits:
            raise ExactMassBudgetExceeded("denominator budget")
        updates += len(dist) * len(factor)
        if updates > max_updates:
            raise ExactMassBudgetExceeded("update budget")
        # All paths share the product denominator. Convert each factor once
        # and accumulate integer numerators without per-edge fraction GCDs.
        weights = {k: v.numerator * (local_denominator // v.denominator)
                   for k, v in factor.items()}
        new = {}
        for a, p in dist.items():
            for b, q in weights.items():
                k = a ^ b
                new[k] = new.get(k, 0) + p * q
                if len(new) > max_states:
                    raise ExactMassBudgetExceeded("state budget")
        dist = new
    syndromes = {k & (logical_bit - 1) for k in dist}
    decisions = {}
    failure_mass = 0
    for s in syndromes:
        p0 = dist.get(s, 0)
        p1 = dist.get(s | logical_bit, 0)
        decisions[s] = int(p1 > p0)
        failure_mass += min(p0, p1)
    failure = Fraction(failure_mass, denominator_bound)
    if sum(dist.values()) != denominator_bound or not 0 <= failure <= Fraction(1, 2):
        raise ArithmeticError("exact posterior invariants")
    return decisions, failure
