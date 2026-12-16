"""Opt-in amortization policy for independently profiled exact projections.

The selector performs no trial execution and changes no default dispatch.
Timing intervals and observed process peaks are evidence, not future guarantees.
"""
from dataclasses import dataclass
from string import hexdigits

from .bounds import bounded_items, budget

_MAX_PROFILE_VALUE = (1 << 63) - 1
_MAX_ROUTES = 8
_MAX_CALLS = 10_000_000
_MAX_ROUTE_NAME = 40
_SCALE = 10_000


def _interval(value):
    if type(value) is not tuple or len(value) != 2:
        raise TypeError('timing interval must be a tuple of two integer nanosecond values')
    low, high = (budget(x, _MAX_PROFILE_VALUE) for x in value)
    if low > high:
        raise ValueError('reversed timing interval')


def _optional_bytes(value):
    if value is not None:
        budget(value, _MAX_PROFILE_VALUE)


def _checked_scope(scope):
    if (type(scope) is not str or len(scope) != 64
            or any(c not in hexdigits[:16] for c in scope)):
        raise ValueError('scope must be a lowercase SHA-256')
    return scope


def _checked_clock(clock):
    if type(clock) is not str or clock not in ('wall', 'cpu'):
        raise ValueError('clock must be wall or cpu')
    return clock


@dataclass(frozen=True)
class ProjectionRouteProfile:
    """Measurements of one route for a specific matching workload and clock.

    Scope is a caller-created lowercase SHA-256 identifying the workload,
    machine, software AND exact result contract. Matching strings are
    required; assigning equivalent scope is the caller's responsibility.
    """

    route: str
    scope: str
    clock: str
    setup_ns: tuple
    call_ns: tuple
    peak_rss_bytes: int | None = None
    resident_plan_bytes: int | None = None

    def __post_init__(self):
        if (type(self.route) is not str or not 1 <= len(self.route) <= _MAX_ROUTE_NAME
                or not self.route.isascii() or not all(c.isalnum() or c in '-_' for c in self.route)):
            raise ValueError('invalid route name')
        _checked_scope(self.scope)
        _checked_clock(self.clock)
        _interval(self.setup_ns)
        _interval(self.call_ns)
        _optional_bytes(self.peak_rss_bytes)
        _optional_bytes(self.resident_plan_bytes)


@dataclass(frozen=True)
class ProjectionRouteDecision:
    """A conservative choice, an observed-byte admission result, or abstention."""

    route: str | None
    reason: str
    eligible_totals_ns: tuple
    rejected: tuple


def _matched_profiles(profiles):
    rows = bounded_items(profiles, _MAX_ROUTES)
    if len(rows) < 2:
        raise ValueError('at least two route profiles are required')
    if any(type(x) is not ProjectionRouteProfile for x in rows):
        raise TypeError('expected ProjectionRouteProfile objects')
    if len({r.route for r in rows}) != len(rows):
        raise ValueError('duplicate route profile')
    if len({(r.scope, r.clock) for r in rows}) != 1:
        raise ValueError('profiles must use a matching workload scope and clock')

    return rows


def select_projection_route(profiles, *, expected_calls, minimum_saving_bps=0,
                            max_observed_peak_rss_bytes=None, max_resident_plan_bytes=None,
                            default_route=None):
    """Compare setup + expected_calls * per-call estimates with exact integers.

    Ranges may be observed extrema or externally estimated bounds. A route is
    selected on time only if its upper bound is strictly below every competing
    lower bound after reserving the requested saving margin. If ranges overlap,
    returns no recommendation: the caller keeps its existing path. An
    explicit profiled default optionally permits a choice with a strict
    modeled saving versus that default, even if the faster candidates
    cannot be separated from each other. This is not a fastest-route claim.

    Byte caps admit only measured routes within the stated caps; unknown is
    not zero. A sole admitted route is reported as admission, not a time win.
    Process RSS and retained plan bytes are separate measurements. Neither
    admission nor a predicted timing range enforces a runtime resource limit.
    """
    calls = budget(expected_calls, _MAX_CALLS)
    if not calls:
        raise ValueError('expected_calls must be positive')
    margin = budget(minimum_saving_bps, _SCALE-1)
    _optional_bytes(max_observed_peak_rss_bytes)
    _optional_bytes(max_resident_plan_bytes)
    rows = _matched_profiles(profiles)
    if default_route is not None and (type(default_route) is not str
                                      or not any(r.route == default_route for r in rows)):
        raise ValueError('default route must be a named profile')

    totals, rejected = [], []
    for r in sorted(rows, key=lambda x: x.route):
        problems = []
        for field, measured, cap in (
                ('peak_rss', r.peak_rss_bytes, max_observed_peak_rss_bytes),
                ('resident_plan', r.resident_plan_bytes, max_resident_plan_bytes)):
            if cap is not None and (measured is None or measured > cap):
                problems.append((field, 'unmeasured' if measured is None else 'over_cap'))
        if problems:
            rejected.append((r.route, tuple(problems)))
        else:
            totals.append((r.route, r.setup_ns[0] + r.call_ns[0]*calls,
                           r.setup_ns[1] + r.call_ns[1]*calls))
    chosen = None
    if not totals:
        reason = 'no_admitted_route'
    elif len(totals) == 1:
        chosen, reason = totals[0][0], 'only_admitted_route'
    else:
        reason = 'no_separation'
        route, _, upper = min(totals, key=lambda x: x[2])
        def clears(lower):
            return upper*_SCALE < lower*(_SCALE-margin)

        if all(clears(lower) for competitor, lower, _ in totals if competitor != route):
            chosen, reason = route, 'strict_modeled_saving'
        elif default_route is not None and route != default_route and any(
                competitor == default_route and clears(lower)
                for competitor, lower, _ in totals):
            chosen, reason = route, 'strict_saving_vs_default'
    return ProjectionRouteDecision(chosen, reason, tuple(totals), tuple(rejected))
