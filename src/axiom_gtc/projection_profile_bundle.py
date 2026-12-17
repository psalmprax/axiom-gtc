"""Opt-in identity and bounded exchange for measured projection profiles."""
from hashlib import sha256
import json
from struct import Struct

from .bounds import MAX_ENTRIES, bounded_items
from .projection_selection import (
    ProjectionRouteProfile, _checked_clock, _checked_scope, _matched_profiles, _MAX_ROUTES,
)
from .sparse import _contract_arguments

MAX_PROJECTION_PROFILE_BYTES = 16_384
_VERSION = 1
_KEYS = {'schema', 'scope', 'clock', 'routes'}
_ROUTE_KEYS = {'route', 'setup_ns', 'call_ns', 'peak_rss_bytes', 'resident_plan_bytes'}
_U32 = Struct('<I')


def coordinate_projection_profile_scope(left, right, axes_left, axes_right, output_coordinates,
                                        *, implementation_sha256, environment_sha256,
                                        assumptions_sha256):
    """Fingerprint canonical shapes, patterns, axis pairing and requested outputs.

    The caller supplies digests of the route implementations, measured machine
    and runtime, and assumptions (coefficient regime, result semantics,
    resource/measurement policy). This does not read coefficients, collect
    environment data, or infer equivalent timing conditions.
    """
    context = tuple(bytes.fromhex(_checked_scope(x)) for x in
                    (implementation_sha256, environment_sha256, assumptions_sha256))
    aa, ba, _, _, shape, _, _ = _contract_arguments(
        left, right, axes_left, axes_right, 0, MAX_ENTRIES)
    h = sha256(b'AXIOM-GTC coordinate projection profile scope\x00\x01')
    for item in context:
        h.update(item)

    def integers(seq):
        h.update(_U32.pack(len(seq)))
        h.update(Struct('<' + 'I'*len(seq)).pack(*seq))

    for pattern in (left,right):
        integers(pattern.shape)
        h.update(_U32.pack(len(pattern.entries)))
        coord = Struct('<' + 'I'*len(pattern.shape))
        for key, _ in pattern.entries:
            h.update(coord.pack(*key))
    integers(aa)
    integers(ba)
    # Stream bounded sorted coordinates. The count is final and every row
    # has the same width, including the scalar case (zero coordinate bytes).
    coord = Struct('<' + 'I'*len(shape))
    prev = None
    count = 0
    for raw in output_coordinates:
        if count == MAX_ENTRIES:
            raise ValueError('projection profile query budget exceeded')
        key = tuple(bounded_items(raw,len(shape)))
        if (len(key)!=len(shape)
                or any(type(i) is not int or not 0<=i<n for i,n in zip(key,shape,strict=True))
                or (prev is not None and key<=prev)):
            raise ValueError('profile query coordinates must be valid, sorted and unique')
        h.update(coord.pack(*key))
        prev = key
        count += 1
    h.update(_U32.pack(count))
    return h.hexdigest()


def encode_projection_profiles(profiles):
    """Return canonical bounded JSON bytes for caller-controlled storage."""
    rows = sorted(_matched_profiles(profiles),key=lambda p:p.route)
    stored = {'schema':_VERSION,'scope':rows[0].scope,'clock':rows[0].clock,
              'routes':[{k:getattr(row,k) for k in _ROUTE_KEYS} for row in rows]}
    data = json.dumps(stored,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode('ascii')
    if len(data)>MAX_PROJECTION_PROFILE_BYTES:
        raise ValueError('encoded profile byte budget exceeded')
    return data


def _keys_once(pairs):
    result = {}
    for key,value in pairs:
        if key in result:
            raise ValueError('duplicate profile JSON field')
        result[key] = value
    return result


def _bounded_int(token):
    if len(token)>19:
        raise ValueError('profile JSON integer token exceeds budget')
    return int(token)


def _forbid_number(token):
    raise ValueError('profile JSON only allows integers')


def decode_projection_profiles(data, *, expected_scope, expected_clock):
    """Validate a stored profile bundle for the caller's current identity.

    Scope is a compatibility check, not authentication or a timing promise.
    Never trust external measurements merely because a scope digest matches.
    Does not load files, change defaults or run any candidate code.
    """
    _checked_scope(expected_scope)
    _checked_clock(expected_clock)
    if type(data) is not bytes:
        raise TypeError('profile bundle must be immutable bytes')
    if not 0<len(data)<=MAX_PROJECTION_PROFILE_BYTES:
        raise ValueError('profile bundle byte budget exceeded')
    try:
        stored = json.loads(data.decode('ascii'),object_pairs_hook=_keys_once,
                            parse_int=_bounded_int,parse_float=_forbid_number,
                            parse_constant=_forbid_number)
    except (UnicodeDecodeError,RecursionError,json.JSONDecodeError) as exc:
        raise ValueError('invalid profile bundle JSON') from exc
    if (type(stored) is not dict or set(stored)!=_KEYS
            or type(stored['schema']) is not int or stored['schema']!=_VERSION):
        raise ValueError('invalid profile bundle schema')
    if stored['scope']!=expected_scope or stored['clock']!=expected_clock:
        raise ValueError('profile bundle scope or clock mismatch')
    rows=stored['routes']
    if type(rows) is not list or not 2<=len(rows)<=_MAX_ROUTES:
        raise ValueError('invalid number of bundled routes')
    decoded=[]
    for row in rows:
        if type(row) is not dict or set(row)!=_ROUTE_KEYS:
            raise ValueError('invalid bundled route schema')
        if type(row['setup_ns']) is not list or type(row['call_ns']) is not list:
            raise ValueError('invalid bundled timing fields')
        decoded.append(ProjectionRouteProfile(
            row['route'],expected_scope,expected_clock,tuple(row['setup_ns']),tuple(row['call_ns']),
            row['peak_rss_bytes'],row['resident_plan_bytes']))
    return tuple(sorted(_matched_profiles(decoded),key=lambda p:p.route))
