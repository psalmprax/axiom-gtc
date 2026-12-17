"""Bounded retry for pinned public benchmark downloads; never skip validation."""
import math
import time
from datetime import datetime,timezone
from email.utils import parsedate_to_datetime
_TRANSIENT={429,500,502,503,504}
def _response(exc):
    seen=set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        r=getattr(exc,'response',None)
        if r is not None:return r
        exc=exc.__cause__ or exc.__context__
    return None

def retry_download(fn,*args,_sleep=time.sleep,**kwargs):
    """Three attempts, respect Retry-After (up to 60s), preserve original errors.

    Revision, file filters and checksum validation remain caller-owned.
    Nontransient, offline and exhausted failures propagate to CI.
    """
    for delay in (5,15,None):
        try:return fn(*args,**kwargs)
        except Exception as exc:
            r=_response(exc)
            if delay is None or r is None or getattr(r,'status_code',None) not in _TRANSIENT:raise
            value=getattr(r,'headers',{}).get('Retry-After')
            if value is not None:
                try:requested=float(value)
                except (TypeError,ValueError):
                    try:requested=(parsedate_to_datetime(value)-datetime.now(timezone.utc)).total_seconds()
                    except (TypeError,ValueError,OverflowError):raise exc
                if not math.isfinite(requested) or requested>60:raise
                delay=max(delay,requested)
            _sleep(delay)
