"""Cache-aware cost estimates, independent of a running engine process."""
def recorded_batch_seconds(records):
    """Sum last pre/branch batch latencies, not parallel request latencies."""
    groups={}
    for r in records:
        if r.get('status')=='ok': groups.setdefault(r['uid'],[]).append(r)
    return sum(max(float(r.get('pre_request_seconds') or 0) for r in rows)+
        max(max(float(r.get('best_request_seconds') or 0),float(r.get('actual_request_seconds') or 0)) for r in rows)
        for rows in groups.values())
