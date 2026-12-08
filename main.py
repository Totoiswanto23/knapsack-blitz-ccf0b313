import os
from bisect import bisect_right

# 0/1 knapsack, exact, adaptive per case.
# Reads the single /input/<id>.in, writes /output/<id>.out.
# Stdlib only (os, bisect), no network, no stdin/stdout use.

_BIG = 1 << 62


def _swar_cap(items, W, totV):
    # DP over capacity, packed lanes in one big int (SWAR).
    # dp[c] = max value with total weight <= c (monotone, 0 = empty set).
    # Lane width F: values < 2**(F-1), so lane add / compare never carries.
    F = totV.bit_length() + 1
    L = W + 1
    MASK = (1 << (L * F)) - 1
    REP = MASK // ((1 << F) - 1)
    H = REP << (F - 1)
    FM1 = (1 << F) - 1
    dp = 0
    for w, v in items:
        # add v to every lane first (no inter-lane carry: lane <= totV+v < 2**F),
        # then shift: lanes < w become 0, lane c gets dp[c-w]+v.
        cand = ((dp + v * REP) << (w * F)) & MASK
        # per-lane dp >= cand iff top bit of (dp+H)-cand is set (no borrows:
        # each lane of dp+H is in [2**(F-1), 2**F), cand lane < 2**(F-1)).
        m = (((dp + H) - cand) & H) >> (F - 1)
        m = m * FM1
        dp = (dp & m) | (cand & ~m)
    return (dp >> (W * F)) & FM1


def _swar_val(items, W, totV, wmax):
    # DP over value: dp[v] = min weight to reach exactly value v.
    # INF lanes stay > W and every lane value stays < 2**(F-1).
    n = len(items)
    F = (W + 1 + 2 * n * wmax).bit_length() + 1
    L = totV + 1
    MASK = (1 << (L * F)) - 1
    REP = MASK // ((1 << F) - 1)
    H = REP << (F - 1)
    FM1 = (1 << F) - 1
    INF = W + 1 + n * wmax
    INFREP = INF * REP
    dp = INFREP - INF  # lane 0 = 0, rest INF
    for w, v in items:
        cand = ((dp << (v * F)) + w * REP) & MASK
        low = (1 << (v * F)) - 1  # lanes < v cannot take item: stay INF
        cand = (cand & (MASK ^ low)) | (INFREP & low)
        m = (((dp + H) - cand) & H) >> (F - 1)
        m = m * FM1
        dp = (cand & m) | (dp & ~m)
    h = ((W * REP + H) - dp) & H
    return (h.bit_length() - F) // F


def _mitm(items, W):
    n = len(items)
    h = n // 2
    A = items[:h]
    B = items[h:]
    subs = [(0, 0)]
    for wi, vi in A:
        subs += [(w + wi, v + vi) for (w, v) in subs if w + wi <= W]
    subs.sort()
    aws = []
    avs = []
    best = -1
    for w, v in subs:
        if v > best:
            aws.append(w)
            avs.append(v)
            best = v
    subs = [(0, 0)]
    for wi, vi in B:
        subs += [(w + wi, v + vi) for (w, v) in subs if w + wi <= W]
    ans = 0
    for w, v in subs:
        i = bisect_right(aws, W - w) - 1
        if i >= 0:
            t = v + avs[i]
            if t > ans:
                ans = t
    return ans


def _pareto(items, W):
    fr = [(0, 0)]
    for wi, vi in items:
        add = [(w + wi, v + vi) for (w, v) in fr if w + wi <= W]
        merged = sorted(fr + add)
        nf = []
        best = -1
        for w, v in merged:
            if v > best:
                nf.append((w, v))
                best = v
        fr = nf
    return fr[-1][1] if fr else 0


def _solve_case(items, W, totV, wmax):
    n = len(items)
    capOK = n * W <= 2000000
    valOK = n * totV <= 2000000
    best = -1
    bestCost = _BIG
    if capOK:
        c = n * (W + 1) * (totV.bit_length() + 1)
        if c < bestCost:
            bestCost = c
            best = 0
    if valOK:
        c = n * (totV + 1) * ((W + 1 + 2 * n * wmax).bit_length() + 1)
        if c < bestCost:
            bestCost = c
            best = 1
    if n <= 30:
        c = ((1 << (n // 2)) + (1 << (n - n // 2))) * 200
        if c < bestCost:
            bestCost = c
            best = 2
    if best == 0:
        return _swar_cap(items, W, totV)
    if best == 1:
        return _swar_val(items, W, totV, wmax)
    if best == 2:
        return _mitm(items, W)
    return _pareto(items, W)


def main():
    try:
        names = os.listdir('/input')
    except OSError:
        return
    name = None
    for f in names:
        if f.endswith('.in'):
            name = f
            break
    if name is None:
        return
    with open('/input/' + name, 'rb') as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    idx = 0
    T = nums[0]
    idx = 1
    out = []
    ap = out.append
    for _ in range(T):
        N = nums[idx]
        W = nums[idx + 1]
        idx += 2
        items = []
        iap = items.append
        totW = 0
        totV = 0
        wmax = 0
        for _ in range(N):
            w = nums[idx]
            v = nums[idx + 1]
            idx += 2
            if w <= W and v:
                iap((w, v))
                totW += w
                totV += v
                if w > wmax:
                    wmax = w
        n = len(items)
        if n == 0:
            ap('0')
        elif totW <= W:
            ap(str(totV))
        else:
            ap(str(_solve_case(items, W, totV, wmax)))
    os.makedirs('/output', exist_ok=True)
    with open('/output/' + name[:-3] + '.out', 'wb') as fh:
        fh.write(('\n'.join(out) + '\n').encode())


if __name__ == '__main__':
    main()
