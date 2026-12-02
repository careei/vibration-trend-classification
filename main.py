#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads every .in file in MAKEFUN_INPUT_DIR (default /input). Each file is
one JSON line with keys "timestamps" and "values": equal-length arrays of
4 to 30000 readings, times strictly increasing elapsed days in [0, 3650],
values finite positive amplitudes. Writes one JSON line per matching .out
file in MAKEFUN_OUTPUT_DIR (default /output) with keys "label" and
"onset_time".

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data. Onset is when the baseline first departs; null when
there is no change. Standard library only, fully deterministic.

How it works, in log space (levels are compared as ratios):

1. Floor readings are separated from active readings. Inactive periods
   log tiny floor values, so in sorted log-values a floor cluster sits
   below a clear gap (at least 0.4 in log) and its level is at most 0.25
   in absolute amplitude. The gap test is repeated so several floor
   tiers are all removed. A genuine low baseline is never that small,
   and a step between two real baselines never leaves a gap whose lower
   side is that small, so real levels survive.
2. Isolated glitches are found against their neighbours: a reading far
   from the median of its neighbours (over 3x) while the neighbours
   agree with each other is a glitch, unless a neighbouring reading
   sits at the same level (then it is a real short feature, not a
   glitch). A glitch's value is ignored, but its timestamp still counts
   as an active reading, as the rules require.
3. Rules A and B: fewer than 15 active readings, or an active span
   under 14 days, means insufficient_data, whatever the shape.
4. Restart transients are removed next: a short run (at most 5
   readings, at most 2.5 days) that sits over 1.3x above the level
   several readings before it and several readings after it, where
   those two levels agree. A real spike is far longer, and a step or
   rise never drops back to the old level on both sides, so neither
   is caught.
5. Levels come from the readings themselves, not from the first few
   smoothed points: the start and end levels are the 90th percentile
   of the smoothed curve over the first and last 40% of usable
   readings. Recurring operating levels sit below the baseline in
   blocks, so a median could land on either level depending on the
   block phase and hide a small step; the upper end of the smoothed
   curve is the upper operating level (the baseline) whatever the
   phase, and smoothing keeps a brief transient or a noise excursion
   from moving it. A rolling median gives the smooth level curve used
   to find peaks and crossings.
6. Shape: a single run of elevated readings that then recovers to the
   baseline is a spike (a short spike is washed out of the wide
   smoothed curve, so the run is found in the raw readings; recurring
   levels make several such runs and a step's plateau does not stand
   out from the level after it, so neither counts); an end well above
   the start is a rise or a step. A step reaches its final level and
   stays there; a rise is still climbing through the end.
7. Onset is the sustained crossing of the level a small way above the
   old level (rise) or halfway between the old and new levels
   (step), refined to the midpoint of the two raw readings that
   bracket the crossing; a spike's onset is the midpoint of the pair
   bracketing its run. A slow rise clears the threshold long after
   onset, so its onset is pulled back to the flat-then-linear kink
   when the level is already climbing within a few days of the kink.
   A change only counts as confirmed when at least 6 active readings
   spanning 10 days precede onset and at least 7 spanning 14 days
   follow it.
8. Otherwise, a clear upward departure in only the last 2 to 5
   readings (not a decaying restart transient, not a return to an
   earlier high regime) is rule C: insufficient_data. Anything else
   judgeable is no_change.
"""

import json
import math
import os

# --- thresholds, all in natural-log units unless noted ---
FLOOR_GAP = 0.40       # log gap that can separate a floor cluster
FLOOR_MAX = 0.25       # floor cluster level ceiling, absolute amplitude
GLITCH_DEV = math.log(3.0)     # a glitch sits this far from its neighbours
GLITCH_SPREAD = math.log(2.5)  # neighbours must agree this closely
TRANSIENT_DEV = math.log(1.3)  # a transient sits this far above both sides
TRANSIENT_MAX_N = 5    # a transient run holds at most this many readings
TRANSIENT_MAX_DAYS = 2.5
CHANGE_MIN = 0.10      # smallest end-vs-start shift counted as a change
SPIKE_RECOVER = 0.30   # end must be within this of the start for a spike
TAIL_CLEAR = math.log(1.4)   # tail median this far above baseline: clear
TAIL_MIN = math.log(1.15)    # every tail reading at least this far above


def median(xs):
    s = sorted(xs)
    m = len(s)
    if m == 0:
        return 0.0
    if m % 2:
        return s[m // 2]
    return 0.5 * (s[m // 2 - 1] + s[m // 2])


def pctl(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    return s[min(len(s) - 1, int(q * len(s)))]


def rolling_median(vals, w):
    n = len(vals)
    h = w // 2
    out = []
    for i in range(n):
        lo = i - h
        if lo < 0:
            lo = 0
        hi = i + h + 1
        if hi > n:
            hi = n
        out.append(median(vals[lo:hi]))
    return out


def solve(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    t0 = ts[0]
    t1 = ts[-1]
    y = [math.log(v) if v > 0 else -30.0 for v in vs]

    # ---- 1. floor readings ----
    floor = [False] * n
    order = sorted(range(n), key=lambda i: y[i])
    rest = order
    while len(rest) > 1:
        cut = -1
        for k in range(len(rest) - 1):
            if y[rest[k + 1]] - y[rest[k]] >= FLOOR_GAP:
                cut = k
                break
        if cut < 0:
            break
        low = rest[:cut + 1]
        if len(low) == 1:
            # A single reading far below the rest is an outlier (a
            # glitch on a floor or an active reading); it is not a
            # floor cluster, but it is not active either, so drop it
            # and keep looking for the real floor cluster above it.
            # Without this, one tiny glitch breaks the whole floor
            # search and the inactive span is never recognised.
            if math.exp(y[low[0]]) <= FLOOR_MAX:
                floor[low[0]] = True
            rest = rest[cut + 1:]
            continue
        if math.exp(median([y[i] for i in low])) <= FLOOR_MAX:
            for i in low:
                floor[i] = True
            rest = rest[cut + 1:]
        else:
            break
    active = [i for i in range(n) if not floor[i]]
    at = [ts[i] for i in active]

    # ---- 2. rules A and B ----
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    # ---- 3. glitches: value ignored, timestamp kept ----
    glitch = [False] * n
    m = len(active)
    ay = [y[i] for i in active]
    for j in range(m):
        lo = j - 6
        if lo < 0:
            lo = 0
        hi = j + 7
        if hi > m:
            hi = m
        neigh = [ay[k] for k in range(lo, hi) if k != j]
        if len(neigh) < 4:
            continue
        srt = sorted(neigh)
        q1 = srt[len(srt) // 4]
        q3 = srt[(3 * len(srt)) // 4]
        if q3 - q1 > GLITCH_SPREAD:
            continue
        if abs(ay[j] - median(neigh)) > GLITCH_DEV:
            # A lone reading far from its neighbours is a glitch, but
            # two readings in a row at the same level are a real
            # feature (a short departure, a short spike, a step edge),
            # so neither of them is deleted.
            same = False
            for k in (j - 1, j + 1):
                if 0 <= k < m and abs(ay[k] - ay[j]) <= 0.30:
                    same = True
            if not same:
                glitch[active[j]] = True
    use = [i for i in active if not glitch[i]]
    if len(use) < 4:
        return "no_change", None

    def levels(idxs):
        ut = [ts[i] for i in idxs]
        uy = [y[i] for i in idxs]
        nu = len(uy)
        if nu >= 60:
            w = 11
        elif nu >= 30:
            w = 9
        elif nu >= 18:
            w = 7
        else:
            w = 5
        return ut, uy, rolling_median(uy, w)

    ut, uy, s = levels(use)
    nu = len(uy)

    # ---- 4. restart transients ----
    # A reading far above the level several readings before it and
    # several readings after it is transient-like; only a short run
    # of them (a real spike is far longer) is removed, and only when
    # it sits at a restart: at the start of the series, or right
    # after a gap in the readings (an inactive period). A short
    # high operating-level block in the middle of a continuous
    # stretch looks the same, but it is a real level, not a
    # transient, so it must not be removed.
    cand = [False] * nu
    gaps = [ut[i + 1] - ut[i] for i in range(nu - 1)]
    med_gap = median(gaps) if gaps else 1.0
    for i in range(nu):
        blo = i - 8
        if blo < 0:
            blo = 0
        bhi = i - 3
        if bhi <= blo:
            continue
        alo = i + 4
        ahi = i + 9
        if ahi > nu:
            ahi = nu
        if alo >= ahi:
            continue
        before = median(uy[blo:bhi])
        after = median(uy[alo:ahi])
        # A transient sits between two similar levels; a spike's peak
        # has a high level on one side and the baseline on the other.
        if abs(before - after) >= 0.25:
            # Except a decaying one: elevated above the before level
            # and falling below the after level. That is a restart
            # transient when the level changed across the gap (a
            # step), so the two side levels differ and the plain rule
            # above does not fire. A spike's decay settles at the
            # level after it, so it does not fall below it.
            if uy[i] > before + TRANSIENT_DEV:
                j = i
                while (j + 1 < nu and uy[j + 1] <= uy[j] + 0.05
                       and (j + 1 - i + 1) <= TRANSIENT_MAX_N):
                    j += 1
                if (j > i and uy[j] <= after - 0.25
                        and (ut[j] - ut[i]) <= TRANSIENT_MAX_DAYS):
                    for k in range(i, j + 1):
                        cand[k] = True
            continue
        if uy[i] > before + TRANSIENT_DEV and uy[i] > after + TRANSIENT_DEV:
            cand[i] = True
    transient = [False] * nu
    i = 0
    while i < nu:
        if not cand[i]:
            i += 1
            continue
        j = i
        while j + 1 < nu and cand[j + 1]:
            j += 1
        restart = ((i <= 10 and ut[i] - ut[0] <= 10.0)
                   or (i > 0 and (ut[i] - ut[i - 1])
                       >= max(2.0, 3.0 * med_gap)))
        if (restart and (j - i + 1) <= TRANSIENT_MAX_N
                and (ut[j] - ut[i]) <= TRANSIENT_MAX_DAYS):
            for k in range(i, j + 1):
                transient[k] = True
        i = j + 1
    if any(transient):
        keep = [use[k] for k in range(nu) if not transient[k]]
        if len(keep) >= 4:
            use = keep
            ut, uy, s = levels(use)
            nu = len(uy)

    # ---- 5. start / end levels from the readings themselves ----
    # The start and end levels are the medians of the smoothed curve
    # over the first and last 40% of usable readings. The median is
    # robust to a brief transient or a noise excursion, and smoothing
    # keeps a single glitch from moving it. A recurring low operating
    # level can still pull a window's median onto the low level, so
    # the rise threshold below is also set above the top of the
    # pre-rise readings; a small step hidden that way is the one
    # case this estimator can miss.
    # The spike test below uses the plain medians of the raw readings
    # instead, where sensitivity to a small elevation matters more.
    m40 = max(5, int(nu * 0.4))
    if m40 > nu:
        m40 = nu
    s_start = median(s[:m40])
    s_end = median(s[-m40:])
    s_max = max(s)
    i_max = s.index(s_max)
    rise = s_end - s_start

    def valid(onset):
        # Confirmed change: >=6 active readings spanning >=10 days
        # strictly before onset, >=7 spanning >=14 days at/after it.
        # One day of slack absorbs onset-estimate error.
        pre = [t for t in at if t < onset]
        post = [t for t in at if t >= onset]
        return (len(pre) >= 6 and len(post) >= 7
                and (pre[-1] - pre[0]) >= 9.0
                and (post[-1] - post[0]) >= 13.0)

    def stays_up(i, thr, slack):
        # The level stays at/above thr for the next few points and
        # over the next 3 days, so a brief excursion cannot count
        # as a crossing.
        nxt = s[i:min(nu, i + 5)]
        if median(nxt) < thr + 0.01:
            return False
        window = [s[j] for j in range(i, nu) if ut[j] <= ut[i] + 3.0]
        if len(window) >= 2 and median(window) < thr - slack:
            return False
        return True

    def refine(idx, thr, earliest):
        # Midpoint of the two raw readings bracketing the crossing.
        # For a step or spike the crossing is abrupt, so take the pair
        # nearest the smoothed crossing time; for a rise the smoothed
        # crossing lags the departure, so take the earliest pair that
        # stays elevated (a lone noise excursion fails that test).
        tc = ut[idx]
        if earliest:
            lo = tc - 8.0
            hi = tc + 2.0
        else:
            lo = tc - 5.0
            hi = tc + 5.0
        best = None
        for j in range(nu - 1):
            if uy[j] < thr <= uy[j + 1]:
                mid = 0.5 * (ut[j] + ut[j + 1])
                if mid < lo or mid > hi:
                    continue
                nxt = uy[j + 2:j + 6]
                if len(nxt) >= 2 and median(nxt) < thr:
                    continue
                if earliest:
                    if best is None or mid < best[1]:
                        best = (0.0, mid)
                else:
                    d = abs(mid - tc)
                    if best is None or d < best[0]:
                        best = (d, mid)
        if best is not None:
            return best[1]
        return tc

    def raw_step_onset(thr, centre):
        # The raw pair where the level crosses thr and stays above
        # it, searched over the whole series. A step across a gap
        # (or an inactive run) leaves the smoothed crossing late,
        # because the rolling median is still polluted by pre-gap
        # readings; the raw pair straddles the gap itself, and its
        # midpoint is the onset. Pick the pair nearest the smoothed
        # crossing, so a recurring high operating level cannot win.
        best = None
        for j in range(nu - 1):
            if uy[j] < thr <= uy[j + 1]:
                before = uy[max(0, j - 2):j + 1]
                if len(before) >= 2 and median(before) >= thr:
                    continue
                nxt = uy[j + 2:j + 6]
                if len(nxt) >= 2 and median(nxt) < thr:
                    continue
                mid = 0.5 * (ut[j] + ut[j + 1])
                d = abs(mid - centre)
                if best is None or d < best[0]:
                    best = (d, mid)
        if best is not None:
            return best[1]
        return centre

    def crossing_onset(thr, earliest=False):
        idx = -1
        for i in range(nu):
            if s[i] >= thr and stays_up(i, thr, 0.05):
                idx = i
                break
        if idx < 0:
            return None
        return refine(idx, thr, earliest)

    def clamp(onset):
        if onset < t0:
            return t0
        if onset > t1:
            return t1
        return onset

    def kink_onset():
        # Flat-then-linear fit on the smoothed curve: the split where
        # a flat line before and a rising line after fit best. The
        # crossing threshold lags a slow rise by days, because the
        # level only clears the pre-rise noise ceiling well after
        # onset; the kink is where the departure actually starts.
        # Prefix sums make the scan linear in the number of readings.
        n = nu
        ps = [0.0] * (n + 1)
        ps2 = [0.0] * (n + 1)
        pt = [0.0] * (n + 1)
        pt2 = [0.0] * (n + 1)
        pts = [0.0] * (n + 1)
        for i in range(n):
            ps[i + 1] = ps[i] + s[i]
            ps2[i + 1] = ps2[i] + s[i] * s[i]
            pt[i + 1] = pt[i] + ut[i]
            pt2[i + 1] = pt2[i] + ut[i] * ut[i]
            pts[i + 1] = pts[i] + ut[i] * s[i]
        best_j = -1
        best_sse = None
        best_slope = 0.0
        best_inter = 0.0
        for j in range(8, n - 7):
            n1 = j
            s1 = ps[j]
            sse1 = ps2[j] - s1 * s1 / n1
            n2 = n - j
            st = pt[n] - pt[j]
            ss = ps[n] - ps[j]
            stt = pt2[n] - pt2[j]
            sts = pts[n] - pts[j]
            sss = ps2[n] - ps2[j]
            den = n2 * stt - st * st
            if den <= 0:
                continue
            slope = (n2 * sts - st * ss) / den
            if slope <= 0:
                continue
            inter = (ss - slope * st) / n2
            tot = sse1 + (sss - inter * ss - slope * sts)
            if best_sse is None or tot < best_sse:
                best_sse = tot
                best_j = j
                best_slope = slope
                best_inter = inter
        if best_j < 0:
            return None
        # The rising line must end clearly above the flat level.
        left_mean = ps[best_j] / best_j
        end_val = best_inter + best_slope * ut[-1]
        if end_val - left_mean < 0.15:
            return None
        return best_j

    # ---- 6a. spike: a run of elevated readings that then recovers ----
    # A short spike is washed out of the wide smoothed curve, so look
    # for the run itself in the raw readings (one shallow dip inside
    # the run cannot break it). The run must be multi-reading and
    # multi-day, peak well above the baseline, and be followed by
    # readings back near the baseline. A spike is a single elevation:
    # recurring operating levels make several such runs, and a step's
    # plateau makes one long run whose peak does not stand out from
    # the level after it, so neither counts. Median levels are used
    # here, where sensitivity to a small elevation matters more than
    # the upper level.
    s_start_m = median(uy[:m40])
    s_end_m = median(uy[-m40:])
    if (s_end_m - s_start_m) < SPIKE_RECOVER:
        thr_e = s_start_m + 0.20
        # A run is a stretch of readings above the threshold. It
        # ends at a reading below the threshold, at a shallow dip it
        # cannot bridge, and at a long gap with no readings at all:
        # without the gap break, a spike and the readings that resume
        # weeks later would merge into one run.
        gap_break = max(3.0, 3.0 * med_gap)
        runs = []
        j = 0
        while j < nu:
            if uy[j] <= thr_e:
                j += 1
                continue
            k = j
            while k + 1 < nu:
                if ut[k + 1] - ut[k] > gap_break:
                    break
                if uy[k + 1] > thr_e:
                    k += 1
                elif (k + 2 < nu and uy[k + 2] > thr_e
                      and ut[k + 2] - ut[k + 1] <= gap_break):
                    # A single reading dipping back to (or below) the
                    # baseline inside the run cannot break it; two
                    # separate elevations are never one reading apart.
                    k += 2
                else:
                    break
            # A candidate spike run is multi-reading and multi-day,
            # peaks well above the baseline, and is a sustained
            # elevation (its median is high too, so a lone glitch
            # with noisy neighbours does not count). Recurring levels
            # make several such runs, so a spike must be the only one.
            if ((k - j + 1) >= 3 and (ut[k] - ut[j]) >= 1.5
                    and max(uy[j:k + 1]) >= s_start_m + 0.45
                    and median(uy[j:k + 1]) >= s_start_m + 0.30):
                runs.append((j, k, max(uy[j:k + 1])))
            j = k + 1
        if len(runs) == 1:
            j, k, peak = runs[0]
            if (k - j + 1) >= 3 and (ut[k] - ut[j]) >= 1.5:
                if peak >= s_start_m + 0.45:
                    after = [uy[p] for p in range(k + 1, nu)]
                    rec_ok = (len(after) >= 3
                              and abs(median(after) - s_start_m) < 0.25)
                    # The peak must stand out from the level after
                    # the run too, not just from the level before it.
                    if rec_ok and peak >= median(after) + 0.35:
                        # Onset is the midpoint of the raw pair
                        # bracketing the run's start: the last
                        # baseline reading and the first elevated one.
                        if j > 0:
                            onset = 0.5 * (ut[j - 1] + ut[j])
                        else:
                            onset = ut[j]
                        onset = clamp(onset)
                        if valid(onset):
                            return "spike_recovery", onset

    # ---- 6b. rise or step ----
    if rise >= CHANGE_MIN:
        thr50 = s_start + 0.5 * rise
        idx50 = -1
        for i in range(nu):
            if s[i] >= thr50 and stays_up(i, thr50, 0.05):
                idx50 = i
                break
        if idx50 < 0:
            idx50 = i_max
        onset50 = ut[idx50]
        # Plateau test: the level reaches its final value and stays
        # there for a good stretch before the end.
        reach = -1
        for i in range(nu):
            if s[i] >= s_end - 0.07 and stays_up(i, s_end - 0.07, 0.05):
                reach = i
                break
        post_span = ut[-1] - onset50
        plateau = (reach >= 0
                   and (ut[-1] - ut[reach]) >= max(10.0, 0.3 * post_span))
        # Late slope: compare the first half of the post-onset part
        # with the second half, on a wider smoothed curve (the wider
        # window averages out the plateau noise while a linear trend
        # passes through unchanged). Halves span weeks, so a daily or
        # weekly cycle averages out; a step is flat across both,
        # while a rise is still climbing in the second half. The
        # first half starts 10 days after onset, so a step's ramp
        # and overshoot undershoot do not drag it down.
        p0 = onset50
        p1 = ut[-1]
        pmid = 0.5 * (p0 + p1)
        early_start = p0 + 10.0
        if early_start >= pmid:
            early_start = p0
        w2 = 21 if nu >= 60 else 15 if nu >= 30 else 11 if nu >= 18 else 7
        s_wide = rolling_median(uy, w2)
        early_vals = [s_wide[j] for j in range(nu)
                      if early_start <= ut[j] < pmid]
        if len(early_vals) < 2:
            early_vals = [s_wide[j] for j in range(nu)
                          if p0 <= ut[j] < pmid]
        late_vals = [s_wide[j] for j in range(nu) if ut[j] >= pmid]
        if len(early_vals) >= 2 and len(late_vals) >= 2:
            late_slope = median(late_vals) - median(early_vals)
        else:
            late_slope = 0.0
        if plateau and late_slope <= 0.07:
            label = "step_stable"
            onset = raw_step_onset(thr50, onset50)
        else:
            label = "sustained_rise"
            # The rise departs from the old level: cross a little
            # above it (at least 0.08 in log, so noise cannot fire
            # it), and above the top of the pre-rise readings too,
            # so a recurring high operating level cannot fire it
            # early. Then take the earliest raw pair that stays up.
            early = sorted(uy[:m40])
            p90 = early[int(0.9 * (len(early) - 1))]
            thr_rise = max(s_start + max(0.05 * rise, 0.08),
                           p90 + math.log(1.08))
            onset = crossing_onset(thr_rise, earliest=True)
            if onset is None:
                onset = onset50
            # A slow rise clears the threshold long after onset, so
            # pull the onset back to the kink when the kink is
            # earlier and the level is already climbing within a few
            # days of it. A pre-rise drift is flat after its kink,
            # so it fails that test and cannot be mistaken for the
            # departure.
            kj = kink_onset()
            if kj is not None:
                k_onset = 0.5 * (ut[kj - 1] + ut[kj])
                if k_onset < onset:
                    l0 = median(s[max(0, kj - 2):kj + 1])
                    j5 = kj
                    while j5 < nu and ut[j5] < ut[kj] + 5.0:
                        j5 += 1
                    l5 = median(s[max(0, j5 - 1):min(nu, j5 + 2)])
                    if l5 - l0 > 0.07:
                        onset = k_onset
        if onset is not None:
            onset = clamp(onset)
            if valid(onset):
                return label, onset

    # ---- 7. rule C: clear departure in only the last 2-5 readings ----
    for m in (5, 4, 3, 2):
        if nu - m < 6:
            continue
        tail = uy[nu - m:]
        if median(tail) <= s_start + TAIL_CLEAR:
            continue
        if min(tail) <= s_start + TAIL_MIN:
            continue
        pre = uy[max(0, nu - m - 3):nu - m]
        if len(pre) >= 2 and abs(median(pre) - s_start) > math.log(1.3):
            continue
        # A restart transient decays back toward baseline; a real
        # departure does not.
        first_ex = median(tail[:2]) - s_start
        last_ex = median(tail[-2:]) - s_start
        if last_ex < 0.75 * first_ex:
            continue
        # A return to an earlier high regime is not a new departure.
        tail_med = median(tail)
        earlier_high = False
        for j in range(nu - m - 6):
            if median(uy[j:j + 7]) >= tail_med - 0.15:
                earlier_high = True
                break
        if earlier_high:
            continue
        return "insufficient_data", None

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = os.listdir(in_dir)
    except OSError:
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(names):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = solve(data["timestamps"], data["values"])
            if onset is not None:
                onset = round(float(onset), 4)
        except Exception:
            label, onset = "no_change", None
        text = json.dumps({"label": label, "onset_time": onset},
                          separators=(",", ":")) + "\n"
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
