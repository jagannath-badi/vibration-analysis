import json
from bisect import bisect_left
from itertools import accumulate
from math import expm1, log, log1p, sumprod
from os import environ
from pathlib import Path
from statistics import median


def excursions(times, signal, threshold):
    """Find elevated runs with observed support over at least one day."""
    start = 0
    for end, value in enumerate(signal):
        if value <= threshold:
            if end-start >= 2 and times[end-1]-times[start] >= 1:
                yield start, end
            start = end+1


def classify(timestamps, values):
    insufficient = "insufficient_data", None
    unchanged = "no_change", None
    n = len(values)
    if n < 15 or timestamps[-1]-timestamps[0] < 14:
        return insufficient
    levels = list(map(log, values))
    cadence = median(b-a for a, b in zip(timestamps, timestamps[1:]))
    gap = max(4, 4*cadence)
    ordered = sorted(levels)
    isolated_floor = any(
        levels[i] == ordered[0] and abs(timestamps[i]-timestamps[j]) > gap
        for i, j in ((0, 1), (-1, -2))
    )
    _, band = max((ordered[i]-ordered[i-1], i) for i in range(1 if isolated_floor else 2, n-2))
    floor = ordered[band-1]
    high = [v > floor for v in levels]
    changes = sum(a != b for a, b in zip(high, high[1:]))
    runs = [t for t, on in zip(timestamps, high) if on]
    separation = ordered[band]-floor
    active = separation > 1.1 or (separation > 0.4 and changes >= 4
                                 and ordered[(n+band)//2]-ordered[band//2] > 0.85)
    if changes == 1 and not high[0] and (len(runs) <= 5 or (
            len(runs) >= 15 and runs[-1]-runs[0] >= 14)):
        active = False
    times, signal = [], []
    for i, (t, v) in enumerate(zip(timestamps, levels)):
        nearby = [levels[j] for j in range(max(0, i-1), min(n, i+2)) if high[j]]
        if (active and not high[i] and 0 < i < n-1
                and min(t-timestamps[i-1], timestamps[i+1]-t) > gap):
            continue
        if not active or len(nearby) >= 2 or (
                i in (0, n-1) and (high[i] or nearby and v < floor-0.8)):
            times.append(t)
            signal.append(v if not active or high[i] else min(nearby))
    if len(times) < 15 or times[-1]-times[0] < 14:
        return insufficient
    cadence = median(b-a for a, b in zip(times, times[1:]))
    for i in range(6, len(times)-2):
        if (times[i]-times[i-1] > max(4, 4*cadence)
                and signal[i] > signal[i+1]+0.04
                and signal[i+1] > signal[i+2]+0.04
                and signal[i]-signal[i+2] > 0.19):
            level = median(signal[i+3:i+9] if i+6 < len(times) else signal[i-6:i])
            signal[i:i+3] = [min(v, level) for v in signal[i:i+3]]
    filtered = signal.copy()
    clean = []
    for i, v in enumerate(signal):
        neighbors = signal[max(0, i-1):i] + signal[i+1:i+2]
        if len(neighbors) == 1:
            neighbors = signal[1:3] if i == 0 else signal[-3:-1]
        if min(neighbors)-0.54 <= v <= max(neighbors)+0.54:
            clean.append(i)
        else:
            filtered[i] = min(neighbors) if v > max(neighbors) else max(neighbors)

    pending = False
    stop = len(times)
    for count in range(min(5, len(clean)), 1, -1):
        i = clean[-count]
        if i < 6 or times[clean[-1]]-times[i] >= 9:
            continue
        tail = [signal[j] for j in clean[-count:]]
        prior = median(filtered[max(0, i-8):i])
        if min(tail) > prior+0.075 and median(tail) > prior+0.15:
            rise = filtered[i-1]-filtered[i-4]
            projected = rise*(times[i]-times[i-1])/(times[i-1]-times[i-4])
            if (min(filtered[i-2:i]) > prior+0.075 and rise > 0.07 and tail[-1]-tail[0] > 0.025
                    and abs(tail[0]-filtered[i-1]-projected) < max(0.10, projected*0.3)):
                break
            earlier = max(min(a, b) for a, b in zip(filtered[:i-1], filtered[1:i]))
            pending = (times[-1]-(times[i-1]+times[i])/2 < 7
                       and median(tail) > earlier+0.13)
            stop = i
            break

    # Fit a small family of level profiles after removing the common intercept.
    stride = max(1, stop//80)
    points = list(range(0, stop, stride))
    limit = min(stop, len(times)-6)
    candidates = range(6, limit, stride)
    if stride > 1 and max(times[b]-times[a] for a, b in
                         zip(points, points[1:]+[stop-1])) > 12*cadence*stride:
        span = times[stop-1]-times[0]
        time_grid = (bisect_left(times, times[0]+span*i/32, 0, stop-1) for i in range(33))
        points = sorted({*points, *time_grid, stop-1})
        candidates = sorted({*candidates, *points})
    xs = [times[i]-times[0] for i in points]
    smooth = [median(filtered[max(0, i-1):min(i+2, stop)]) for i in range(stop)]
    ys = [smooth[i] for i in points]
    mass = len(xs)
    center = sum(ys)/mass
    ys = [v-center for v in ys]
    spread = sumprod(ys, ys)
    best = max(0.0035*mass, 0.25*spread), insufficient if pending else unchanged
    abrupt = False
    tail = median(ys[-max(3, len(xs)//8):])
    crest = max(range(1, stop-1), key=smooth.__getitem__)
    peak = smooth[crest]-center
    pulses = (list(excursions(times, smooth, peak+center-0.40*(peak-tail)))
              if peak-tail > 0.16 else [])
    if len(pulses) > 1:
        durations = sorted((times[end-1]-times[start], start, end) for start, end in pulses)
        duration, start, end = durations[-1]
        pulses = [(start, end)] if duration > 2*durations[-2][0] else []
    pulse = len(pulses) == 1 and any(pulses[0][0] <= j < pulses[0][1] for j in points)
    width = max(2, len(ys)//15)
    early = median(ys[-3*width:-2*width])
    middle = median(ys[-2*width:-width])
    late = median(ys[-width:])
    rising_tail = middle-early > 0.015 and late-middle > 0.015

    def eligible(i):
        return (6 <= i < limit and times[i-1]-times[0] >= 10
                and times[-1]-times[i] >= 14)

    def compare(label, i, profile, penalty=1, sharp=False):
        nonlocal best, abrupt
        variance = sumprod(profile, profile)-sum(profile)**2/mass
        cross = sumprod(profile, ys)
        if variance > 0 and cross > 0.13*variance:
            strength = cross*cross/variance*penalty
            if strength > best[0]:
                best = strength, (label, i)
                abrupt = sharp

    lengths = [j/12 for j in range(1, 12)]
    for i in candidates:
        if not eligible(i):
            continue
        onset = (times[i]+times[i-1])/2-times[0]
        width = xs[-1]-onset
        if width <= 0:
            continue
        elapsed = [max(0, x-onset)/width for x in xs]
        before = median(ys[:max(3, bisect_left(points, i))])
        gain = max(0.17, min(5, tail-before))
        ratio = expm1(gain)
        compare("step_stable", i, [x > onset for x in xs], sharp=True)
        for length in lengths:
            level = [v for z, v in zip(elapsed, ys) if z >= length]
            penalty = 0.94 if rising_tail else 1 if max(level)-min(level) < 0.04 else 0.98
            ramp = [min(1, z/length) for z in elapsed]
            compare("step_stable", i, ramp, penalty)
            compare("step_stable", i, [log1p(ratio*z)/gain for z in ramp], penalty*0.999)
        for power in (0.7, 0.8, 1, 1.5, 2, 3):
            rise = [z**power for z in elapsed]
            compare("sustained_rise", i, rise, 0.99)
            compare("sustained_rise", i, [
                log1p(ratio*z)/gain for z in rise
            ], 0.98)
        if pulse:
            start, end = pulses[0]
            drop = min(1, max(0.5, (peak-tail)/max(0.18, peak-before)))
            for j in {start, crest}:
                top = times[j]-times[0]
                if not onset < top < xs[-1]-1:
                    continue
                for descent in {top, max(top, times[end-1]-times[0])}:
                    for recovery in (2, 8, (xs[-1]-top)/2):
                        compare("spike_recovery", i, [
                            min(1, z*width/(top-onset))
                            - drop*min(1, max(0, x-descent)/recovery)
                            for x, z in zip(xs, elapsed)
                        ], 0.94)
    label, i = best[1]
    if i is None:
        if len(pulses) == 1:
            start, end = pulses[0]
            if (eligible(start) and end-start >= 3 and end <= stop-3
                    and times[end-1]-times[start] < 0.1*(times[-1]-times[0])
                    and peak-tail > 0.22):
                return "spike_recovery", times[start]
        return label, None
    if abrupt and stride > 1:
        prefix = list(accumulate((v-filtered[0] for v in filtered[:stop]), initial=0))
        mean = prefix[-1]/stop
        options = (j for j in range(i-stride, i+2*stride) if eligible(j))
        i = max(options, key=lambda j: (j*mean-prefix[j])/(j*(stop-j))**0.5)
    if label == "spike_recovery" and times[i]-times[i-1] > 8 and signal[i]-signal[i-1] > 0.22:
        return label, times[i]
    if label == "step_stable" and i >= 14:
        history = sorted(filtered[:i])
        high = history[i*9//10]
        if high-history[i//10] > 0.22:
            for j in range(i, min(stop-3, bisect_left(times, times[i]+12))):
                if eligible(j) and median(filtered[j:j+3]) > high+0.17:
                    i = j
                    break
    return label, (times[i-1]+times[i])/2


if __name__ == "__main__":
    output = Path(environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    output.mkdir(parents=True, exist_ok=True)
    for path in Path(environ.get("MAKEFUN_INPUT_DIR", "/input")).glob("*.in"):
        label, onset = classify(**json.loads(path.read_text(encoding="utf-8")))
        (output / path.with_suffix(".out").name).write_text(
            json.dumps(dict(label=label, onset_time=onset)) + "\n", encoding="utf-8")
