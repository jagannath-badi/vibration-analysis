import json
from bisect import bisect_left
from math import expm1, log, log1p, sumprod
from os import environ
from pathlib import Path
from statistics import median


def classify(timestamps, values):
    insufficient = "insufficient_data", None
    unchanged = "no_change", None
    n = len(values)
    if n < 15 or timestamps[-1]-timestamps[0] < 14:
        return insufficient
    levels = list(map(log, values))
    cadence = median(b-a for a, b in zip(timestamps, timestamps[1:]))
    left = (levels[0] < min(levels[1:4])-1.1
            and timestamps[1]-timestamps[0] > max(4, 4*cadence))
    right = (levels[-1] < min(levels[-4:-1])-1.1
             and timestamps[-1]-timestamps[-2] > max(4, 4*cadence))
    levels, timestamps = levels[left:n-right], timestamps[left:n-right]
    n = len(levels)
    if n < 15 or timestamps[-1]-timestamps[0] < 14:
        return insufficient
    ordered = sorted(levels)
    _, band = max((ordered[i]-ordered[i-1], i) for i in range(2, n-2))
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
                and min(t-timestamps[i-1], timestamps[i+1]-t) > max(4, 4*cadence)):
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
        prior = filtered[max(0, i-8):i]
        if min(tail) > median(prior)+0.075 and median(tail) > median(prior)+0.15:
            rise = filtered[i-1]-filtered[i-4]
            projected = rise*(times[i]-times[i-1])/(times[i-1]-times[i-4])
            if rise > 0.07 and abs(tail[0]-filtered[i-1]-projected) < max(0.10, projected*0.3):
                break
            earlier = max(min(a, b) for a, b in zip(filtered[:i-1], filtered[1:i]))
            pending = (times[-1]-(times[i-1]+times[i])/2 < 7
                       and median(tail) > earlier+0.13)
            stop = i
            break

    # Fit a small family of level profiles after removing the common intercept.
    stride = max(1, stop//80)
    points = list(range(0, stop, stride))
    if stride > 1 and max(times[b]-times[a] for a, b in
                         zip(points, points[1:]+[stop-1])) > 12*cadence*stride:
        duration = times[stop-1]-times[0]
        coverage = (bisect_left(times, times[0]+duration*j/48, 0, stop-1) for j in range(49))
        points = sorted({*points, *coverage, stop-1})
    smooth = [median(filtered[max(0, i-1):min(i+2, stop)]) for i in range(stop)]
    xs = [times[i]-times[0] for i in points]
    ys = [smooth[i] for i in points]
    center = sum(ys)/len(ys)
    ys = [v-center for v in ys]
    spread = sumprod(ys, ys)
    best = max(0.0035*len(xs), 0.25*spread), insufficient if pending else unchanged
    abrupt = False
    crest = max(range(1, len(ys)-2), key=lambda i: median(ys[i-1:i+2]))
    tail = median(ys[-max(3, len(xs)//8):])
    stable = max((x for x, v in zip(xs, ys) if abs(v-tail) > 0.025), default=xs[0])
    peak = ys[crest]

    def elevations(level):
        start = 0
        for i, value in enumerate(smooth):
            if value <= level:
                if i-start >= 2 and times[i-1]-times[start] >= 1:
                    yield start, i
                start = i+1
        if stop-start >= 2 and times[stop-1]-times[start] >= 1:
            yield start, stop

    pulse = list(elevations(peak+center-0.40*(peak-tail))) if peak-tail > 0.16 else []

    def compare(label, onset, profile, penalty=1, sharp=False):
        nonlocal best, abrupt
        variance = sumprod(profile, profile) - sum(profile)**2/len(xs)
        cross = sumprod(profile, ys)
        if variance > 0 and cross > 0.13*variance:
            strength = cross*cross/variance*penalty
            if strength > best[0]:
                best = strength, (label, times[0]+onset)
                abrupt = sharp

    candidates = range(6, min(stop, len(times)-6), stride)
    if len(points) > (stop+stride-1)//stride:
        candidates = sorted({*candidates, *points})
    for i in candidates:
        if not 6 <= i < min(stop, len(times)-6):
            continue
        if times[i-1]-times[0] < 10 or times[-1]-times[i] < 14:
            continue
        onset = (times[i]+times[i-1])/2-times[0]
        width = xs[-1]-onset
        if width <= 0:
            continue
        elapsed = [max(0, x-onset)/width for x in xs]
        before = median(ys[:max(3, bisect_left(points, i))])
        gain = max(0.17, min(5, tail-before))
        ratio = expm1(gain)
        compare("step_stable", onset, [x > onset for x in xs], sharp=True)
        lengths = (0.14, 0.24, 0.38, 0.55, 0.73, 0.82)
        if onset < stable <= xs[-1]-8:
            lengths += ((stable-onset)/width,)
        for length in lengths:
            level = [v for z, v in zip(elapsed, ys) if z >= length]
            penalty = 1 if max(level)-min(level) < 0.04 else 0.98
            ramp = [min(1, z/length) for z in elapsed]
            compare("step_stable", onset, ramp, penalty)
            compare("step_stable", onset, [log1p(ratio*z)/gain for z in ramp], penalty*0.999)
        for power in (0.7, 1, 1.5, 2, 3):
            compare("sustained_rise", onset, [z**power for z in elapsed], 0.99)
            compare("sustained_rise", onset, [
                log1p(ratio*z**power)/gain for z in elapsed
            ], 0.98)
        if len(pulse) == 1 and xs[crest] > onset and xs[-1] > xs[crest]+1:
            _, peak_end = pulse[0]
            drop = min(1, max(0.5, (peak-tail)/max(0.18, peak-before)))
            for offset in (0, 1, 2):
                top = xs[crest+offset]
                if top <= onset or top >= xs[-1]:
                    continue
                for descent in {top, max(top, times[peak_end-1]-times[0])}:
                    for recovery in (2, 6, 12, (xs[-1]-top)/2):
                        compare("spike_recovery", onset, [
                            min(1, z*width/(top-onset))
                            - drop*min(1, max(0, x-descent)/recovery)
                            for x, z in zip(xs, elapsed)
                        ], 0.94)
    label, onset = best[1]
    if onset is None:
        # A short pulse in a long record can fall between the sampled fit points.
        intervals = list(elevations(sorted(smooth)[stop*9//10]+0.18))
        if len(intervals) == 1:
            start, end = intervals[0]
            if (start >= 6 and end-start >= 3 and end <= stop-3
                    and len(times)-start >= 7 and times[start-1]-times[0] >= 10
                    and times[-1]-times[start] >= 14):
                return "spike_recovery", times[start]
        return label, onset
    i = bisect_left(times, onset)
    if abrupt and stride > 1:
        left, right = max(6, i-stride), min(stop, i+2*stride)
        center = median(filtered[left:right])
        total = sum(filtered[:left])-left*center
        best_split = float("-inf"), i
        mean = sum(filtered[:stop])/stop-center
        for j in range(left, min(right, len(times)-6)):
            strength = (j*mean-total)/(j*(stop-j))**0.5
            if strength > best_split[0] and times[j-1]-times[0] >= 10 and times[-1]-times[j] >= 14:
                best_split = strength, j
            total += filtered[j]-center
        i = best_split[1]
        onset = (times[i-1]+times[i])/2
    if label == "spike_recovery" and times[i]-times[i-1] > 8 and signal[i]-signal[i-1] > 0.22:
        onset = times[i]
    if label == "step_stable" and i >= 14:
        history = sorted(filtered[:i])
        high = history[i*9//10]
        if high-history[i//10] > 0.22:
            for j in range(i, min(stop-3, len(times)-6, bisect_left(times, times[i]+12))):
                if times[-1]-times[j] >= 14 and median(filtered[j:j+3]) > high+0.17:
                    onset = (times[j-1]+times[j])/2
                    break
    if label == "step_stable" and not abrupt:
        width = max(3, len(ys)//15)
        first = median(ys[-3*width:-2*width])
        middle = median(ys[-2*width:-width])
        last = median(ys[-width:])
        if middle-first > 0.015 and last-middle > 0.015:
            label = "sustained_rise"
    return label, onset


if __name__ == "__main__":
    output = Path(environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    output.mkdir(parents=True, exist_ok=True)
    for path in Path(environ.get("MAKEFUN_INPUT_DIR", "/input")).glob("*.in"):
        label, onset = classify(**json.loads(path.read_text(encoding="utf-8")))
        (output / path.with_suffix(".out").name).write_text(
            json.dumps(dict(label=label, onset_time=onset)) + "\n", encoding="utf-8")
