"""Classify the active vibration baseline using change points in elapsed days."""

from bisect import bisect_left, bisect_right
from functools import cache
from itertools import groupby, pairwise
import json
from math import expm1, log
import os
from pathlib import Path
from statistics import median
from typing import NamedTuple


MIN_EFFECT = log(1.10)  # Practical significance in addition to local noise.
UNCHANGED = "no_change", None
INSUFFICIENT = "insufficient_data", None


def cadence(times):
    return median(b - a for a, b in pairwise(times)) if len(times) > 1 else 0.0


def scatter(values):
    # Median absolute increments, scaled to the scatter of independent readings.
    return max(0.012, 1.05 * median(abs(b - a) for a, b in pairwise(values)))


def floor_activity(times, values, ordered, split, cutoff):
    active = [v > cutoff for v in values]
    floor = ordered[split // 2]
    width = ordered[3 * split // 4] - ordered[split // 4]
    very_low = floor - max(log(2), 3 * width)
    upper = ordered[(3 * len(values) + split) // 4] + log(2)
    typical = cadence([t for t, running in zip(times, active) if running])
    kept = []
    for i, (t, value) in enumerate(zip(times, values)):
        if 0 < i < len(values) - 1:
            left, right = active[i - 1], active[i + 1]
            nearby = max(t - times[i - 1], times[i + 1] - t) <= 4 * typical
        else:
            neighbors = slice(1, 3) if i == 0 else slice(-3, -1)
            left, right = active[neighbors]
            nearby = abs(times[1 if i == 0 else -2] - t) <= 4 * typical
        if active[i] and (left or right or value < upper):
            kept.append(i)
        elif not active[i] and left and right and nearby and value < very_low:
            kept.append(i)
    return kept


def active_readings(times, values):
    ordered = sorted(values)
    n = len(ordered)
    # Only consider gaps that separate a populated band from operating readings.
    gaps = ((ordered[i] - ordered[i - 1], i) for i in range(2, n))
    for gap, i in sorted(gaps, reverse=True)[:12]:
        if gap < log(1.45):
            break
        separation = ordered[(i + n) // 2] - ordered[i // 2]
        if separation < log(2.8):
            continue
        cutoff = (ordered[i] + ordered[i - 1]) / 2
        active = [j for j, value in enumerate(values) if value > cutoff]
        runs = [(high, sum(1 for _ in group))
                for high, group in groupby(value > cutoff for value in values)]
        if len(active) < 4 and all(count == 1 for high, count in runs if high):
            continue
        interior = [count for high, count in runs[1:-1] if not high]
        if max(interior, default=0) >= 2 or len(interior) >= 3:
            return floor_activity(times, values, ordered, i, cutoff)
        if i < 6 or len(active) < 3 or gap < log(3) or separation < log(6):
            continue
        # An isolated glitch must not fragment an otherwise one-sided run.
        active = floor_activity(times, values, ordered, i, cutoff)
        if (not active or len(active) != active[-1] - active[0] + 1
                or (active[0] != 0 and active[-1] != n - 1)):
            continue
        # A boundary floor needs corroboration beyond amplitude. At a common
        # cadence, look for a tight floor beside a varying operating band.
        floor_width = ordered[3 * i // 4] - ordered[i // 4]
        active_width = ordered[i + 3 * (n - i) // 4] - ordered[i + (n - i) // 4]
        near_floor = floor_width < log(1.06) and active_width > max(log(1.10), 3 * floor_width)
        active_times = times[active[0]:active[-1] + 1]
        inactive_times = times[:active[0]] + times[active[-1] + 1:]
        short_run = len(active) < 15 or active_times[-1] - active_times[0] < 14
        faster_run = short_run and cadence(inactive_times) >= 4 * cadence(active_times)
        if near_floor or faster_run:
            return active
    return list(range(n))


def clean_readings(values):
    noise = scatter(values)
    clean = []
    for i, value in enumerate(values):
        if 0 < i < len(values) - 1:
            low, high = sorted((values[i - 1], values[i + 1]))
            excess = max(low - value, value - high)
            isolated = excess > max(log(1.5), 5 * noise, high - low)
        else:
            nearby = values[1:4] if i == 0 else values[-4:-1]
            low, high = min(nearby), max(nearby)
            excess = max(low - value, value - high)
            isolated = excess > max(log(2), 6 * noise, high - low)
        if not isolated:
            clean.append(i)
    return clean


def restart_indices(times, source_indices):
    typical = cadence(times)
    return [i for i in range(1, len(times))
            if times[i] - times[i - 1] > max(1.0, typical * (
                1.5 if source_indices[i] - source_indices[i - 1] > 2 else 6))]


def summarize(times, values, clean):
    width = max(0.125, min(1.0, (times[-1] - times[0]) / 300))
    groups = [list(group) for _, group in groupby(clean, lambda i: int(times[i] / width))]
    x = [median(times[i] for i in group) for group in groups]
    y = [median(values[i] for i in group) for group in groups]
    edges = [times[0]]
    edges.extend((times[a[-1]] + times[b[0]]) / 2 for a, b in pairwise(groups))
    edges.append(times[groups[-1][-1]])
    return x, y, edges


def remove_regime_offset(values, noise):
    """Align two operating levels when comparable jumps repeatedly reverse."""
    jumps = []
    for i in range(2, len(values) - 1):
        left, right = values[max(0, i - 3):i], values[i:i + 3]
        change = median(right) - median(left)
        size = abs(change)
        if (size >= max(MIN_EFFECT, 2.8 * noise)
                and (values[i] - values[i - 1]) * change >= 0.55 * size * size
                and max(max(left) - min(left), max(right) - min(right))
                <= max(3.5 * noise, 0.4 * size)):
            jumps.append((i, change))
    magnitudes = sorted(abs(change) for _, change in jumps)
    best = []
    for size in magnitudes[::max(1, len(magnitudes) // 24)]:
        matching = []
        tolerance = max(0.05, 0.28 * size)
        for i, change in jumps:
            if abs(abs(change) - size) <= tolerance:
                if matching and matching[-1][1] * change > 0:
                    # Nearby candidates can describe the same switch. A later
                    # jump in the same direction can be genuine baseline motion.
                    if (i - matching[-1][0] <= 2
                            and abs(abs(change) - size) < abs(abs(matching[-1][1]) - size)):
                        matching[-1] = i, change
                else:
                    matching.append((i, change))
        if len(matching) > len(best):
            best = matching
    if len(best) < 3:
        return values
    offset = median(abs(change) for _, change in best)
    high = best[0][1] < 0
    switches = dict(best)
    adjusted = []
    for i, value in enumerate(values):
        if i in switches:
            high = switches[i] > 0
        adjusted.append(value - offset if high else value)
    return adjusted


def restart_weights(x, y, restarts, noise):
    weights = [1.0] * len(x)
    # Use a few days of evidence on each side of settling, bounded in elapsed time.
    settling = min(4.0, max(1.0, 3 * cadence(x)))
    for time, next_time in pairwise([*restarts, float("inf")]):
        a = bisect_left(x, time)
        b = bisect_left(x, min(time + settling, next_time))
        c = bisect_right(x, min(time + 3 * settling, next_time))
        if b > a and c - b >= 2:
            settled = median(y[b:c])
            effect = max(MIN_EFFECT, 2.2 * noise)
            fall = y[a] - settled
            if fall > effect and any(0.2 * fall <= y[a] - v <= 0.9 * fall for v in y[a + 1:b + 1]):
                for i in range(a, b):
                    if y[i] - settled > effect:
                        weights[i] = 0.0
    return weights


class Model(NamedTuple):
    label: str
    start: int
    top: int
    down: int
    end: int
    level: float
    gain: float
    second: float
    loss: float
    power: int = 1


def fraction(t, a, b):
    if t < a:
        return 0.0
    if t >= b:
        return 1.0
    return (t - a) / (b - a)


class Profile:
    def __init__(self, x, y, edges, weights):
        self.x, self.y, self.edges, self.weights = x, y, edges, weights
        self.n = len(x)
        span = edges[-1] - edges[0]
        self.grid = [(t - edges[0]) / span for t in edges]
        self.sums = [(0.0,) * 5]
        self.higher_sums = [(0.0,) * 3]
        self.square = 0.0
        for t, value, w in zip(x, y, weights):
            t = (t - edges[0]) / span
            sw, sx, sy, sxx, sxy = self.sums[-1]
            self.sums.append((sw + w, sx + w * t, sy + w * value,
                              sxx + w * t * t, sxy + w * t * value))
            xxx, xxxx, xxy = self.higher_sums[-1]
            self.higher_sums.append((xxx + w * t ** 3, xxxx + w * t ** 4,
                                     xxy + w * t * t * value))
            self.square += w * value * value
        self.weight, _, self.total, _, _ = self.sums[-1]
        self.mean = self.total / self.weight
        self.flat_loss = self.square - self.total * self.mean

    def moments(self, a, b):
        # Weighted sums of a unit ramp, its square, and its product with y.
        w, x, y, xx, xy = self.sums[b]
        tail_w, tail_y = self.weight - w, self.total - y
        if a == b:
            return tail_w, tail_w, tail_y
        aw, ax, ay, axx, axy = self.sums[a]
        w, x, y, xx, xy = w - aw, x - ax, y - ay, xx - axx, xy - axy
        left = self.grid[a]
        width = self.grid[b] - left
        return (tail_w + (x - left * w) / width,
                tail_w + (xx - 2 * left * x + left * left * w) / (width * width),
                tail_y + (xy - left * y) / width)

    def quadratic_moments(self, a):
        # Expand powers of (t - start) over the suffix using prefix sums.
        w, x, y, xx, xy = (last - first for first, last in zip(self.sums[a], self.sums[-1]))
        xxx, xxxx, xxy = (last - first for first, last in zip(
            self.higher_sums[a], self.higher_sums[-1]))
        start = self.grid[a]
        width = 1 - start
        square = xx - 2 * start * x + start ** 2 * w
        fourth = xxxx - 4 * start * xxx + 6 * start ** 2 * xx - 4 * start ** 3 * x + start ** 4 * w
        return (square / width ** 2, fourth / width ** 4,
                (xxy - 2 * start * xy + start ** 2 * y) / width ** 2)

    def fit(self, label, a, b, c, d, power=1):
        x, xx, xy = self.quadratic_moments(a) if power == 2 else self.moments(a, b)
        var_x = xx - x * x / self.weight
        cov_x = xy - x * self.mean
        if var_x <= 1e-9:
            return None
        second = z = cov_z = 0.0
        if c < self.n:
            z, zz, zy = self.moments(c, d)
            var_z = zz - z * z / self.weight
            cov_z = zy - z * self.mean
            # The first ramp is 1 wherever the second is nonzero.
            cross = z * (1 - x / self.weight)
            det = var_x * var_z - cross * cross
            if det <= 1e-9:
                return None
            gain = (cov_x * var_z - cov_z * cross) / det
            second = (cov_z * var_x - cov_x * cross) / det
        else:
            gain = cov_x / var_x
        level = self.mean - (gain * x + second * z) / self.weight
        loss = self.flat_loss - gain * cov_x - second * cov_z
        return Model(label, a, b, c, d, level, gain, second, loss, power)

    def robust_loss(self, model, clip):
        a, b, c, d = (self.edges[i] for i in model[1:5])
        loss = 0.0
        for t, y, weight in zip(self.x, self.y, self.weights):
            progress = fraction(t, a, b)
            if model.power == 2:
                progress *= progress
            residual = abs(y - model.level - model.gain * progress
                           - model.second * fraction(t, c, d))
            clipped = min(residual, clip)
            loss += weight * clipped * (2 * residual - clipped)
        return loss


def eligible(times, onset):
    i = bisect_left(times, onset)
    return (6 <= i <= len(times) - 7 and times[i - 1] - times[0] >= 10
            and times[-1] - times[i] >= 14)


def departure(model, edges, clean_times, clean_values, noise):
    onset = edges[model.start]
    # When most of a fitted ramp is concentrated in a local jump, locate the
    # observed break. This also prevents a short tail borrowing flat prehistory.
    first = max(2, bisect_left(clean_times, onset) - 1)
    last = min(len(clean_times) - 1, bisect_right(clean_times, edges[model.top]) + 1)
    contrast = max(0.5 * model.gain, 2.2 * noise, 0.75 * MIN_EFFECT)
    baseline_margin = (max(2 * noise, 0.33 * model.gain)
                       if model.label == "step_stable" else contrast)
    for i in range(first, last):
        if clean_values[i] - clean_values[i - 1] < 0.65 * contrast:
            continue
        before = median(clean_values[max(0, i - 3):i])
        after = median(clean_values[i:i + 3])
        if after - before >= contrast and before - model.level <= baseline_margin:
            if model.label == "spike_recovery":
                return clean_times[i]
            return (clean_times[i - 1] + clean_times[i]) / 2
    return onset


def elapsed_trend(x, y, weights, start):
    """Estimate the change over a suffix from well-separated time-block medians."""
    readings = [(x[i], y[i]) for i in range(start, len(x)) if weights[i] > 0]
    if len(readings) < 3:
        return None
    end = readings[-1][0]
    span = end - readings[0][0]
    blocks = []
    for _, group in groupby(readings, lambda p: min(7, int(8 * (end - p[0]) / span))):
        times, values = zip(*group)
        blocks.append((median(times), median(values)))
    if len(blocks) < 3:
        return None
    slopes = [(right - left) / (b - a) for i, (a, left) in enumerate(blocks)
              for b, right in blocks[i + 1:] if b - a >= 0.30 * span]
    if not slopes:
        return None
    slope = median(slopes)
    residuals = [v - slope * (t - end) for t, v in blocks]
    center = median(residuals)
    noise = 1.4826 * median(abs(r - center) for r in residuals)
    return slope * span, noise


def rising_at_end(x, start, noise, trend):
    span = x[-1] - x[start]
    recent = trend(bisect_left(x, x[-1] - min(14, 0.40 * span), start))
    if recent:
        change, scatter = recent
        if change > max(0.025, 0.65 * noise, scatter):
            return True
        if (abs(change) < 0.02 and scatter < 0.45 * noise) or change < -max(noise, scatter):
            return False
    extended = trend(bisect_left(x, x[-1] - min(30, 0.55 * span), start))
    return extended is not None and extended[0] > max(0.045, noise, 1.5 * extended[1])


def plateau_at_end(x, start, gain, noise, trend):
    whole = trend(start)
    if whole is None:
        return False
    # A short terminal rise can occur inside a long, otherwise stable regime.
    span = x[-1] - x[start]
    if span < 28:
        recent = trend(bisect_left(x, x[-1] - 14, start))
        if recent and recent[0] > max(0.035, 0.75 * noise, recent[1]):
            return False
    change, scatter = whole
    change *= min(1.0, 14 / span)
    tolerance = max(0.04, noise, 1.3 * scatter, 0.15 * gain)
    return -1.5 * tolerance <= change <= tolerance


def find_change(times, x, y, edges, weights, noise, clean_times, clean_values):
    n = len(x)
    if n < 5:
        return None
    profile = Profile(x, y, edges, weights)
    clip = max(0.06, 2.5 * noise)
    effect = max(MIN_EFFECT, 2.0 * noise)
    penalty = max(0.018, noise) ** 2 * (log(n) + 0.03 * n)
    stride = max(1, n // 72)
    candidates = set(range(1, n, stride))
    if stride > 1:
        jumps = sorted(range(3, n - 1), key=lambda i: -abs(
            median(y[i:i + 3]) - median(y[i - 3:i])))
        gaps = sorted(range(1, n), key=lambda i: x[i - 1] - x[i])
        candidates.update(jumps[:20] + gaps[:10])
    candidates = sorted(candidates)
    starts = {i for i in candidates if eligible(times, edges[i])}
    best = {name: {} for name in ("step_stable", "sustained_rise", "spike_recovery")}

    def evaluate(label, a, b, c=n, d=n, power=1):
        model = profile.fit(label, a, b, c, d, power)
        if model is None or model.gain < effect:
            return None
        if label == "spike_recovery":
            # Compare recovery on the amplitude scale, normalized to the peak.
            if model.second >= 0 or -expm1(model.second) < -0.55 * expm1(-model.gain):
                return None
        if label in ("step_stable", "sustained_rise") and c < n:
            if model.second < max(0.022, 1.2 * noise):
                return None
        return model

    def complexity(model):
        return 1 + (model.top != model.start) + (model.down < n) + (model.end > model.down)

    def consider(label, a, b, c=n, d=n, power=1):
        model = evaluate(label, a, b, c, d, power)
        if model is not None:
            cost = model.loss + penalty * complexity(model)
            previous = best[label].get(a)
            if previous is None or cost < previous[0]:
                best[label][a] = cost, model

    for a in sorted(starts):
        consider("sustained_rise", a, n)
        consider("sustained_rise", a, n, power=2)
        plateau_span = min(14, max(3, 0.17 * (x[-1] - edges[a])))
        for b in candidates:
            if b < a or n - b < 3 or x[-1] - x[b] < plateau_span:
                continue
            consider("step_stable", a, b)
            if b > a + 1 and x[b - 1] - x[a] >= 1:
                consider("spike_recovery", a, a, b, b)
            if b > a + 1:
                consider("sustained_rise", a, b, b, n)

    ramps = sorted(best["step_stable"].values())[:4]
    for _, model in ramps:
        a, end = model.start, model.top
        if end - a < 6:
            continue
        radius = max(6, 2 * stride)
        for start in candidates:
            if abs(start - a) > radius or start not in starts:
                continue
            for middle in candidates:
                if start + 2 <= middle <= end - 2:
                    consider("step_stable", start, middle, middle, end)

    pulses = sorted(best["spike_recovery"].values())[:4]
    for _, model in pulses:
        a, c = model.start, model.down
        width = max(2, c - a)
        peak = max(range(a, c), key=lambda i: median(y[max(a, i - 1):min(c, i + 2)]))
        for b in sorted({a, peak, c - 1}):
            nearby = [i for i in candidates if a - width <= i <= min(b, a + 2) and i in starts]
            for i in nearby[::max(1, len(nearby) // 12)]:
                for j in sorted({b, c}):
                    for k in sorted({max(j, c), min(n - 2, c + max(2, width // 2)),
                                     min(n - 2, c + width)}):
                        if j <= k and i < j and x[j - 1] - x[i] >= 1:
                            consider("spike_recovery", i, b, j, k)

    # Rerank a bounded set of coarse fits with Huber loss, then refine onset.
    def cost(model):
        return profile.robust_loss(model, clip) + penalty * complexity(model)

    finalists = [model for family in best.values()
                 for _, model in sorted(family.values())[:7]]
    if not finalists:
        return None
    early = median(y[:max(2, n // 4)])
    late = median(y[-max(2, n // 4):])
    drift = min(MIN_EFFECT, max(-MIN_EFFECT, late - early))
    center = median(v - drift * fraction(t, edges[0], edges[-1]) for t, v in zip(x, y))
    flat = Model("no_change", 0, n, n, n, center, drift, 0.0, 0.0)
    limit = 0.84 * profile.robust_loss(flat, clip)

    @cache
    def trend(start):
        return elapsed_trend(x, y, weights, start)

    for winner_cost, winner in sorted((cost(model), model) for model in finalists):
        if winner_cost >= limit:
            break
        if winner.label == "sustained_rise" and not rising_at_end(x, winner.start, noise, trend):
            continue
        if winner.label == "step_stable":
            plateau = winner.end if winner.down < n else winner.top
            if not plateau_at_end(x, plateau, winner.gain + winner.second, noise, trend):
                continue
        if winner.label == "spike_recovery":
            elevated = [x[i] for i in range(winner.start, winner.end)
                        if weights[i] > 0 and y[i] - winner.level >= max(effect, 0.22 * winner.gain)]
            if len(elevated) < 2 or elevated[-1] - elevated[0] < 1:
                continue
        onset = departure(winner, edges, clean_times, clean_values, noise)
        if not eligible(times, onset):
            continue
        if onset == edges[winner.start]:
            origin = winner
            for a in range(max(1, origin.start - stride - 2), min(n, origin.start + stride + 3)):
                if not eligible(times, edges[a]) or (origin.top > origin.start and a > origin.top):
                    continue
                b = a if origin.top == origin.start else origin.top
                model = evaluate(origin.label, a, b, origin.down, origin.end, origin.power)
                if model is not None:
                    model_cost = cost(model)
                    if model_cost < winner_cost:
                        refined = departure(model, edges, clean_times, clean_values, noise)
                        if eligible(times, refined):
                            winner, winner_cost, onset = model, model_cost, refined
        return winner.label, onset
    return None


def elevated_tail(times, values, clean, restarts, noise):
    effect = max(MIN_EFFECT, 2.5 * noise)
    for size in range(2, 6):
        if len(clean) <= size + 2:
            break
        first = clean[-size]
        if times[-1] - (times[first - 1] + times[first]) / 2 >= 7:
            continue
        history = clean[max(0, len(clean) - size - 12):-size]
        before = [values[i] for i in history]
        base = median(before)
        # Use a separately observed plateau if an earlier step ended recently.
        recent = before[-4:]
        if len(recent) == 4 and max(recent) - min(recent) <= max(0.065, 1.7 * noise):
            base = max(base, median(recent))
        elif len(history) >= 3 and times[history[-1]] - times[history[-3]] >= 2:
            recent = before[-3:]
            if max(recent) - min(recent) <= max(0.025, 0.65 * noise):
                base = max(base, median(recent))
        tail = [values[i] for i in clean[-size:]]
        level = median(tail)
        if (min(tail) - base < 0.65 * effect or level - base < effect
                or values[clean[-size - 1]] - base >= 0.65 * effect):
            continue
        tolerance = max(0.07, 2 * noise)
        similar_start = similar_count = 0
        for i in clean[:-size]:
            if abs(values[i] - level) <= tolerance:
                if not similar_count:
                    similar_start = i
                similar_count += 1
                if similar_count >= 3 and times[i] - times[similar_start] >= 1:
                    break
            else:
                similar_count = 0
        else:
            # A tail that is already decaying just after a restart is temporary.
            previous_restart = bisect_right(restarts, first) - 1
            near_restart = previous_restart >= 0 and times[first] - times[restarts[previous_restart]] <= 2
            if not near_restart or tail[0] - tail[-1] < max(noise, 0.2 * (level - base)):
                return first
    return None


def classify(timestamps, amplitudes):
    values = [log(v) for v in amplitudes]
    active = active_readings(timestamps, values)
    times = [timestamps[i] for i in active]
    if len(times) < 15 or times[-1] - times[0] < 14:
        return INSUFFICIENT
    values = [values[i] for i in active]
    clean = clean_readings(values)
    restarts = restart_indices(times, active)
    tail_start = None
    if len(clean) >= 3:
        tail_start = elevated_tail(times, values, clean, restarts,
                                   scatter([values[i] for i in clean]))
    if tail_start is not None:
        # Mask tail amplitudes for the fit. The raw active times still provide
        # support for the earlier onset, including active glitches and the tail.
        clean = [i for i in clean if i < tail_start]
        restarts = [i for i in restarts if i < tail_start]
    if len(clean) >= 3:
        clean_values = [values[i] for i in clean]
        noise = scatter(clean_values)
        adjusted = values.copy()
        for i, value in zip(clean, remove_regime_offset(clean_values, noise)):
            adjusted[i] = value
        x, y, edges = summarize(times, adjusted, clean)
        if len(x) >= 5:
            fit_noise = scatter(y)
            weights = restart_weights(x, y, [times[i] for i in restarts], fit_noise)
            change = find_change(times, x, y, edges, weights, fit_noise,
                                 [times[i] for i in clean], [adjusted[i] for i in clean])
            if change:
                return change
    return INSUFFICIENT if tail_start is not None else UNCHANGED


def main():
    input_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(input_dir.glob("*.in")):
        with path.open(encoding="utf-8") as source:
            case = json.loads(source.readline())
        label, onset = classify(case["timestamps"], case["values"])
        answer = json.dumps({"label": label, "onset_time": onset}, allow_nan=False,
                            separators=(",", ":"))
        (output_dir / (path.stem + ".out")).write_bytes((answer + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
