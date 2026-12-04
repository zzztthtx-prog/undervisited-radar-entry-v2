"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of Roblox game records and writes a ranked shortlist
of the games under 25,000 visits most likely to pass 100,000 visits
within the 30 days after the snapshot.

Method: a hard filter (visits < 25,000 and released at most 59 days
ago), 14 robust per-game features (spike-resistant recent level,
Theil-Sen log-slopes, day-over-day spread, spike ratio, favorites
share, session length, two 30-day projection margins, size, age,
recency and growth), and an ensemble of two logistic scorers whose
weights were fitted on the 12 public practice snapshots (each fit
retrained with hard-negative emphasis). A platform-drift gate returns
an empty list for weeks whose whole platform is flat or falling (the
weeks where nothing breaks out).

Usage:
  python3 main.py <input.in> <output.out>   # file to file
  python3 main.py                           # /input/<id>.in -> /output/<id>.out
  cat snapshot.json | python3 main.py -     # stdin -> stdout
"""
import glob
import json
import math
import os
import sys

# ---------------------------------------------------------------- model
# Logistic scorers fitted on the practice snapshots (features
# standardized with MU/SD). Revision 2: an ensemble of two fits, both
# retrained with hard-negative emphasis (top-10 false positives
# upweighted x4, then refit) but with different positive class weights
# (2.0 and 1.0); the entry averages their probabilities. Same dev score
# as the single fit (92) with thicker margins and a better
# leave-one-snapshot-out mean (0.610 vs 0.586).
MODELS = [
    ([-1.009490, -1.192281, -0.063384, 0.206329, -2.275470, 0.180712,
      0.257275, 0.267338, 0.311283, 0.599278, -0.202824, 0.872392,
      1.512439, 1.827775], -3.830573),
    ([-0.980622, -1.166014, -0.033254, 0.227347, -2.161123, 0.224251,
      0.249038, 0.283461, 0.288097, 0.589106, -0.207499, 0.886693,
      1.285846, 1.852052], -4.485271),
]
MU = [5.099830, 0.055502, 0.146581, 0.069659, 0.805617, 2.095209,
      0.053105, 13.892085, -1.456105, 7.852642, 2.568570, 0.413598,
      2.207320, -1.377327]
SD = [1.542709, 0.145961, 0.388109, 0.257206, 0.669576, 2.408973,
      0.030532, 7.806507, 2.237511, 1.347353, 1.039654, 0.300979,
      2.759253, 2.541434]

THRESHOLD = 0.12   # minimum breakout probability for a pick
DRIFT_MIN = 0.005  # platform drift below this -> empty list (quiet gate)
MAX_PICKS = 10
MAX_AGE = 59       # hard filter: released at most this many days ago
MAX_VISITS = 25000


# ------------------------------------------------------------- features
def _median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _theil_sen(xs):
    """Median pairwise slope of the series xs (per step)."""
    n = len(xs)
    if n < 2:
        return 0.0
    slopes = []
    for i in range(n - 1):
        xi = xs[i]
        for j in range(i + 1, n):
            slopes.append((xs[j] - xi) / (j - i))
    return _median(slopes)


def _mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def _std(vals):
    if len(vals) < 2:
        return 0.0
    mu = _mean(vals)
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))


def game_features(g):
    """The 14 features for one game record, as a list of floats."""
    d = [float(v) for v in g["daily_visits"]]
    n = len(d)
    visits = float(g["visits"])
    favorites = float(g["favorites"])
    session = float(g["avg_session_min"])
    age = float(g["days_since_release"])

    x = [math.log1p(v) for v in d]
    w = min(7, n)
    recent_raw = _median(d[-3:]) if n >= 3 else _median(d)
    recent_level = math.log1p(recent_raw)

    slope_full = _theil_sen(x)
    slope_late = _theil_sen(x[-w:])
    slope_early = _theil_sen(x[:w])

    diffs = [x[i + 1] - x[i] for i in range(n - 1)]
    dod_spread = _std(diffs)

    med_d = _median(d)
    spike_ratio = math.log((max(d) + 1.0) / (med_d + 1.0)) if d else 0.0
    fav_share = favorites / max(visits, 1.0)

    # 30-day projection: recent level carried forward with the late
    # slope (clipped), evaluated at the window midpoint, vs the 100k line.
    s = max(-0.05, min(0.30, slope_late))
    proj_total = visits + recent_raw * 30.0 * math.exp(s * 15.0)
    proj_margin = math.log(max(proj_total, 1.0) / 100000.0)

    # Second projection: day-by-day integral under the full-window slope.
    sf = max(-0.05, min(0.30, slope_full))
    proj_full_total = visits + recent_raw * sum(
        math.exp(sf * t) for t in range(1, 31)
    )
    proj_margin_full = math.log(max(proj_full_total, 1.0) / 100000.0)

    log_visits = math.log1p(visits)
    log_age = math.log(max(age, 1.0))
    total_d = sum(d)
    recent_share = (sum(d[-3:]) / total_d) if total_d > 0 else 0.0
    growth_ratio = math.log((_mean(d[-3:]) + 1.0) / (_mean(d[:3]) + 1.0))

    return [
        recent_level,
        slope_full,
        slope_late,
        slope_early,
        dod_spread,
        spike_ratio,
        fav_share,
        session,
        proj_margin,
        log_visits,
        log_age,
        recent_share,
        growth_ratio,
        proj_margin_full,
    ]


def snapshot_drift(games):
    """Platform drift: Theil-Sen slope of log1p of the per-day totals."""
    if not games:
        return 0.0
    n = len(games[0]["daily_visits"])
    totals = [0.0] * n
    for g in games:
        dv = g["daily_visits"]
        for i in range(n):
            totals[i] += dv[i]
    return _theil_sen([math.log1p(t) for t in totals])


# -------------------------------------------------------------- scoring
def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def breakout_prob(feats):
    """Mean breakout probability over the ensemble's logistic fits."""
    total = 0.0
    for w, b in MODELS:
        z = b
        for wi, fi, mi, si in zip(w, feats, MU, SD):
            z += wi * (fi - mi) / si
        total += _sigmoid(z)
    return total / len(MODELS)


def rank_games(snapshot):
    games = snapshot["games"]
    if snapshot_drift(games) < DRIFT_MIN:
        return []
    scored = []
    for g in games:
        if g["visits"] >= MAX_VISITS or g["days_since_release"] > MAX_AGE:
            continue
        p = breakout_prob(game_features(g))
        if p >= THRESHOLD:
            scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:MAX_PICKS]]


# ------------------------------------------------------------------ i/o
def solve(text):
    snapshot = json.loads(text)
    return json.dumps({"ranked": rank_games(snapshot)})


def main(argv):
    args = argv[1:]
    if len(args) >= 2:
        with open(args[0], "r", encoding="utf-8") as fh:
            text = fh.read()
        with open(args[1], "w", encoding="utf-8") as fh:
            fh.write(solve(text) + "\n")
        return 0
    if len(args) == 1 and args[0] != "-":
        with open(args[0], "r", encoding="utf-8") as fh:
            sys.stdout.write(solve(fh.read()) + "\n")
        return 0
    inputs = sorted(glob.glob("/input/*.in"))
    if inputs:
        for path in inputs:
            with open(path, "r", encoding="utf-8") as fh:
                answer = solve(fh.read())
            os.makedirs("/output", exist_ok=True)
            base = os.path.basename(path)
            out_path = os.path.join("/output", base[:-3] + ".out")
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(answer + "\n")
        return 0
    sys.stdout.write(solve(sys.stdin.read()) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
