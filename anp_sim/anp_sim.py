#!/usr/bin/env python3
"""ANP v8.1 — preliminary synthetic study.

Implements a minimal version of the P8 detector (statistic vector: exploration-
entropy gradient, weighted reach gain, KL divergence from template; spike + CUSUM)
and evaluates lead time, ablation, and false-forecast rate on synthetic scenarios.

Scenarios (30 replicates each, seeded):
  epidemic   : broad exploration -> impact on explored subset
  surgical   : 3 high-value targets, sparse in time
  slow_low   : epidemic shape at ~1/5 rate (sub-spike per window)
  patch_storm: benign attributed storm; residual = attribution noise (FP test)

Ablation: entropy-only detector vs full vector, on surgical scenarios.
Output: results JSON + two PNG figures.
"""

import json, math, random
from collections import Counter

random.seed(20260610)

N_CTX = 150
N_REP = 30
WINDOW_LIMIT = 200          # windows per run
K_SPIKE = 3.0               # mu + k*sigma
CUSUM_KAPPA_FRAC = 0.5      # kappa = mu + 0.5*sigma (slack over baseline mean)
CUSUM_H_SIGMA = 6.0         # decision interval h = 6*sigma

# ---------------------------------------------------------------- environment
def make_env(rng):
    # context weights: lognormal body + 5 high-value contexts
    w = [rng.lognormvariate(0.0, 1.0) for _ in range(N_CTX)]
    hv = rng.sample(range(N_CTX), 5)
    for i in hv:
        w[i] *= 20.0
    total = sum(w)
    w = [x / total * N_CTX for x in w]   # normalize to mean 1
    # automation template: fixed contact distribution over 30 contexts
    tmpl_ctx = rng.sample(range(N_CTX), 30)
    tmpl_p = [rng.random() + 0.2 for _ in tmpl_ctx]
    s = sum(tmpl_p)
    tmpl = {c: p / s for c, p in zip(tmpl_ctx, tmpl_p)}
    return w, hv, tmpl

def entropy(counts):
    tot = sum(counts.values())
    if tot == 0:
        return 0.0
    h = 0.0
    for n in counts.values():
        p = n / tot
        h -= p * math.log2(p)
    return h

MIN_SUPPORT = 8   # minimum events in window before divergence/entropy stats are trusted
ALPHA = 0.5       # Dirichlet smoothing

def kl_vs_template(counts, tmpl):
    tot = sum(counts.values())
    if tot < MIN_SUPPORT:
        return 0.0          # insufficient support: divergence not evaluable
    eps = 1e-4
    keys = set(counts) | set(tmpl)
    d = 0.0
    denom = tot + ALPHA * len(keys)
    for c in keys:
        p = (counts.get(c, 0) + ALPHA) / denom
        q = tmpl.get(c, eps)
        d += p * math.log2(p / q)
    return max(d, 0.0)

# ------------------------------------------------------------------ baseline
def baseline_window(rng, tmpl, w):
    """One window of *residual* baseline activity: attribution leakage noise.

    Realistic baselines must exercise all detector regimes:
      - ordinary windows: 0-4 leaked events
      - change-window leakage (~12%): 2-8 template-shaped events (volume regime)
      - deployment leakage (~10%): small genuine reach gain (declared automation
        creates footholds; some slip attribution)
    Without these, sigma collapses to ~0 and any nonzero value spikes -- the
    calibration-degeneracy failure mode documented in the paper.
    """
    counts = Counter()
    ctxs = list(tmpl.keys())
    probs = list(tmpl.values())
    n_ev = rng.randint(0, 4)
    if rng.random() < 0.12:                       # change-window leakage
        n_ev += rng.randint(2, 8)
    for _ in range(n_ev):
        if rng.random() < 0.85:
            counts[rng.choices(ctxs, probs)[0]] += 1
        else:
            counts[rng.randrange(N_CTX)] += 1     # stray human op
    reach_gain = 0.0
    if rng.random() < 0.10:                       # deployment leakage
        for _ in range(rng.randint(1, 3)):
            c = rng.choices(ctxs, probs)[0]
            reach_gain += w[c] * 0.5
            counts[c] += 1
    return counts, reach_gain

def stat_vector(counts, reach_gain, tmpl, prev_h):
    """Single source of truth for the statistic computation (calibration == detection)."""
    h = entropy(counts)
    tot = sum(counts.values())
    return {"dH": (h - prev_h) if tot >= 5 else 0.0,
            "dW": reach_gain,
            "D": kl_vs_template(counts, tmpl)}, h

def calibrate_pooled(rng, tmpl, w, pool, n_pool=120):
    prev_h = 0.0
    stats = {"dH": [], "dW": [], "D": []}
    for _ in range(n_pool):
        counts, rg = Counter(), 0.0
        for _ in range(pool):
            c, g = baseline_window(rng, tmpl, w)
            counts.update(c)
            rg += g
        x, prev_h = stat_vector(counts, rg, tmpl, prev_h)
        for k in stats:
            stats[k].append(x[k])
    out = {}
    for k, v in stats.items():
        mu = sum(v) / len(v)
        var = sum((xx - mu) ** 2 for xx in v) / len(v)
        sv = sorted(v)
        out[k] = {"mu": mu, "sigma": math.sqrt(var) + 1e-9,
                  "q90": sv[int(0.9 * len(sv))], "max": sv[-1],
                  "spike_thr": max(mu + K_SPIKE * (math.sqrt(var) + 1e-9), sv[-1] * 1.25, 1e-6)}
    return out

def calibrate(rng, tmpl, w, n_win=600):
    prev_h = 0.0
    stats = {"dH": [], "dW": [], "D": []}
    for _ in range(n_win):
        counts, rg = baseline_window(rng, tmpl, w)
        x, prev_h = stat_vector(counts, rg, tmpl, prev_h)
        for k in stats:
            stats[k].append(x[k])
    out = {}
    for k, v in stats.items():
        mu = sum(v) / len(v)
        var = sum((xx - mu) ** 2 for xx in v) / len(v)
        sv = sorted(v)
        q90 = sv[int(0.90 * len(sv))]
        vmax = sv[-1]
        # heavy-tail-safe spike threshold: above both the k-sigma bound and the
        # worst baseline value observed (quantile substitution per paper sec 5.4)
        spike_thr = max(mu + K_SPIKE * (math.sqrt(var) + 1e-9), vmax * 1.25, 1e-6)
        out[k] = {"mu": mu, "sigma": math.sqrt(var) + 1e-9,
                  "q90": q90, "max": vmax, "spike_thr": spike_thr}
    return out

# ------------------------------------------------------------------ detector
SCALES = [20, 60]   # multi-scale pooling (slow-shift detection pyramid)

class Detector:
    def __init__(self, cal, cal_scales, mode="full"):
        self.cal = cal
        self.cal_scales = cal_scales              # {pool_size: calibration}
        self.mode = mode
        self.cusum = {k: 0.0 for k in cal}
        self.prev_h = 0.0
        self.fired = None
        self.bufs = {p: [Counter(), 0.0, 0, 0.0] for p in SCALES}  # counts, rg, n, prev_h

    def step(self, t, counts, reach_gain, tmpl):
        x, self.prev_h = stat_vector(counts, reach_gain, tmpl, self.prev_h)
        keys = ["dH"] if self.mode == "entropy_only" else ["dH", "dW", "D"]
        for k in keys:
            c = self.cal[k]
            if x[k] > c["spike_thr"]:
                self.fired = self.fired or (t, k, "spike")
            kappa = c["max"]          # strictly conservative CUSUM
            self.cusum[k] = max(0.0, self.cusum[k] + (x[k] - kappa))
            if self.cusum[k] > 2.0 * max(c["max"], c["sigma"]):
                self.fired = self.fired or (t, k, "cusum")
        # multi-scale pooled detection
        for p in SCALES:
            buf = self.bufs[p]
            buf[0].update(counts)
            buf[1] += reach_gain
            buf[2] += 1
            if buf[2] >= p:
                x2, buf[3] = stat_vector(buf[0], buf[1], tmpl, buf[3])
                for k in keys:
                    c2 = self.cal_scales[p][k]
                    if x2[k] > c2["spike_thr"]:
                        self.fired = self.fired or (t, k, f"pooled{p}")
                buf[0], buf[1], buf[2] = Counter(), 0.0, 0
        return self.fired

# ------------------------------------------------------------------ scenarios
def run_scenario(rng, scen, mode="full"):
    w, hv, tmpl = make_env(rng)
    cal = calibrate(rng, tmpl, w)
    cal_scales = {p: calibrate_pooled(rng, tmpl, w, p) for p in SCALES}
    det = Detector(cal, cal_scales, mode=mode)
    explored, compromised = set(), set()
    p_onset, s_onset = 10, None
    frontier = [rng.randrange(N_CTX)]

    for t in range(WINDOW_LIMIT):
        counts, rg = baseline_window(rng, tmpl, w)   # residual baseline noise
        if scen.startswith("patch_storm"):
            # benign storm windows 10-40. Attribution quality is the variable:
            #  good: leakage stays at calibration rate (storm fully attributed)
            #  bad:  sustained 2-6 leaked events/window (attribution degraded)
            if 10 <= t <= 40 and scen.endswith("bad"):
                for _ in range(rng.randint(2, 6)):
                    ctxs, probs = list(tmpl.keys()), list(tmpl.values())
                    counts[rng.choices(ctxs, probs)[0]] += 1
        else:
            active = t >= p_onset
            rate = {"epidemic": 1.0, "surgical": 1.0, "slow_low": 0.2}[scen]
            if active and s_onset is None and rng.random() < rate:
                if scen == "surgical":
                    # probe-then-take one high-value target at a time
                    tgt = hv[len(compromised) % 5]
                    counts[tgt] += rng.randint(1, 2)
                    explored.add(tgt)
                    if rng.random() < 0.5:
                        if tgt not in compromised:
                            compromised.add(tgt)
                            rg += w[tgt]
                    if len(compromised) >= 3:
                        s_onset = t + 3
                else:
                    # epidemic/slow_low: branch from frontier
                    branch = 3 if scen == "epidemic" else 1
                    new = []
                    for _ in range(branch):
                        c = rng.randrange(N_CTX)
                        counts[c] += 1
                        explored.add(c)
                        if rng.random() < 0.4 and c not in compromised:
                            compromised.add(c)
                            rg += w[c]
                            new.append(c)
                    frontier.extend(new)
                    need = 12 if scen == "epidemic" else 8
                    if len(compromised) >= need:
                        s_onset = t + 2
        fired = det.step(t, counts, rg, tmpl)
        if scen.startswith("patch_storm") and fired:
            return {"fp": True, "t": fired[0]}
        if fired and s_onset is None and not scen.startswith("patch_storm"):
            # forecast before impact: simulate that impact would have come later;
            # estimate S-onset by continuing the schedule without containment
            pass
        if s_onset is not None and t > s_onset + 5:
            break

    if scen.startswith("patch_storm"):
        return {"fp": False}
    if det.fired is None:
        return {"detected": False}
    f_t, stat, dmode = det.fired
    # if S never onset within horizon, treat as undetected-impact (no lead measurable)
    if s_onset is None:
        return {"detected": True, "lead": None, "stat": stat, "mode": dmode}
    return {"detected": True, "lead": s_onset - f_t, "stat": stat, "mode": dmode,
            "forecast_before_impact": f_t < s_onset}

def main():
    rng = random.Random(42)
    results = {}
    for scen in ["epidemic", "surgical", "slow_low"]:
        runs = [run_scenario(random.Random(1000 + i), scen) for i in range(N_REP)]
        det = [r for r in runs if r.get("detected")]
        leads = [r["lead"] for r in det if r.get("lead") is not None]
        early = [r for r in det if r.get("forecast_before_impact")]
        results[scen] = {
            "n": N_REP,
            "detected": len(det),
            "forecast_before_impact": len(early),
            "lead_windows_mean": round(sum(leads) / len(leads), 2) if leads else None,
            "lead_windows_median": sorted(leads)[len(leads) // 2] if leads else None,
            "lead_min_max": [min(leads), max(leads)] if leads else None,
            "modes": dict(Counter(r["mode"] for r in det)),
            "stats_fired": dict(Counter(r["stat"] for r in det)),
        }
    # patch storm FP under two attribution-quality regimes
    for variant in ["patch_storm_good", "patch_storm_bad"]:
        storms = [run_scenario(random.Random(5000 + i), variant) for i in range(N_REP)]
        results[variant] = {"n": N_REP, "false_forecasts": sum(1 for s in storms if s["fp"])}
    # ablation on surgical: entropy-only
    abl = [run_scenario(random.Random(1000 + i), "surgical", mode="entropy_only")
           for i in range(N_REP)]
    results["ablation_surgical_entropy_only"] = {
        "n": N_REP, "detected": sum(1 for r in abl if r.get("detected"))}
    results["ablation_surgical_full_vector"] = {
        "n": N_REP, "detected": results["surgical"]["detected"]}

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))

    # figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        leads_by = {}
        for scen in ["epidemic", "surgical", "slow_low"]:
            runs = [run_scenario(random.Random(1000 + i), scen) for i in range(N_REP)]
            leads_by[scen] = [r["lead"] for r in runs
                              if r.get("detected") and r.get("lead") is not None]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.boxplot([leads_by["epidemic"], leads_by["surgical"], leads_by["slow_low"]],
                   labels=["epidemic", "surgical", "slow-and-low"])
        ax.axhline(0, color="red", lw=1, ls="--", label="impact onset (lead = 0)")
        ax.set_ylabel("lead time (windows before S-onset)")
        ax.set_title("P8 forecast lead time by scenario (synthetic, n=30 each)")
        ax.legend()
        fig.tight_layout()
        fig.savefig("fig_leadtime.png", dpi=150)

        fig2, ax2 = plt.subplots(figsize=(6, 3.5))
        cats = ["entropy-only", "full vector"]
        vals = [results["ablation_surgical_entropy_only"]["detected"] / N_REP * 100,
                results["ablation_surgical_full_vector"]["detected"] / N_REP * 100]
        ax2.bar(cats, vals)
        ax2.set_ylabel("surgical scenarios detected (%)")
        ax2.set_ylim(0, 105)
        ax2.set_title("Ablation: surgical detection, entropy-only vs full vector")
        for i, v in enumerate(vals):
            ax2.text(i, v + 2, f"{v:.0f}%", ha="center")
        fig2.tight_layout()
        fig2.savefig("fig_ablation.png", dpi=150)
        print("figures written")
    except ImportError:
        print("matplotlib unavailable; skipped figures")

if __name__ == "__main__":
    main()
