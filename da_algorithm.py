"""
Gale-Shapley Deferred Acceptance Algorithm
Mini-Project 2 — Algorithmic Game Theory, Spring 2026
"""

import numpy as np
import math
import matplotlib.pyplot as plt
from collections import deque


def gale_shapley(n, doctor_prefs, hospital_prefs):
    """
    Doctor-proposing Gale-Shapley DA algorithm.

    Args:
        n: number of doctors and hospitals
        doctor_prefs: doctor_prefs[d] = list of hospitals in d's preference order (0-indexed)
        hospital_prefs: hospital_prefs[h] = list of doctors in h's preference order (0-indexed)

    Returns:
        doctor_match: doctor_match[d] = hospital matched to doctor d
        hospital_match: hospital_match[h] = doctor matched to hospital h
        proposals: total number of proposals made
    """
    # Precompute hospital rankings for O(1) preference lookup
    hospital_rank = [[0] * n for _ in range(n)]
    for h in range(n):
        for rank, d in enumerate(hospital_prefs[h]):
            hospital_rank[h][d] = rank

    doctor_next = [0] * n       # index of next hospital d will propose to
    doctor_match = [-1] * n
    hospital_match = [-1] * n
    free_doctors = deque(range(n))
    proposals = 0

    while free_doctors:
        d = free_doctors.popleft()
        h = doctor_prefs[d][doctor_next[d]]
        doctor_next[d] += 1
        proposals += 1

        if hospital_match[h] == -1:
            hospital_match[h] = d
            doctor_match[d] = h
        else:
            current = hospital_match[h]
            if hospital_rank[h][d] < hospital_rank[h][current]:
                # Hospital prefers d over its current match
                hospital_match[h] = d
                doctor_match[d] = h
                doctor_match[current] = -1
                free_doctors.append(current)
            else:
                free_doctors.append(d)

    return doctor_match, hospital_match, proposals


def compute_ranks(n, doctor_match, hospital_match, doctor_prefs, hospital_prefs):
    """
    Compute the rank each agent assigns to their matched partner.
    Rank 1 = top choice, rank n = last choice.
    """
    doctor_ranks = []
    for d in range(n):
        h = doctor_match[d]
        rank = doctor_prefs[d].index(h) + 1  # 1-indexed
        doctor_ranks.append(rank)

    hospital_ranks = []
    for h in range(n):
        d = hospital_match[h]
        rank = hospital_prefs[h].index(d) + 1
        hospital_ranks.append(rank)

    return doctor_ranks, hospital_ranks


# ---------------------------------------------------------------------------
# Preference generation models
# ---------------------------------------------------------------------------

def uniform_random_prefs(n):
    """Each agent's preference list is a uniformly random permutation."""
    doctor_prefs = [list(np.random.permutation(n)) for _ in range(n)]
    hospital_prefs = [list(np.random.permutation(n)) for _ in range(n)]
    return doctor_prefs, hospital_prefs


def popularity_model_prefs(n, weights):
    """
    Popularity model: draw preferences proportional to popularity weights.

    weights: array of length n (the a_i values, assigned randomly to agents)
    """
    def draw_preference_list(n, weights_arr):
        weights_arr = np.array(weights_arr, dtype=float)
        pref = []
        remaining = list(range(n))
        w = weights_arr.copy()
        for _ in range(n):
            total = w[remaining].sum()
            probs = w[remaining] / total
            chosen_idx = np.random.choice(len(remaining), p=probs)
            chosen = remaining[chosen_idx]
            pref.append(chosen)
            remaining.pop(chosen_idx)
        return pref

    # Randomly assign the weights to agents
    doc_weights = np.random.permutation(weights)
    hosp_weights = np.random.permutation(weights)

    doctor_prefs = [draw_preference_list(n, hosp_weights) for _ in range(n)]
    hospital_prefs = [draw_preference_list(n, doc_weights) for _ in range(n)]
    return doctor_prefs, hospital_prefs


def public_private_model_prefs(n, lam):
    """
    Public + Private model with parameter lambda in [0,1].

    U(d,h) = lam * u_h + (1-lam) * u_{d,h}
    lambda=0 -> uniform random; lambda=1 -> identical preferences
    """
    # Public scores for hospitals (from doctor's perspective)
    u_hospitals_public = np.random.uniform(0, 1, n)
    # Public scores for doctors (from hospital's perspective)
    u_doctors_public = np.random.uniform(0, 1, n)

    # Private scores: u_dh[d][h] = doctor d's private score for hospital h
    u_dh = np.random.uniform(0, 1, (n, n))
    # Private scores: u_hd[h][d] = hospital h's private score for doctor d
    u_hd = np.random.uniform(0, 1, (n, n))

    doctor_prefs = []
    for d in range(n):
        utilities = lam * u_hospitals_public + (1 - lam) * u_dh[d]
        pref = list(np.argsort(-utilities))
        doctor_prefs.append(pref)

    hospital_prefs = []
    for h in range(n):
        utilities = lam * u_doctors_public + (1 - lam) * u_hd[h]
        pref = list(np.argsort(-utilities))
        hospital_prefs.append(pref)

    return doctor_prefs, hospital_prefs


def public_private_model_with_scores(n, lam):
    """Same as public_private_model_prefs but also returns the private score matrices."""
    u_hospitals_public = np.random.uniform(0, 1, n)
    u_doctors_public = np.random.uniform(0, 1, n)
    u_dh = np.random.uniform(0, 1, (n, n))   # u_dh[d][h]: doctor d's private score for h
    u_hd = np.random.uniform(0, 1, (n, n))   # u_hd[h][d]: hospital h's private score for d

    doctor_prefs = []
    for d in range(n):
        utilities = lam * u_hospitals_public + (1 - lam) * u_dh[d]
        doctor_prefs.append(list(np.argsort(-utilities)))

    hospital_prefs = []
    for h in range(n):
        utilities = lam * u_doctors_public + (1 - lam) * u_hd[h]
        hospital_prefs.append(list(np.argsort(-utilities)))

    return doctor_prefs, hospital_prefs, u_dh, u_hd


# ---------------------------------------------------------------------------
# Simulation runners
# ---------------------------------------------------------------------------

def run_simulation(n, pref_generator, num_runs=20, **kwargs):
    """Run DA multiple times and return averaged statistics."""
    all_proposals = []
    all_doc_ranks = []
    all_hosp_ranks = []

    for _ in range(num_runs):
        doctor_prefs, hospital_prefs = pref_generator(n, **kwargs)
        doc_match, hosp_match, proposals = gale_shapley(n, doctor_prefs, hospital_prefs)
        doc_ranks, hosp_ranks = compute_ranks(n, doc_match, hosp_match, doctor_prefs, hospital_prefs)
        all_proposals.append(proposals)
        all_doc_ranks.append(np.mean(doc_ranks))
        all_hosp_ranks.append(np.mean(hosp_ranks))

    return {
        "avg_proposals": np.mean(all_proposals),
        "std_proposals": np.std(all_proposals),
        "avg_doc_rank": np.mean(all_doc_ranks),
        "std_doc_rank": np.std(all_doc_ranks),
        "avg_hosp_rank": np.mean(all_hosp_ranks),
        "std_hosp_rank": np.std(all_hosp_ranks),
    }


def collect_rank_distribution(n, pref_generator, num_runs=100, **kwargs):
    """Collect raw rank data for histogram plots."""
    all_doc_ranks = []
    all_hosp_ranks = []
    for _ in range(num_runs):
        doctor_prefs, hospital_prefs = pref_generator(n, **kwargs)
        doc_match, hosp_match, proposals = gale_shapley(n, doctor_prefs, hospital_prefs)
        doc_ranks, hosp_ranks = compute_ranks(n, doc_match, hosp_match, doctor_prefs, hospital_prefs)
        all_doc_ranks.extend(doc_ranks)
        all_hosp_ranks.extend(hosp_ranks)
    return np.array(all_doc_ranks), np.array(all_hosp_ranks)


# ---------------------------------------------------------------------------
# Main simulation and plotting
# ---------------------------------------------------------------------------

def main():
    np.random.seed(42)

    # Values of n to test (well spread on log scale)
    n_values = [10, 30, 100, 300, 1000]
    num_runs = 20  # runs per n value for averaging

    print("=" * 60)
    print("PART 1: Uniform Random Preference Model")
    print("=" * 60)

    uniform_results = {}
    for n in n_values:
        print(f"  n={n} ...", end=" ", flush=True)
        res = run_simulation(n, uniform_random_prefs, num_runs=num_runs)
        uniform_results[n] = res
        print(f"proposals={res['avg_proposals']:.1f}, "
              f"doc_rank={res['avg_doc_rank']:.2f}, "
              f"hosp_rank={res['avg_hosp_rank']:.2f}")

    # -----------------------------------------------------------------------
    # Plot 1: Average proposals vs n (uniform)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Uniform Random Preferences — Doctor-Proposing DA", fontsize=13, fontweight='bold')

    ns = np.array(n_values)
    proposals = np.array([uniform_results[n]["avg_proposals"] for n in n_values])
    doc_ranks = np.array([uniform_results[n]["avg_doc_rank"] for n in n_values])
    hosp_ranks = np.array([uniform_results[n]["avg_hosp_rank"] for n in n_values])

    # --- Subplot 1: Proposals ---
    ax = axes[0]
    ax.errorbar(ns, proposals,
                yerr=[uniform_results[n]["std_proposals"] for n in n_values],
                marker='o', color='steelblue', capsize=4, label='Avg proposals')
    # Overlay n*log(n) reference
    ref = ns * np.log(ns)
    scale = proposals[-1] / ref[-1]
    ax.plot(ns, scale * ref, '--', color='orange', label=f'{scale:.2f}·n·ln(n)')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('n')
    ax.set_ylabel('Total proposals')
    ax.set_title('Avg proposals vs n')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Subplot 2: Doctor rank ---
    ax = axes[1]
    ax.errorbar(ns, doc_ranks,
                yerr=[uniform_results[n]["std_doc_rank"] for n in n_values],
                marker='s', color='green', capsize=4, label='Avg doctor rank')
    log_ns = np.log(ns)
    scale_d = doc_ranks[-1] / log_ns[-1]
    ax.plot(ns, scale_d * log_ns, '--', color='orange', label=f'{scale_d:.2f}·ln(n)')
    ax.set_xscale('log')
    ax.set_xlabel('n')
    ax.set_ylabel('Avg rank of matched hospital')
    ax.set_title("Doctor's avg partner rank vs n\n(expect ~ ln n)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Subplot 3: Hospital rank ---
    ax = axes[2]
    ax.errorbar(ns, hosp_ranks,
                yerr=[uniform_results[n]["std_hosp_rank"] for n in n_values],
                marker='^', color='red', capsize=4, label='Avg hospital rank')
    nlogn = ns / np.log(ns)
    scale_h = hosp_ranks[-1] / nlogn[-1]
    ax.plot(ns, scale_h * nlogn, '--', color='orange', label=f'{scale_h:.2f}·n/ln(n)')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('n')
    ax.set_ylabel('Avg rank of matched doctor')
    ax.set_title("Hospital's avg partner rank vs n\n(expect ~ n/ln n)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('/Users/siddharthraj/Documents/my-projects/gt-ps2/uniform_model.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n  Saved: uniform_model.png")

    # -----------------------------------------------------------------------
    # Plot 2: Rank distributions (optional, for n=200)
    # -----------------------------------------------------------------------
    print("\n  Collecting rank distributions (n=200, 100 runs)...")
    doc_r_dist, hosp_r_dist = collect_rank_distribution(200, uniform_random_prefs, num_runs=100)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Rank Distribution (Uniform, n=200, 100 runs)", fontsize=12, fontweight='bold')

    # Convert to percentile rank
    doc_pct = doc_r_dist / 200 * 100
    hosp_pct = hosp_r_dist / 200 * 100

    axes[0].hist(doc_pct, bins=40, color='steelblue', edgecolor='white', alpha=0.8)
    axes[0].set_xlabel('Rank percentile of matched hospital')
    axes[0].set_ylabel('Count')
    axes[0].set_title("Doctor's partner rank distribution")
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(hosp_pct, bins=40, color='firebrick', edgecolor='white', alpha=0.8)
    axes[1].set_xlabel('Rank percentile of matched doctor')
    axes[1].set_ylabel('Count')
    axes[1].set_title("Hospital's partner rank distribution")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('/Users/siddharthraj/Documents/my-projects/gt-ps2/uniform_rank_dist.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: uniform_rank_dist.png")

    # -----------------------------------------------------------------------
    # PART 2: Public + Private Model (E grade)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PART 2: Public + Private Model")
    print("=" * 60)

    lambda_values = [0.0, 0.2, 0.5, 0.8, 1.0]
    # For scaling plots, use a subset of n_values
    n_values_ext = [10, 30, 100, 300, 1000]

    # --- 2a: Lambda sweep at fixed n ---
    print("\n  Lambda sweep at fixed n=100 ...")
    n_fixed = 100
    lam_results = {}
    for lam in lambda_values:
        print(f"    lambda={lam:.1f} ...", end=" ", flush=True)
        res = run_simulation(n_fixed, public_private_model_prefs, num_runs=num_runs, lam=lam)
        lam_results[lam] = res
        print(f"proposals={res['avg_proposals']:.1f}, "
              f"doc_rank={res['avg_doc_rank']:.2f}, "
              f"hosp_rank={res['avg_hosp_rank']:.2f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Public+Private Model — Lambda Sweep (n={n_fixed}, {num_runs} runs each)",
                 fontsize=12, fontweight='bold')

    lams = np.array(lambda_values)
    ax = axes[0]
    ax.plot(lams, [lam_results[l]["avg_proposals"] for l in lambda_values],
            marker='o', color='steelblue')
    ax.set_xlabel('λ')
    ax.set_ylabel('Avg proposals')
    ax.set_title('Avg proposals vs λ')
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(lams, [lam_results[l]["avg_doc_rank"] for l in lambda_values],
            marker='s', color='green')
    ax.set_xlabel('λ')
    ax.set_ylabel('Avg doctor rank')
    ax.set_title("Doctor's avg partner rank vs λ")
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(lams, [lam_results[l]["avg_hosp_rank"] for l in lambda_values],
            marker='^', color='red')
    ax.set_xlabel('λ')
    ax.set_ylabel('Avg hospital rank')
    ax.set_title("Hospital's avg partner rank vs λ")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('/Users/siddharthraj/Documents/my-projects/gt-ps2/public_private_lambda_sweep.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print("\n  Saved: public_private_lambda_sweep.png")

    # --- 2b: Scaling with n for key lambda values ---
    print("\n  Scaling with n for lambda = 0.0, 0.5, 1.0 ...")
    key_lambdas = [0.0, 0.5, 1.0]
    pp_results = {lam: {} for lam in key_lambdas}

    for lam in key_lambdas:
        for n in n_values_ext:
            print(f"    lambda={lam}, n={n} ...", end=" ", flush=True)
            res = run_simulation(n, public_private_model_prefs, num_runs=num_runs, lam=lam)
            pp_results[lam][n] = res
            print(f"doc_rank={res['avg_doc_rank']:.2f}, hosp_rank={res['avg_hosp_rank']:.2f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Public+Private Model — Scaling with n", fontsize=12, fontweight='bold')

    colors = {0.0: 'steelblue', 0.5: 'orange', 1.0: 'red'}
    labels = {0.0: 'λ=0 (uniform)', 0.5: 'λ=0.5', 1.0: 'λ=1 (identical)'}

    for lam in key_lambdas:
        props = [pp_results[lam][n]["avg_proposals"] for n in n_values_ext]
        d_ranks = [pp_results[lam][n]["avg_doc_rank"] for n in n_values_ext]
        h_ranks = [pp_results[lam][n]["avg_hosp_rank"] for n in n_values_ext]

        axes[0].plot(ns, props, marker='o', color=colors[lam], label=labels[lam])
        axes[1].plot(ns, d_ranks, marker='s', color=colors[lam], label=labels[lam])
        axes[2].plot(ns, h_ranks, marker='^', color=colors[lam], label=labels[lam])

    for i, (ax, title, ylabel) in enumerate(zip(axes,
            ['Avg proposals vs n', "Doctor's avg rank vs n", "Hospital's avg rank vs n"],
            ['Total proposals', 'Avg doctor rank', 'Avg hospital rank'])):
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('n')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('/Users/siddharthraj/Documents/my-projects/gt-ps2/public_private_scaling.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print("\n  Saved: public_private_scaling.png")

    # --- 2c: Direct comparison uniform vs public_private at n=200 ---
    print("\n  Rank distributions: uniform vs public+private (n=200) ...")
    n_cmp = 200
    runs_cmp = 100

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle(f"Rank Distribution Comparison (n={n_cmp}, {runs_cmp} runs)",
                 fontsize=13, fontweight='bold')

    lam_plot = [0.0, 0.5, 1.0]
    lam_titles = ['λ=0 (uniform)', 'λ=0.5', 'λ=1 (identical pref)']

    for col, (lam, ltitle) in enumerate(zip(lam_plot, lam_titles)):
        print(f"    Collecting for lambda={lam} ...", flush=True)
        doc_r, hosp_r = collect_rank_distribution(
            n_cmp, public_private_model_prefs, num_runs=runs_cmp, lam=lam)

        axes[0, col].hist(doc_r / n_cmp * 100, bins=40, color='steelblue',
                          edgecolor='white', alpha=0.8)
        axes[0, col].set_xlabel('Rank percentile')
        axes[0, col].set_ylabel('Count')
        axes[0, col].set_title(f"Doctor rank dist\n{ltitle}")
        axes[0, col].grid(True, alpha=0.3)

        axes[1, col].hist(hosp_r / n_cmp * 100, bins=40, color='firebrick',
                          edgecolor='white', alpha=0.8)
        axes[1, col].set_xlabel('Rank percentile')
        axes[1, col].set_ylabel('Count')
        axes[1, col].set_title(f"Hospital rank dist\n{ltitle}")
        axes[1, col].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('/Users/siddharthraj/Documents/my-projects/gt-ps2/public_private_rank_dist.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: public_private_rank_dist.png")

    # -----------------------------------------------------------------------
    # PART 3: Private score social welfare analysis (optional, lambda=0.5)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PART 3: Private Score Social Welfare (lambda=0.5)")
    print("=" * 60)

    from scipy.optimize import linear_sum_assignment

    lam_sw = 0.5
    n_values_sw = [20, 50, 100, 200, 500]
    runs_sw = 50

    da_doc_priv   = []   # avg private score doctors get under DA
    da_hosp_priv  = []   # avg private score hospitals get under DA
    opt_doc_priv  = []   # avg private score doctors get under optimal (max) assignment
    opt_hosp_priv = []
    rand_baseline = []   # expected = 0.5 always

    for n in n_values_sw:
        print(f"  n={n} ...", end=" ", flush=True)
        doc_scores, hosp_scores, opt_d, opt_h = [], [], [], []
        for _ in range(runs_sw):
            dp, hp, u_dh, u_hd = public_private_model_with_scores(n, lam_sw)
            dm, hm, _ = gale_shapley(n, dp, hp)

            # Private scores under DA
            doc_scores.append(np.mean([u_dh[d, dm[d]] for d in range(n)]))
            hosp_scores.append(np.mean([u_hd[h, hm[h]] for h in range(n)]))

            # Optimal assignment maximising total doctor private score
            row_d, col_d = linear_sum_assignment(-u_dh)
            opt_d.append(u_dh[row_d, col_d].mean())

            # Optimal assignment maximising total hospital private score
            row_h, col_h = linear_sum_assignment(-u_hd)
            opt_h.append(u_hd[row_h, col_h].mean())

        da_doc_priv.append(np.mean(doc_scores))
        da_hosp_priv.append(np.mean(hosp_scores))
        opt_doc_priv.append(np.mean(opt_d))
        opt_hosp_priv.append(np.mean(opt_h))
        rand_baseline.append(0.5)
        print(f"DA doc={da_doc_priv[-1]:.3f}, DA hosp={da_hosp_priv[-1]:.3f}, "
              f"Opt doc={opt_doc_priv[-1]:.3f}, Opt hosp={opt_hosp_priv[-1]:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(r"Private Score Social Welfare — Public+Private Model ($\lambda=0.5$)",
                 fontsize=12, fontweight='bold')

    ns_sw = n_values_sw
    for ax, da_vals, opt_vals, title, ylabel in zip(
            axes,
            [da_doc_priv, da_hosp_priv],
            [opt_doc_priv, opt_hosp_priv],
            ["Doctor private score of matched hospital",
             "Hospital private score of matched doctor"],
            ["Avg private score", "Avg private score"]):
        ax.plot(ns_sw, da_vals,  marker='o', color='steelblue', label='DA matching')
        ax.plot(ns_sw, opt_vals, marker='s', color='green',     label='Optimal matching')
        ax.axhline(0.5, color='red', linestyle='--', label='Random baseline (0.5)')
        ax.set_xlabel('n')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=9)
        ax.set_ylim(0.45, 1.02)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('/Users/siddharthraj/Documents/my-projects/gt-ps2/private_score_welfare.png',
                dpi=150, bbox_inches='tight')
    plt.close()
    print("\n  Saved: private_score_welfare.png")

    # -----------------------------------------------------------------------
    # Print summary table
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("SUMMARY — Uniform Model")
    print(f"{'n':>6}  {'proposals':>12}  {'doc_rank':>10}  {'ln(n)':>8}  {'hosp_rank':>10}  {'n/ln(n)':>10}")
    for n in n_values:
        r = uniform_results[n]
        print(f"{n:>6}  {r['avg_proposals']:>12.1f}  {r['avg_doc_rank']:>10.3f}  "
              f"{math.log(n):>8.3f}  {r['avg_hosp_rank']:>10.3f}  {n/math.log(n):>10.3f}")

    print("\nAll plots saved. Done.")


if __name__ == "__main__":
    main()
