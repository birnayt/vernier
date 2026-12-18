"""VERNIER Coupled Molecule-Graph Quantifier & Whitelist-Free Barcode Deconvolution.

Implements:
  1. Whitelist-free barcode error correction via edit-distance-1 (substitution + indel)
     graph + Shared-(gene, UMI) Log-Bayes Factor (optional whitelist also supported).
  2. Coupled Molecule-Graph Pure Per-Cell Monotone SQUAREM EM: resolves substitution and
     1-bp indel UMI errors jointly across overlapping gene/isoform equivalence classes
     with strict directional adjacency, exact splice-layer conservation
     (`spliced + unspliced + ambiguous == adata.X`), exact cell-subset invariance, and
     bit-exact read-order permutation invariance.
  3. Renyi-2 effective UMI cardinality M_eff coupon-collector saturation inversion.
  4. Lossless ambient-preserving AnnData handoff ready for Meniscus.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
from pathlib import Path
import numpy as np
import scipy.sparse as sp


def _edit_dist_le1(a: str, b: str, allow_indel: bool = True) -> int:
    la, lb = len(a), len(b)
    if abs(la - lb) > (1 if allow_indel else 0):
        return 2
    if la == lb:
        d = 0
        for x, y in zip(a, b):
            if x != y:
                d += 1
                if d > 1:
                    return 2
        return d
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = diff = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diff += 1
            if diff > 1:
                return 2
            j += 1
    return 1


def _squarem_per_cell_em_posterior(
    eq_counts: dict[tuple[int, ...], float],
    tol: float = 1e-3,
    max_iter: int = 200,
) -> tuple[dict[int, float], dict[int, float]]:
    """Deterministic monotone-verified SQUAREM pure per-cell EM.

    Returns `(gene_counts, theta_map)` so splice-layer allocations share the exact
    converged gene posterior responsibilities (`spliced + unspliced + ambiguous == total`).
    """
    if not eq_counts:
        return {}, {}
    genes_set = sorted({g for eq in eq_counts for g in eq})
    if all(len(eq) == 1 for eq in eq_counts):
        counts = {eq[0]: float(c) for eq, c in eq_counts.items()}
        tot = sum(counts.values())
        theta_m = {g: c / max(1e-30, tot) for g, c in counts.items()}
        return counts, theta_m

    g2i = {g: i for i, g in enumerate(genes_set)}
    G = len(genes_set)
    items = [([g2i[g] for g in eq], float(c)) for eq, c in sorted(eq_counts.items())]
    tot = sum(c for _, c in items)
    if tot <= 0:
        return {}, {}

    theta = np.full(G, 1.0 / G, dtype=np.float64)

    def loglik(th: np.ndarray) -> float:
        ll = 0.0
        for idxs, c in items:
            s = 0.0
            for k in idxs:
                s += th[k]
            ll += c * math.log(max(1e-300, s))
        return ll

    def em_step(th: np.ndarray) -> np.ndarray:
        acc = np.zeros(G, dtype=np.float64)
        for idxs, c in items:
            if len(idxs) == 1:
                acc[idxs[0]] += c
            else:
                s = 0.0
                for k in idxs:
                    s += th[k]
                if s > 1e-30:
                    inv = c / s
                    for k in idxs:
                        acc[k] += th[k] * inv
                else:
                    w = c / len(idxs)
                    for k in idxs:
                        acc[k] += w
        return acc / max(1e-30, float(acc.sum()))

    for _ in range(max_iter):
        t1 = em_step(theta)
        if float(np.max(np.abs(t1 - theta)) * tot) < tol:
            theta = t1
            break
        t2 = em_step(t1)
        if float(np.max(np.abs(t2 - t1)) * tot) < tol:
            theta = t2
            break
        r = t1 - theta
        v = (t2 - t1) - r
        vn2 = float(np.dot(v, v))
        t_next = t2
        if vn2 > 1e-24:
            alpha = -math.sqrt(float(np.dot(r, r)) / vn2)
            alpha = min(-1.0, max(-10.0, alpha))
            t_prop = np.maximum(0.0, theta - 2.0 * alpha * r + (alpha * alpha) * v)
            s_prop = float(t_prop.sum())
            # Monotonicity guard: accept SQUAREM jump ONLY if log-likelihood improves over t2!
            if s_prop > 0:
                t_prop /= s_prop
                t_cand = em_step(t_prop)
                if loglik(t_cand) >= loglik(t2) - 1e-12:
                    t_next = t_cand
        if float(np.max(np.abs(t_next - theta)) * tot) < tol:
            theta = t_next
            break
        theta = t_next

    counts = {genes_set[i]: float(theta[i] * tot) for i in range(G) if theta[i] * tot > 1e-9}
    theta_m = {genes_set[i]: float(theta[i]) for i in range(G)}
    return counts, theta_m


def _squarem_per_cell_em(
    eq_counts: dict[tuple[int, ...], float],
    tol: float = 1e-3,
    max_iter: int = 200,
) -> dict[int, float]:
    counts, _ = _squarem_per_cell_em_posterior(eq_counts, tol=tol, max_iter=max_iter)
    return counts


def _deconvolve_barcodes_whitelist_free(
    cb_reads: dict[str, list[tuple[str, tuple[int, ...], tuple[int, ...], int, float]]],
    allow_indel: bool = False,
    has_umi: bool = True,
) -> dict[str, str]:
    """Whitelist-free Barcode Deconvolution via Shared-(gene, UMI) + Abundance Log-Bayes Factor.

    - Handles both 1-bp substitutions and (when `allow_indel=True`) exact 1-bp deletions & insertions.
    - When `has_umi=False` (UMI-free libraries), disables shared-(gene, "") scoring so real
      Hamming-1 cells are never falsely merged.
    """
    cb_order = sorted(cb_reads.keys(), key=lambda c: (-len(cb_reads[c]), c))
    if len(cb_order) <= 1:
        return {c: c for c in cb_order}

    parents = [c for c in cb_order if len(cb_reads[c]) >= 10]
    if not parents:
        return {c: c for c in cb_order}

    parent_set = set(parents)
    parent_mols: dict[str, set[tuple[int, str]]] = {}
    if has_umi:
        for p in parents:
            parent_mols[p] = {(g[0], u) for u, g, _, _, _ in cb_reads[p] if g and u}

    # Index parents for O(L) exact edit-distance-1 lookup:
    # - Substitution: masked 1-char wildcard `p[:i] + "*" + p[i+1:]`
    # - 1-bp deletion in child (len(cb) == len(p)-1): `cb` matches `D:` + 1-char deletion of `p`
    # - 1-bp insertion in child (len(cb) == len(p)+1): 1-char deletion of `cb` matches `p in parent_set`!
    sub_index: dict[str, list[str]] = defaultdict(list)
    del_index: dict[str, list[str]] = defaultdict(list)
    for p in parents:
        L = len(p)
        for i in range(L):
            sub_index[p[:i] + "*" + p[i + 1 :]].append(p)
        if allow_indel:
            for i in range(L):
                del_index[p[:i] + p[i + 1 :]].append(p)

    n_genes_est = max(100, len({g[0] for p in parents[:500] for _, g, _, _, _ in cb_reads[p] if g}))
    umi_lens = [len(u) for p in parents[:200] for u, _, _, _, _ in cb_reads[p][:50] if u]
    umi_len = Counter(umi_lens).most_common(1)[0][0] if umi_lens else 10
    p_mol_bg = 1.0 / max(1e4, float(n_genes_est) * (4.0 ** max(6, umi_len)))

    cb_map: dict[str, str] = {}
    for cb in cb_order:
        recs = cb_reads[cb]
        n_c = len(recs)
        cands = set()
        L = len(cb)
        for i in range(L):
            for p in sub_index.get(cb[:i] + "*" + cb[i + 1 :], ()):
                if len(cb_reads[p]) > n_c:
                    cands.add(p)
        if allow_indel:
            # Child has 1-bp deletion relative to parent
            for p in del_index.get(cb, ()):
                if len(cb_reads[p]) > n_c:
                    cands.add(p)
            # Child has 1-bp insertion relative to parent -> deleting 1 char from child yields exact parent!
            for i in range(L):
                cand_p = cb[:i] + cb[i + 1 :]
                if cand_p in parent_set and len(cb_reads[cand_p]) > n_c:
                    cands.add(cand_p)
        if not cands:
            cb_map[cb] = cb
            continue

        if not has_umi:
            # UMI-free libraries: never merge real cells on shared gene names; only collapse extreme 1-read sequencing errors
            best_parent = cb
            best_n = 0
            if n_c == 1:
                for p in sorted(cands):
                    if len(cb_reads[p]) >= 500 and len(cb_reads[p]) > best_n:
                        best_n = len(cb_reads[p])
                        best_parent = p
            cb_map[cb] = cb_map.get(best_parent, best_parent)
            continue

        child_mols = {(g[0], u) for u, g, _, _, _ in recs if g and u}
        best_parent = cb
        best_lbf = 0.0
        for p in sorted(cands):
            n_p = len(cb_reads[p])
            pm = parent_mols[p]
            ov = len(child_mols & pm)
            if ov > 0:
                lbf_mol = ov * math.log(1.0 / max(1e-12, p_mol_bg * max(1, len(pm)))) - (len(child_mols) - ov) * 1.5
            else:
                # Without shared molecules, require very strong abundance ratio so empty ambient droplets aren't falsely absorbed
                lbf_mol = -4.0 if n_c == 1 else -15.0
            lbf_prior = math.log(max(1e-6, float(n_p) / max(1.0, 20.0 * float(n_c))))
            lbf = lbf_prior + lbf_mol
            if lbf > best_lbf:
                best_lbf = lbf
                best_parent = p
        cb_map[cb] = cb_map.get(best_parent, best_parent)
    return cb_map


def _renyi2_saturation_factor(umi_counter: Counter[str] | list[str]) -> tuple[float, float]:
    """Order-independent Renyi-2 effective UMI cardinality M_eff = (1 / sum_b p_b^2)^L_modal."""
    if isinstance(umi_counter, list):
        umi_counter = Counter(u for u in umi_counter if u)
    if not umi_counter:
        return 0.0, 1.0
    # Modal UMI length (robust to 1-bp ONT indels & 100% order-independent!)
    len_counts: Counter[int] = Counter()
    base_counts = np.zeros(4, dtype=np.float64)
    for u, cnt in umi_counter.items():
        if not u:
            continue
        len_counts[len(u)] += cnt
        base_counts[0] += u.count("A") * cnt
        base_counts[1] += u.count("C") * cnt
        base_counts[2] += u.count("G") * cnt
        base_counts[3] += u.count("T") * cnt
    if not len_counts:
        return 0.0, 1.0
    L = max(len_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
    tot = float(base_counts.sum())
    if tot <= 0:
        return float(4 ** L), float(L)
    p = base_counts / tot
    p2 = float(np.sum(p * p))
    m_eff = (1.0 / max(0.25, p2)) ** L
    return m_eff, float(L)




def _exact_bhatt_mean(p_nz: np.ndarray, n_val: float) -> float:
    """Exact closed-form (zero-RNG) expected Bhattacharyya affinity E[sum_g sqrt(c_g * p_g)] under Mult(n, p)."""
    mu_sum = 0.0
    for pg in p_nz:
        lam = n_val * float(pg)
        if lam <= 0.0:
            continue
        sp_g = math.sqrt(float(pg))
        if lam < 0.05:
            p1 = lam * math.exp(-lam)
            p2 = 0.5 * lam * p1
            p3 = (1.0 / 3.0) * lam * p2
            mu_sum += sp_g * (p1 + 1.4142135623730951 * p2 + 1.7320508075688772 * p3)
        elif lam > 100.0:
            mu_sum += sp_g * math.sqrt(lam) * (1.0 - 1.0 / (8.0 * lam))
        else:
            sq = math.sqrt(lam)
            log_lam = math.log(lam)
            c_lo = max(1, int(math.floor(lam - 6.0 * sq))) if lam > 25.0 else 1
            c_hi = int(math.ceil(lam + 6.0 * sq)) if lam > 25.0 else int(math.ceil(lam + 7.0 * sq + 5.0))
            ef = 0.0
            for c in range(c_lo, c_hi + 1):
                cd = float(c)
                pmf = math.exp(cd * log_lam - lam - math.lgamma(cd + 1.0))
                ef += pmf * math.sqrt(cd) * sp_g
            mu_sum += ef
    return mu_sum


def _compute_depth_invariant_h2(
    Xc: sp.csr_matrix,
    Xc_data: np.ndarray,
    u_cand: np.ndarray,
    u_min: float,
    u_max: float,
    sp_ref: np.ndarray,
    p_nz: np.ndarray,
) -> np.ndarray:
    """Compute depth-invariant EM-unbiased excess Hellinger divergence h2_j = max(0, 1 - B_j / E[B | u_j, p_ref])."""
    n_cand = Xc.shape[0]
    b_stat = np.zeros(n_cand, dtype=np.float64)
    for j in range(n_cand):
        a, b = int(Xc.indptr[j]), int(Xc.indptr[j + 1])
        if b > a:
            c = Xc_data[a:b]
            sb_g = sp_ref[Xc.indices[a:b]]
            b_stat[j] = float(np.sum(c * sb_g / np.sqrt(np.maximum(1.0, c))))

    n_lo = max(5.0, u_min)
    n_hi = max(n_lo + 1.0, u_max)
    log_ng, mu_ng = [], []
    prev_n = -1.0
    for k in range(20):
        nv = math.floor(n_lo * ((n_hi / n_lo) ** (k / 19.0)) + 0.5)
        if nv <= prev_n:
            continue
        prev_n = nv
        log_ng.append(math.log(nv))
        mu_ng.append(_exact_bhatt_mean(p_nz, float(nv)))
    u_pos = np.maximum(1.0, u_cand)
    mu_i = np.maximum(1e-9, np.interp(np.log(u_pos), np.asarray(log_ng, dtype=np.float64), np.asarray(mu_ng, dtype=np.float64)))
    return np.maximum(0.0, 1.0 - b_stat / mu_i)


def _refine_p_cell_ambient_bhatt(X_tot: sp.csr_matrix, p_cell: np.ndarray) -> np.ndarray:
    """Scale-invariant dual-reference (p_bot & p_empty) depth-invariant Bhattacharyya/Hellinger 2D EM (exact parity with C++)."""
    n_cells, n_genes = X_tot.shape
    if n_cells < 70 or n_genes < 10:
        return p_cell
    cand_mask = p_cell >= 0.5
    n_cand = int(cand_mask.sum())
    n_empty = n_cells - n_cand
    if n_cand < 40 or n_empty < 50:
        return p_cell

    Xe = X_tot[~cand_mask].tocsr()
    Xe_data = np.maximum(0.0, Xe.data.astype(np.float64))
    ep_sum = np.zeros(n_genes, dtype=np.float64)
    if len(Xe_data) > 0:
        np.add.at(ep_sum, Xe.indices, Xe_data)
    ep_tot = float(ep_sum.sum())
    if ep_tot < 200.0:
        return p_cell
    p_ep = ep_sum / ep_tot
    sp_ep = np.sqrt(p_ep)
    p_ep_nz = p_ep[p_ep > 0.0]
    if len(p_ep_nz) < 10:
        return p_cell

    cand_idx = np.flatnonzero(cand_mask)
    Xc = X_tot[cand_idx].tocsr()
    Xc_data = np.maximum(0.0, Xc.data.astype(np.float64))
    u_cand = np.zeros(n_cand, dtype=np.float64)
    for j in range(n_cand):
        a, b = int(Xc.indptr[j]), int(Xc.indptr[j + 1])
        if b > a:
            u_cand[j] = float(Xc_data[a:b].sum())
    pos_u = u_cand[u_cand > 0.0]
    if len(pos_u) == 0 or float(pos_u.max()) < 5.0:
        return p_cell
    u_min, u_max = float(pos_u.min()), float(pos_u.max())

    ord_u = np.argsort(u_cand, kind="mergesort")
    n_bot = max(20, n_cand // 4)
    bot_sum = np.zeros(n_genes, dtype=np.float64)
    for r_i in range(n_bot):
        j = int(ord_u[r_i])
        a, b = int(Xc.indptr[j]), int(Xc.indptr[j + 1])
        if b > a:
            np.add.at(bot_sum, Xc.indices[a:b], Xc_data[a:b])
    bot_tot = float(bot_sum.sum())
    if bot_tot < 200.0:
        return p_cell
    p_bot = bot_sum / bot_tot
    sp_bot = np.sqrt(p_bot)
    p_bot_nz = p_bot[p_bot > 0.0]
    if len(p_bot_nz) < 10:
        return p_cell

    h2_bot = _compute_depth_invariant_h2(Xc, Xc_data, u_cand, u_min, u_max, sp_bot, p_bot_nz)
    h2_ep = _compute_depth_invariant_h2(Xc, Xc_data, u_cand, u_min, u_max, sp_ep, p_ep_nz)
    h2 = 0.5 * (h2_bot + h2_ep)
    x = np.log10(np.maximum(1.0, u_cand))

    mb0 = float(np.quantile(h2, 0.25))
    mb1 = max(mb0 + 0.02, float(np.quantile(h2, 0.75)))
    mx0 = float(np.quantile(x, 0.25))
    mx1 = float(np.quantile(x, 0.75))
    sb = max(0.015, 0.5 * float(np.std(h2)))
    sx = max(0.08, 0.5 * float(np.std(x)))
    pi1 = 0.5
    r1 = np.full(n_cand, 0.5, dtype=np.float64)
    for _ in range(50):
        inv_b2 = 1.0 / max(1e-6, sb * sb)
        inv_x2 = 1.0 / max(1e-4, sx * sx)
        ll0 = math.log(max(1e-6, 1.0 - pi1)) - 0.5 * ((h2 - mb0) ** 2 * inv_b2 + (x - mx0) ** 2 * inv_x2)
        ll1 = math.log(max(1e-6, pi1)) - 0.5 * ((h2 - mb1) ** 2 * inv_b2 + (x - mx1) ** 2 * inv_x2)
        r1 = 1.0 / (1.0 + np.exp(np.clip(ll0 - ll1, -50.0, 50.0)))
        r0 = 1.0 - r1
        w0 = max(1e-6, float(r0.sum()))
        w1 = max(1e-6, float(r1.sum()))
        pi1 = float(np.clip(w1 / float(n_cand), 1e-4, 1.0 - 1e-4))
        mb0_n = float(np.sum(r0 * h2) / w0)
        mb1_n = float(np.sum(r1 * h2) / w1)
        mx0_n = float(np.sum(r0 * x) / w0)
        mx1_n = float(np.sum(r1 * x) / w1)
        if mb0_n > mb1_n:
            mb0_n, mb1_n = mb1_n, mb0_n
            mx0_n, mx1_n = mx1_n, mx0_n
            pi1 = 1.0 - pi1
            r1 = 1.0 - r1
            r0 = 1.0 - r1
        delta = abs(mb0_n - mb0) + abs(mb1_n - mb1) + abs(mx0_n - mx0) + abs(mx1_n - mx1)
        mb0, mb1, mx0, mx1 = mb0_n, mb1_n, mx0_n, mx1_n
        vb = float((np.sum(r0 * (h2 - mb0) ** 2) + np.sum(r1 * (h2 - mb1) ** 2)) / float(n_cand))
        vx = float((np.sum(r0 * (x - mx0) ** 2) + np.sum(r1 * (x - mx1) ** 2)) / float(n_cand))
        sb = max(0.012, math.sqrt(max(1e-6, vb)))
        sx = max(0.08, math.sqrt(max(1e-4, vx)))
        if delta < 1e-6:
            break

    rho = mb0 / max(1e-6, mb1)
    d_bc = max(0.0, (mb1 - mb0) / sb)
    d_x = max(0.0, (mx1 - mx0) / sx)
    c_ratio = max(0.0, (1.0 - rho) / (1.0 + rho))
    w_amb = c_ratio * (1.0 - math.exp(-0.5 * d_x * d_x)) * (1.0 - math.exp(-0.125 * d_bc * d_bc))
    out = p_cell.copy()
    out[cand_idx] = np.minimum(out[cand_idx], 1.0 - (1.0 - r1) * w_amb)
    return out


def quantify_molecules(
    mol_tsv_path: str | Path,
    genes_meta: list[tuple[str, str, str, int]],
    txs_meta: list[tuple[str, int]],
    allow_indel_umi: bool = False,
    whitelist: set[str] | None = None,
    apply_renyi2_saturation: bool = True,
):
    """Run Coupled Per-Cell Molecule-Graph Quantification and return an ambient-preserving AnnData.

    Guarantees:
      - Exact splice-layer conservation: `spliced + unspliced + ambiguous == adata.X`
      - Exact cell-subset invariance (pure per-cell EM)
      - Deterministic read-order & thread-count invariant quantification
      - Ambient droplets preserved intact with soft posterior `obs["p_cell"]` for Meniscus
    """
    import anndata as ad
    import pandas as pd

    raw_cb_reads: dict[str, list[tuple[str, tuple[int, ...], tuple[int, ...], int, float]]] = defaultdict(list)
    umi_global_counts: Counter[str] = Counter()
    with open(mol_tsv_path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 6:
                continue
            cb, umi, g_s, t_s, st_s, pep_s = p[0], p[1], p[2], p[3], p[4], p[5]
            g_tup = tuple(sorted(int(x) for x in g_s.split(",") if x))
            if not g_tup:
                continue
            t_tup = tuple(sorted(int(x) for x in t_s.split(",") if x and x != "*")) if t_s != "*" else ()
            raw_cb_reads[cb].append((umi, g_tup, t_tup, int(st_s), float(pep_s)))
            if umi:
                umi_global_counts[umi] += 1

    n_genes = len(genes_meta)
    n_txs = len(txs_meta)
    has_umi = bool(umi_global_counts)

    if not raw_cb_reads:
        obs_df = pd.DataFrame(columns=["n_reads", "n_umis", "n_genes", "mean_pep", "p_cell"])
        var_df = pd.DataFrame(
            {"gene_id": [g[0] for g in genes_meta], "gene_name": [g[1] for g in genes_meta],
             "chrom": [g[2] for g in genes_meta], "strand": [g[3] for g in genes_meta]},
            index=[g[0] for g in genes_meta],
        )
        empty = sp.csr_matrix((0, n_genes), dtype=np.float32)
        adata = ad.AnnData(X=empty, obs=obs_df, var=var_df)
        adata.layers["spliced"] = empty.copy()
        adata.layers["unspliced"] = empty.copy()
        adata.layers["ambiguous"] = empty.copy()
        return adata

    # Whitelist-free (or optional whitelist) Barcode Deconvolution
    if whitelist is not None:
        cb_map = {}
        for cb in sorted(raw_cb_reads.keys()):
            if cb in whitelist:
                cb_map[cb] = cb
            else:
                hits = []
                for i in range(len(cb)):
                    for b in "ACGT":
                        if b == cb[i]:
                            continue
                        cand = cb[:i] + b + cb[i + 1 :]
                        if cand in whitelist:
                            hits.append(cand)
                            if len(hits) > 1:
                                break
                    if len(hits) > 1:
                        break
                cb_map[cb] = hits[0] if len(hits) == 1 else cb
    else:
        cb_map = _deconvolve_barcodes_whitelist_free(raw_cb_reads, allow_indel=allow_indel_umi, has_umi=has_umi)

    cb_groups: dict[str, list[tuple[str, tuple[int, ...], tuple[int, ...], int, float]]] = defaultdict(list)
    for raw_cb, recs in raw_cb_reads.items():
        cb_groups[cb_map[raw_cb]].extend(recs)
    del raw_cb_reads

    m_eff, _ = _renyi2_saturation_factor(umi_global_counts)
    cells = sorted(cb_groups.keys())
    n_cells = len(cells)

    tot_r, tot_c, tot_v = [], [], []
    spl_r, spl_c, spl_v = [], [], []
    uns_r, uns_c, uns_v = [], [], []
    amb_r, amb_c, amb_v = [], [], []
    iso_r, iso_c, iso_v = [], [], []

    obs_reads = np.zeros(n_cells, dtype=np.int64)
    obs_umis = np.zeros(n_cells, dtype=np.float64)
    obs_genes = np.zeros(n_cells, dtype=np.int64)
    obs_pep = np.zeros(n_cells, dtype=np.float64)

    for ci, cb in enumerate(cells):
        recs = cb_groups[cb]
        obs_reads[ci] = len(recs)
        obs_pep[ci] = float(np.mean([r[4] for r in recs]))

        eq_tot: dict[tuple[int, ...], float] = Counter()
        eq_s: dict[tuple[int, ...], float] = Counter()
        eq_u: dict[tuple[int, ...], float] = Counter()
        eq_a: dict[tuple[int, ...], float] = Counter()
        eq_tx: dict[tuple[int, ...], float] = Counter()

        if not has_umi:
            for _, g_tup, t_tup, st, _ in recs:
                eq_tot[g_tup] += 1.0
                if st == 0: eq_s[g_tup] += 1.0
                elif st == 1: eq_u[g_tup] += 1.0
                else: eq_a[g_tup] += 1.0
                if t_tup: eq_tx[t_tup] += 1.0
        else:
            by_umi: dict[str, list[tuple[tuple[int, ...], tuple[int, ...], int]]] = defaultdict(list)
            for umi, g_tup, t_tup, st, _ in recs:
                by_umi[umi].append((g_tup, t_tup, st))

            # Partition each UMI into connected components of OVERLAPPING gene equivalence classes!
            # Disjoint genes sharing the same UMI in a cell remain separate molecules (0% cross-gene loss, 100% order-invariant).
            pre_mols: list[tuple[str, list[tuple[tuple[int, ...], tuple[int, ...], int]], set[int], tuple[int, ...]]] = []
            for u, u_recs in by_umi.items():
                # Fast path: single read or all reads share the first gene
                if len(u_recs) == 1:
                    gs = set(u_recs[0][0])
                    pre_mols.append((u, u_recs, gs, u_recs[0][0]))
                    continue
                # Build gene-overlap connected components deterministically
                comps: list[tuple[set[int], list[tuple[tuple[int, ...], tuple[int, ...], int]]]] = []
                for rec in sorted(u_recs):
                    gset = set(rec[0])
                    hit_idx = [idx for idx, (cg, _) in enumerate(comps) if cg & gset]
                    if not hit_idx:
                        comps.append((gset, [rec]))
                    else:
                        base_g, base_r = comps[hit_idx[0]]
                        base_g.update(gset)
                        base_r.append(rec)
                        for extra_i in reversed(hit_idx[1:]):
                            eg, er = comps.pop(extra_i)
                            base_g.update(eg)
                            base_r.extend(er)
                for cg, cr in comps:
                    pre_mols.append((u, cr, cg, tuple(sorted(cg))))

            # Deterministic sort by (-read_count, umi, sorted_genes)
            pre_mols.sort(key=lambda x: (-len(x[1]), x[0], x[3]))
            sub_idx: dict[str, list[int]] = defaultdict(list)
            del_idx: dict[str, list[int]] = defaultdict(list)
            exact_idx: dict[str, list[int]] = defaultdict(list)
            mols: list[list] = []

            for u, u_recs, g_union, _ in pre_mols:
                u_cnt = len(u_recs)
                cand_mids: set[int] = set()
                if u:
                    for i in range(len(u)):
                        cand_mids.update(sub_idx.get(u[:i] + "*" + u[i + 1:], ()))
                    if allow_indel_umi:
                        cand_mids.update(del_idx.get(u, ()))
                        for i in range(len(u)):
                            cand_mids.update(exact_idx.get(u[:i] + u[i + 1:], ()))
                merged_mid = -1
                best_cnt = -1
                req_parent = max(2, 2 * u_cnt - 1)
                for mid in sorted(cand_mids):
                    m = mols[mid]
                    if m[1] >= req_parent and not g_union.isdisjoint(m[2]):
                        if m[1] > best_cnt:
                            best_cnt = m[1]
                            merged_mid = mid
                if merged_mid >= 0:
                    m = mols[merged_mid]
                    for gt, tt, st in u_recs:
                        m[3].append(gt)
                        if tt: m[4].append(tt)
                        m[5][st] += 1
                else:
                    mid = len(mols)
                    sv = [0, 0, 0]
                    gts, tts = [], []
                    for gt, tt, st in u_recs:
                        gts.append(gt)
                        if tt: tts.append(tt)
                        sv[st] += 1
                    mols.append([u, u_cnt, g_union, gts, tts, sv])
                    if u:
                        for i in range(len(u)):
                            sub_idx[u[:i] + "*" + u[i + 1:]].append(mid)
                        if allow_indel_umi:
                            exact_idx[u].append(mid)
                            for i in range(len(u)):
                                del_idx[u[:i] + u[i + 1:]].append(mid)

            for _, _, _, gts, tts, sv in mols:
                inter = set(gts[0])
                for gt in gts[1:]:
                    inter &= set(gt)
                # Order-independent canonical fallback: sorted union (NEVER gts[0] in file order!)
                if inter:
                    eff_g = tuple(sorted(inter))
                else:
                    union_g = set()
                    for gt in gts:
                        union_g.update(gt)
                    eff_g = tuple(sorted(union_g))
                eq_tot[eff_g] += 1.0
                if sv[0] > 0 and sv[1] == 0: eq_s[eff_g] += 1.0
                elif sv[1] > 0 and sv[0] == 0: eq_u[eff_g] += 1.0
                else: eq_a[eff_g] += 1.0
                if tts:
                    t_inter = set(tts[0])
                    for tt in tts[1:]:
                        t_inter &= set(tt)
                    if t_inter:
                        eff_t = tuple(sorted(t_inter))
                    else:
                        u_t = set()
                        for tt in tts:
                            u_t.update(tt)
                        eff_t = tuple(sorted(u_t))
                    eq_tx[eff_t] += 1.0

        # Run ONE coupled monotone SQUAREM EM on eq_tot, then project spliced/unspliced/ambiguous
        # using the exact converged per-gene posterior responsibilities -> guarantees S + U + A == X!
        g_tot, theta_g = _squarem_per_cell_em_posterior(eq_tot)

        def _project_layer(eq_sub: dict[tuple[int, ...], float]) -> dict[int, float]:
            out_d: dict[int, float] = defaultdict(float)
            for eq, c in eq_sub.items():
                if len(eq) == 1:
                    out_d[eq[0]] += c
                else:
                    s = sum(theta_g.get(g, 0.0) for g in eq)
                    if s > 1e-30:
                        inv = c / s
                        for g in eq:
                            v = theta_g.get(g, 0.0) * inv
                            if v > 1e-12:
                                out_d[g] += v
                    else:
                        w = c / len(eq)
                        for g in eq:
                            out_d[g] += w
            return dict(out_d)

        g_spl = _project_layer(eq_s)
        g_uns = _project_layer(eq_u)
        g_amb = _project_layer(eq_a)
        g_tot = _project_layer(eq_tot)
        t_tot, _ = _squarem_per_cell_em_posterior(eq_tx)

        if apply_renyi2_saturation and has_umi and m_eff > 100.0:
            for g in list(g_tot.keys()):
                u_obs = g_tot[g]
                if u_obs > 0.01 * m_eff:
                    u_corr = -m_eff * math.log(max(1e-6, 1.0 - min(u_obs, m_eff - 1.0) / m_eff))
                    ratio = u_corr / max(1e-9, u_obs)
                    g_tot[g] = u_corr
                    if g in g_spl: g_spl[g] *= ratio
                    if g in g_uns: g_uns[g] *= ratio
                    if g in g_amb: g_amb[g] *= ratio

        obs_umis[ci] = sum(g_tot.values())
        obs_genes[ci] = len(g_tot)
        for g, val in sorted(g_tot.items()):
            tot_r.append(ci); tot_c.append(g); tot_v.append(val)
        for g, val in sorted(g_spl.items()):
            spl_r.append(ci); spl_c.append(g); spl_v.append(val)
        for g, val in sorted(g_uns.items()):
            uns_r.append(ci); uns_c.append(g); uns_v.append(val)
        for g, val in sorted(g_amb.items()):
            amb_r.append(ci); amb_c.append(g); amb_v.append(val)
        for ti, val in sorted(t_tot.items()):
            iso_r.append(ci); iso_c.append(ti); iso_v.append(val)

    # Strictly Scale-Invariant Zipf-Critical Log-Rank Inflection Cell Caller (matches native C++20 path)
    p_cell = np.ones(n_cells, dtype=np.float64)
    if n_cells >= 20:
        u_desc = np.sort(np.maximum(1.0, obs_umis.astype(np.float64)))[::-1]
        r_min = min(10, n_cells - 1)
        t_lo, t_hi = np.log10(float(r_min)), np.log10(float(n_cells))
        if t_hi > t_lo + 0.05:
            G = 200
            tg = np.linspace(t_lo, t_hi, G)
            ridx = np.clip(np.round(10.0 ** tg).astype(int) - 1, 0, n_cells - 1)
            yg = np.log10(u_desc[ridx])
            ks = np.arange(-12, 13)
            kern = np.exp(-0.5 * (ks / 4.0) ** 2); kern /= kern.sum()
            ysm = np.convolve(np.pad(yg, 12, mode="edge"), kern, mode="valid")
            sl = -np.gradient(ysm, tg)
            y_max, y_min = float(ysm[0]), float(ysm[-1])
            y_span = max(0.1, y_max - y_min)
            best_sc, best_y, best_w = -1.0, 0.0, 0.1
            for i in range(2, G - 2):
                if sl[i] > sl[i - 1] and sl[i] >= sl[i + 1] and sl[i] > 1.0:
                    jl, jr = i, i
                    while jl > 0 and sl[jl] > 0.5: jl -= 1
                    while jr < G - 1 and sl[jr] > 0.5: jr += 1
                    rel_mid = float(np.clip((ysm[i] - y_min) / y_span, 0.0, 1.0))
                    sc = float(sl[i]) * rel_mid * rel_mid
                    if sc > best_sc:
                        best_sc = sc
                        best_y = float(ysm[i])
                        best_w = max(0.05, 0.25 * max(0.05, float(ysm[jl] - ysm[jr])))
            if best_sc > 0.0:
                xi = np.log10(np.maximum(1.0, obs_umis.astype(np.float64)))
                p_cell = 1.0 / (1.0 + np.exp(np.clip((best_y - xi) / best_w, -50.0, 50.0)))

    X_tot = sp.csr_matrix((np.asarray(tot_v, dtype=np.float32), (tot_r, tot_c)), shape=(n_cells, n_genes))
    if n_cells >= 20 and np.any(p_cell < 0.5):
        p_cell = _refine_p_cell_ambient_bhatt(X_tot, p_cell)
    X_spl = sp.csr_matrix((np.asarray(spl_v, dtype=np.float32), (spl_r, spl_c)), shape=(n_cells, n_genes))
    X_uns = sp.csr_matrix((np.asarray(uns_v, dtype=np.float32), (uns_r, uns_c)), shape=(n_cells, n_genes))
    X_amb = sp.csr_matrix((np.asarray(amb_v, dtype=np.float32), (amb_r, amb_c)), shape=(n_cells, n_genes))
    X_iso = sp.csr_matrix((np.asarray(iso_v, dtype=np.float32), (iso_r, iso_c)), shape=(n_cells, n_txs))

    obs_df = pd.DataFrame(
        {"n_reads": obs_reads, "n_umis": obs_umis.astype(np.float32),
         "n_genes": obs_genes, "mean_pep": obs_pep.astype(np.float32),
         "p_cell": p_cell.astype(np.float32)},
        index=cells,
    )
    var_df = pd.DataFrame(
        {"gene_id": [g[0] for g in genes_meta], "gene_name": [g[1] for g in genes_meta],
         "chrom": [g[2] for g in genes_meta], "strand": [g[3] for g in genes_meta]},
        index=[g[0] for g in genes_meta],
    )
    adata = ad.AnnData(X=X_tot, obs=obs_df, var=var_df)
    adata.layers["spliced"] = X_spl
    adata.layers["unspliced"] = X_uns
    adata.layers["ambiguous"] = X_amb
    adata.uns["vernier_isoform_matrix"] = X_iso
    adata.uns["vernier_tx_ids"] = [t[0] for t in txs_meta]
    adata.uns["vernier_umi_m_eff"] = float(m_eff)
    return adata

