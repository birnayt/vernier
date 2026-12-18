"""Regression tests for lowercase FASTQ sequence normalization in native GzFastqReader."""
from __future__ import annotations

import gzip
import random
from pathlib import Path

import numpy as np

from vernier import ChemistrySpec, Vernier

_RC = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _rc(s: str) -> str:
    return s.translate(_RC)[::-1]


def _make_mini_ref(tmp_path: Path):
    rng = random.Random(202601)
    bases = "ACGT"

    def rseq(n: int) -> str:
        return "".join(bases[rng.randrange(4)] for _ in range(n))

    c1 = list(rseq(3000))
    c1[550:552] = list("GT")
    c1[948:950] = list("AG")
    c1[1150:1152] = list("GT")
    c1[1548:1550] = list("AG")
    c1_s = "".join(c1)

    c2 = list(rseq(2500))
    c2[500:502] = list("GT")
    c2[898:900] = list("AG")
    c2_s = "".join(c2)

    fa = tmp_path / "mini.fa"
    gtf = tmp_path / "mini.gtf"
    fa.write_text(f">chrA\n{c1_s}\n>chrB\n{c2_s}\n")
    gtf.write_text(
        'chrA\tsim\texon\t401\t550\t.\t+\t.\tgene_id "G1"; gene_name "GENE1"; transcript_id "T1";\n'
        'chrA\tsim\texon\t951\t1150\t.\t+\t.\tgene_id "G1"; gene_name "GENE1"; transcript_id "T1";\n'
        'chrA\tsim\texon\t1551\t1750\t.\t+\t.\tgene_id "G1"; gene_name "GENE1"; transcript_id "T1";\n'
        'chrB\tsim\texon\t301\t500\t.\t+\t.\tgene_id "G2"; gene_name "GENE2"; transcript_id "T2";\n'
        'chrB\tsim\texon\t901\t1150\t.\t+\t.\tgene_id "G2"; gene_name "GENE2"; transcript_id "T2";\n'
    )
    return fa, gtf, c1_s, c2_s


def _assert_anndata_equal(a, b, label: str):
    assert list(a.obs_names) == list(b.obs_names), f"{label}: obs_names mismatch"
    assert list(a.var_names) == list(b.var_names), f"{label}: var_names mismatch"
    np.testing.assert_allclose(a.X.toarray(), b.X.toarray(), rtol=0, atol=0, err_msg=f"{label}: X mismatch")
    for layer in ("spliced", "unspliced", "ambiguous"):
        np.testing.assert_allclose(
            a.layers[layer].toarray(),
            b.layers[layer].toarray(),
            rtol=0,
            atol=0,
            err_msg=f"{label}: layer {layer} mismatch",
        )


def _write_fq_gz(path: Path, recs: list[tuple[str, str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for rid, seq, qual in recs:
            f.write(f"@{rid}\n{seq}\n+\n{qual}\n")


def test_lowercase_fastq_smartseq3_paired_and_se(tmp_path: Path):
    fa, gtf, c1, c2 = _make_mini_ref(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    rng = random.Random(11)
    bases = "ACGT"
    tag = "ATTGCGCAATG"
    spacer = "GGG"
    g1_tx = c1[400:550] + c1[950:1150] + c1[1550:1750]
    g2_tx = c2[300:500] + c2[900:1150]

    r1_up, r2_up = [], []
    for i in range(60):
        umi = "".join(bases[rng.randrange(4)] for _ in range(8))
        tx = g1_tx if i % 2 == 0 else g2_tx
        for rep in range(3):
            off = rng.randrange(0, 60)
            seq1 = tag + umi + spacer + tx[off : off + 80]
            seq2 = _rc(tx[off + 20 : off + 110])
            r1_up.append((f"u_{i}_{rep}", seq1, "I" * len(seq1)))
            r2_up.append((f"u_{i}_{rep}", seq2, "I" * len(seq2)))
    for i in range(250):
        tx = g1_tx if i % 2 == 0 else g2_tx
        off = rng.randrange(80, len(tx) - 120)
        fwd = (i % 2 == 0)
        seq1 = tx[off : off + 90] if fwd else _rc(tx[off + 20 : off + 110])
        seq2 = _rc(tx[off + 20 : off + 110]) if fwd else tx[off : off + 90]
        r1_up.append((f"int_{i}", seq1, "I" * len(seq1)))
        r2_up.append((f"int_{i}", seq2, "I" * len(seq2)))

    r1_up_p = tmp_path / "up" / "cell1_R1.fastq.gz"
    r2_up_p = tmp_path / "up" / "cell1_R2.fastq.gz"
    r1_lo_p = tmp_path / "lo" / "cell1_R1.fastq.gz"
    r2_lo_p = tmp_path / "lo" / "cell1_R2.fastq.gz"
    _write_fq_gz(r1_up_p, r1_up)
    _write_fq_gz(r2_up_p, r2_up)
    _write_fq_gz(r1_lo_p, [(rid, s.lower(), q) for rid, s, q in r1_up])
    _write_fq_gz(r2_lo_p, [(rid, s.lower(), q) for rid, s, q in r2_up])

    ad_up = v.map_and_quantify([r1_up_p, r2_up_p])
    ad_lo = v.map_and_quantify([r1_lo_p, r2_lo_p])
    assert ad_up.uns["vernier_chemistry"]["mode"] == "smartseq3_umi"
    assert ad_lo.uns["vernier_chemistry"]["mode"] == "smartseq3_umi"
    assert ad_lo.uns["vernier_mapping_stats"]["n_umi_reads"] == ad_up.uns["vernier_mapping_stats"]["n_umi_reads"]
    assert ad_lo.uns["vernier_mapping_stats"]["n_umi_reads"] > 0
    _assert_anndata_equal(ad_up, ad_lo, "Smart-seq3 paired lowercase vs uppercase")

    # Single-end Smart-seq3 parity
    se_up = v.map_and_quantify([r1_up_p])
    se_lo = v.map_and_quantify([r1_lo_p])
    assert se_up.uns["vernier_chemistry"]["mode"] == "smartseq3_umi"
    assert se_lo.uns["vernier_chemistry"]["mode"] == "smartseq3_umi"
    assert se_lo.uns["vernier_mapping_stats"]["n_umi_reads"] == se_up.uns["vernier_mapping_stats"]["n_umi_reads"]
    assert se_lo.uns["vernier_mapping_stats"]["n_umi_reads"] > 0
    _assert_anndata_equal(se_up, se_lo, "Smart-seq3 SE lowercase vs uppercase")


def test_lowercase_fastq_staggered_indrop_and_long_read(tmp_path: Path):
    fa, gtf, c1, c2 = _make_mini_ref(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    rng = random.Random(22)
    bases = "ACGT"
    g1_tx = c1[400:550] + c1[950:1150] + c1[1550:1750]
    g2_tx = c2[300:500] + c2[900:1150]
    txs = [g1_tx, g2_tx]

    # Staggered inDrop
    anchor = "GAGTGATTGCTTGTGACGCCTT"
    staggers = ["", "C", "GA", "TGC"]
    cbs = ["".join(bases[rng.randrange(4)] for _ in range(16)) for _ in range(30)]
    r1_up, r2_up = [], []
    for ci, cb in enumerate(cbs):
        cb1, cb2 = cb[:8], cb[8:]
        for mi in range(8):
            umi = "".join(bases[rng.randrange(4)] for _ in range(6))
            st = staggers[(ci + mi) % 4]
            tx = txs[(ci + mi) % 2]
            off = rng.randrange(0, len(tx) - 100)
            s1 = st + cb1 + anchor + cb2 + umi + "TTTTTTTT"
            s2 = tx[off : off + 100]
            for rep in range(2):
                r1_up.append((f"id_{ci}_{mi}_{rep}", s1, "I" * len(s1)))
                r2_up.append((f"id_{ci}_{mi}_{rep}", s2, "I" * len(s2)))

    id_r1_up = tmp_path / "indrop_up_R1.fq.gz"
    id_r2_up = tmp_path / "indrop_up_R2.fq.gz"
    id_r1_lo = tmp_path / "indrop_lo_R1.fq.gz"
    id_r2_lo = tmp_path / "indrop_lo_R2.fq.gz"
    _write_fq_gz(id_r1_up, r1_up)
    _write_fq_gz(id_r2_up, r2_up)
    _write_fq_gz(id_r1_lo, [(rid, s.lower(), q) for rid, s, q in r1_up])
    _write_fq_gz(id_r2_lo, [(rid, s.lower(), q) for rid, s, q in r2_up])

    ad_id_up = v.map_and_quantify([id_r1_up, id_r2_up])
    ad_id_lo = v.map_and_quantify([id_r1_lo, id_r2_lo])
    assert ad_id_lo.n_obs == ad_id_up.n_obs and ad_id_lo.n_obs > 0
    _assert_anndata_equal(ad_id_up, ad_id_lo, "inDrop lowercase vs uppercase")

    # Barcoded long-read (mixed orientation, 600 reads across 20 cells)
    lr_anc = "CTACACGACGCTCTTCCGATCT"
    lr_cbs = ["".join(bases[rng.randrange(4)] for _ in range(16)) for _ in range(20)]
    lr_up = []
    for i in range(600):
        cb = lr_cbs[i % 20]
        umi = "".join(bases[rng.randrange(4)] for _ in range(12))
        tx = txs[(i // 20) % 2]
        seq = lr_anc + cb + umi + ("T" * 16) + _rc(tx[:350])
        if i % 2 == 1:
            seq = _rc(seq)
        lr_up.append((f"lr_{i}", seq, "I" * len(seq)))

    lr_up_p = tmp_path / "lr_up.fq.gz"
    lr_lo_p = tmp_path / "lr_lo.fq.gz"
    _write_fq_gz(lr_up_p, lr_up)
    _write_fq_gz(lr_lo_p, [(rid, s.lower(), q) for rid, s, q in lr_up])

    ad_lr_up = v.map_and_quantify([lr_up_p])
    ad_lr_lo = v.map_and_quantify([lr_lo_p])
    assert ad_lr_lo.uns["vernier_mapping_stats"]["unanchored_reads"] == 0
    assert ad_lr_lo.n_obs == ad_lr_up.n_obs and ad_lr_lo.n_obs >= 18
    _assert_anndata_equal(ad_lr_up, ad_lr_lo, "long-read lowercase vs uppercase")


def test_lowercase_fastq_whitelist_1n_and_fallback_cb(tmp_path: Path):
    fa, gtf, c1, _ = _make_mini_ref(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    cdna = c1[420:550] + c1[950:1030]
    cb_wl = "ACGTACGTACGTACGT"
    cb_mixed = cb_wl[:8] + cb_wl[8:].lower()
    cb_1n_lo = "ncgtacgtacgtacgt"
    umi1 = "acgtcagtca"
    umi2 = "tgcatgcaag"
    umi_badq = "gattacagat"

    # Mixed-case + lowercase 1-N rescue + low-quality UMI ('#', Phred 2) rejection
    r1_recs = [
        ("r_mixed", cb_mixed + umi1, "I" * (len(cb_mixed) + len(umi1))),
        ("r_lower", cb_wl.lower() + umi1, "I" * (len(cb_wl) + len(umi1))),
        ("r_1n", cb_1n_lo + umi2, "I" * (len(cb_1n_lo) + len(umi2))),
        ("r_1n2", cb_1n_lo + umi2, "I" * (len(cb_1n_lo) + len(umi2))),
        ("r_badq", cb_wl.lower() + umi_badq, "I" * len(cb_wl) + "#" * len(umi_badq)),
    ]
    r2_recs = [(rid, cdna[:100].lower(), "I" * 100) for rid, _, _ in r1_recs]

    p1 = tmp_path / "wl_R1.fq.gz"
    p2 = tmp_path / "wl_R2.fq.gz"
    _write_fq_gz(p1, r1_recs)
    _write_fq_gz(p2, r2_recs)

    chem = ChemistrySpec(
        mode="standard_droplet",
        cb_stream=0,
        cdna_stream=1,
        cb_spans=[(0, 16)],
        umi_span=(16, 26),
        cb_len=16,
        umi_len=10,
    )
    ad = v.map_and_quantify([p1, p2], chemistry=chem, whitelist={cb_wl})
    assert list(ad.obs_names) == [cb_wl]
    # 2 valid UMIs (umi1 collapsed across mixed+lower + umi2 rescued from 1-N lowercase); r_badq rejected by Q=2 '#'
    assert float(ad.X.sum()) == 2.0

    # >28 bp fallback barcode in mixed/lower/upper case must collapse into a single uppercase cell
    cb30 = "ACGTACGTACGTACGTACGTACGTACGTAC"
    fb_r1 = tmp_path / "fb30_R1.fq.gz"
    fb_r2 = tmp_path / "fb30_R2.fq.gz"
    _write_fq_gz(
        fb_r1,
        [
            ("u1", cb30 + "ACGTCAGTCA", "I" * 40),
            ("l1", cb30.lower() + "tgcatgcaag", "I" * 40),
        ],
    )
    _write_fq_gz(
        fb_r2,
        [
            ("u1", cdna[:100], "I" * 100),
            ("l1", cdna[:100].lower(), "I" * 100),
        ],
    )
    chem30 = ChemistrySpec(
        mode="standard_droplet",
        cb_stream=0,
        cdna_stream=1,
        cb_spans=[(0, 30)],
        umi_span=(30, 40),
        cb_len=30,
        umi_len=10,
    )
    ad30 = v.map_and_quantify([fb_r1, fb_r2], chemistry=chem30, whitelist={cb30})
    assert list(ad30.obs_names) == [cb30]
    assert float(ad30.X.sum()) == 2.0
