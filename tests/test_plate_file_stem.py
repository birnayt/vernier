"""Regression tests for plate-based cell naming via file_stem() with dotted filenames."""
from __future__ import annotations

import gzip
import random
from pathlib import Path

from vernier import ChemistrySpec, Vernier


def _make_mini_ref(tmp_path: Path):
    rng = random.Random(202602)
    bases = "ACGT"

    def rseq(n: int) -> str:
        return "".join(bases[rng.randrange(4)] for _ in range(n))

    c1 = list(rseq(3000))
    c1[550:552] = list("GT")
    c1[948:950] = list("AG")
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
        'chrB\tsim\texon\t301\t500\t.\t+\t.\tgene_id "G2"; gene_name "GENE2"; transcript_id "T2";\n'
        'chrB\tsim\texon\t901\t1150\t.\t+\t.\tgene_id "G2"; gene_name "GENE2"; transcript_id "T2";\n'
    )
    return fa, gtf, c1_s, c2_s


def _write_fq(path: Path, recs: list[tuple[str, str]], gz: bool = False) -> None:
    content = "".join(f"@{rid}\n{s}\n+\n{'I' * len(s)}\n" for rid, s in recs)
    if gz:
        with gzip.open(path, "wt") as f:
            f.write(content)
    else:
        path.write_text(content)


def test_smartseq2_dotted_plate_filenames_preserve_distinct_wells(tmp_path: Path):
    fa, gtf, c1, c2 = _make_mini_ref(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    tx1 = c1[420:550] + c1[950:1080]
    tx2 = c2[320:500] + c2[900:1030]

    # Cell A01 expresses only G1, cell A02 expresses only G2; shared prefix before first dot
    a1_r1 = tmp_path / "plate1.A01_R1.fastq.gz"
    a1_r2 = tmp_path / "plate1.A01_R2.fastq.gz"
    a2_r1 = tmp_path / "plate1.A02_R1.fastq.gz"
    a2_r2 = tmp_path / "plate1.A02_R2.fastq.gz"

    _write_fq(a1_r1, [(f"a1_{i}", tx1[i % 40 : i % 40 + 95]) for i in range(40)], gz=True)
    _write_fq(a1_r2, [(f"a1_{i}", tx1[i % 40 + 20 : i % 40 + 115]) for i in range(40)], gz=True)
    _write_fq(a2_r1, [(f"a2_{i}", tx2[i % 40 : i % 40 + 95]) for i in range(40)], gz=True)
    _write_fq(a2_r2, [(f"a2_{i}", tx2[i % 40 + 20 : i % 40 + 115]) for i in range(40)], gz=True)

    ad = v.map_and_quantify(([a1_r1, a2_r1], [a1_r2, a2_r2]))
    assert ad.n_obs == 2
    assert set(ad.obs_names) == {"plate1.A01_R1", "plate1.A02_R1"}

    oi = {name: i for i, name in enumerate(ad.obs_names)}
    vi = {name: i for i, name in enumerate(ad.var_names)}
    X = ad.X.toarray()
    assert X[oi["plate1.A01_R1"], vi["G1"]] > 0 and X[oi["plate1.A01_R1"], vi["G2"]] == 0
    assert X[oi["plate1.A02_R1"], vi["G2"]] > 0 and X[oi["plate1.A02_R1"], vi["G1"]] == 0


def test_single_end_known_suffixes_and_extensionless_dotted_wells(tmp_path: Path):
    fa, gtf, c1, c2 = _make_mini_ref(tmp_path)
    v = Vernier.from_reference(fa, gtf, n_threads=2)
    tx1 = c1[420:550] + c1[950:1100]
    tx2 = c2[320:500] + c2[900:1080]

    # Known sequence/compression suffixes (case-insensitive) + unknown suffix + extensionless dotted wells
    cases = [
        ("donor1.plate2.B03.FQ.GZ", "donor1.plate2.B03", True, tx1),
        ("donor1.plate2.B04.Fq.Gz", "donor1.plate2.B04", True, tx2),
        ("plate3.C01.fastq.bgz", "plate3.C01", True, tx1),
        ("plate3.C02.fasta.gz", "plate3.C02", True, tx2),
        ("plate3.C03.fa", "plate3.C03", False, tx1),
        ("cell_alpha_R1.fq", "cell_alpha_R1", False, tx2),
        ("sample.v2.txt", "sample.v2.txt", False, tx1),
        ("plate4.A01", "plate4.A01", False, tx1),
        ("plate4.A02", "plate4.A02", False, tx2),
        ("well_no_ext", "well_no_ext", False, tx1),
    ]
    paths = []
    expected = set()
    for fname, exp_stem, is_gz, tx in cases:
        p = tmp_path / fname
        _write_fq(p, [(f"{exp_stem}_{i}", tx[i % 20 : i % 20 + 180]) for i in range(25)], gz=is_gz)
        paths.append(p)
        expected.add(exp_stem)

    chem = ChemistrySpec(mode="long_read_unbarcoded", cdna_stream=0)
    ad = v.map_and_quantify(paths, chemistry=chem)
    assert ad.n_obs == len(expected)
    assert set(ad.obs_names) == expected
