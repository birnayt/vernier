"""High-level VERNIER v0.3.0 API: Reference Indexing, Blind Chemistry Detection, Splice Alignment & Native C++20 Quantification."""
from __future__ import annotations

import stat
from pathlib import Path
from typing import Sequence

from ._native_bridge import NativeIndex
from .chemistry import ChemistrySpec, infer_chemistry
from .seqspec_io import export_seqspec, load_seqspec


class Vernier:
    """Universal zero-flag single-cell read mapper and quantifier.

    Unifies blind chemistry/geometry auto-detection, zero-copy mmap compact whole-genome
    splice-aware short- and long-read alignment, native C++20/OpenMP whitelist-free barcode
    deconvolution and coupled per-cell EM quantification, and direct ambient-preserving
    AnnData handoff into Meniscus.
    """

    def __init__(self, index: NativeIndex, n_threads: int = 0) -> None:
        self.index = index
        self.n_threads = int(n_threads)

    @classmethod
    def from_reference(
        cls,
        fasta_path: str | Path,
        gtf_path: str | Path,
        n_threads: int = 0,
        save_index_path: str | Path | None = None,
    ) -> "Vernier":
        idx = NativeIndex()
        idx.build(fasta_path, gtf_path, n_threads=n_threads)
        if save_index_path is not None:
            idx.save(save_index_path)
        return cls(idx, n_threads=n_threads)

    @classmethod
    def load_index(cls, index_path: str | Path, n_threads: int = 0) -> "Vernier":
        idx = NativeIndex()
        idx.load(index_path)
        return cls(idx, n_threads=n_threads)

    def stats(self) -> dict:
        return self.index.stats()

    def detect_chemistry(self, fastq_paths: Sequence[str | Path], max_pilot_reads: int = 10000) -> ChemistrySpec:
        return infer_chemistry(fastq_paths, native_index=self.index, max_pilot_reads=max_pilot_reads)

    def map_and_quantify(
        self,
        fastq_paths: Sequence[str | Path] | tuple[Sequence[str | Path], Sequence[str | Path]],
        chemistry: ChemistrySpec | None = None,
        protocol_strand: str = "auto",
        whitelist: set[str] | None = None,
        max_reads: int = 0,
        out_sam: str | Path = "",
        seqspec: str | Path | None = None,
        export_seqspec_path: str | Path | None = None,
        compute_isoforms: bool = False,
    ):
        """End-to-end zero-flag native C++20/OpenMP mapping and quantification returning an ambient-preserving AnnData."""
        strand_map = {"auto": 99, "forward": 1, "reverse": -1, "unstranded": 0}
        if protocol_strand not in strand_map:
            raise ValueError(f"Unknown protocol_strand={protocol_strand!r}")
        p_strand = strand_map[protocol_strand]

        if (isinstance(fastq_paths, (list, tuple)) and len(fastq_paths) == 2 and
                isinstance(fastq_paths[0], (list, tuple))):
            r1_list = [Path(p) for p in fastq_paths[0]]
            r2_list = [Path(p) for p in fastq_paths[1]]
            detect_pair = [r1_list, r2_list]
            is_paired = True
        elif isinstance(fastq_paths, (list, tuple)) and len(fastq_paths) == 2:
            r1_list = [Path(fastq_paths[0])]
            r2_list = [Path(fastq_paths[1])]
            detect_pair = [r1_list[0], r2_list[0]]
            is_paired = True
        else:
            fq_list = [Path(p) for p in (fastq_paths if isinstance(fastq_paths, (list, tuple)) else [fastq_paths])]
            detect_pair = [fq_list]
            is_paired = False

        if chemistry is not None:
            chem = chemistry
        elif seqspec is not None:
            chem = load_seqspec(seqspec)
        else:
            for dp in [p for item in detect_pair for p in (item if isinstance(item, list) else [item])]:
                try:
                    if str(dp) == "-" or (dp.exists() and not stat.S_ISREG(dp.stat().st_mode)):
                        raise ValueError(
                            f"Cannot auto-detect chemistry from non-seekable stream {dp!r}; "
                            "pass chemistry=ChemistrySpec(...) or seqspec=... explicitly."
                        )
                except OSError:
                    pass
            chem = self.detect_chemistry(detect_pair)
        if export_seqspec_path is not None:
            exp_fqs = [r1_list[0], r2_list[0]] if is_paired else [fq_list[0]]
            export_seqspec(chem, exp_fqs, export_seqspec_path)
        genes_meta, txs_meta = self.index.load_gene_and_tx_metadata()

        if is_paired:
            anchor_spec = ""
            if chem.mode == "paired_no_cb":
                anchor_spec = "__PAIRED_NO_CB__"
            elif chem.mode == "smartseq3_umi":
                tag_s, _, sp_s = chem.anchor_seq.partition("|")
                anchor_spec = f"__SS3__:{tag_s}:{chem.umi_len}:{sp_s}:{int(chem.cdna_stream or 0)}"
            elif chem.mode == "anchor_relative_stagger":
                anchor_spec = chem.anchor_spec
            adata, map_stats = self.index.map_and_quantify_paired_native(
                r1_list, r2_list,
                cb_stream=int(chem.cb_stream or 0),
                cb_spans=chem.cb_spans,
                umi_span=chem.umi_span,
                genes_meta=genes_meta,
                txs_meta=txs_meta,
                anchor_spec=anchor_spec,
                whitelist=whitelist,
                protocol_strand=p_strand,
                max_reads=max_reads,
                n_threads=self.n_threads,
                out_sam=out_sam,
                compute_isoforms=compute_isoforms,
            )
        else:
            lr_anchor = chem.anchor_seq
            if chem.mode == "smartseq3_umi":
                tag_s, _, sp_s = chem.anchor_seq.partition("|")
                lr_anchor = f"__SS3_SE__:{tag_s}:{chem.umi_len}:{sp_s}"
            adata, map_stats = self.index.map_and_quantify_long_native(
                fq_list,
                anchor_seq=lr_anchor,
                cb_len=chem.cb_len,
                umi_len=chem.umi_len,
                genes_meta=genes_meta,
                txs_meta=txs_meta,
                whitelist=whitelist,
                protocol_strand=p_strand,
                max_reads=max_reads,
                n_threads=self.n_threads,
                compute_isoforms=compute_isoforms,
            )

        adata.uns["vernier_chemistry"] = chem.to_dict()
        adata.uns["vernier_mapping_stats"] = map_stats
        return adata

