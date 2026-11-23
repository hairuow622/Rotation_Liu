#!/usr/bin/env python3

"""
Run AlphaGenome built-in variant scoring for the formatted MPRA table.

This is the lung scoring script adapted for the MPRA workflow. The lung run
scored every variant against ONE global ontology (--ontology UBERON:0002048).
The MPRA table instead carries a PER-VARIANT target ontology in the column
`alphagenome_ontology_curie` (produced by 01_format_mpra_for_alphagenome.ipynb),
because each MPRA cell line was mapped to its own AlphaGenome biosample/ontology.

What changed vs. the lung script:
  1. Input is the formatted MPRA TSV; the target ontology is read per variant
     from `alphagenome_ontology_curie` (multi-term values separated by ';' are
     supported and exploded).
  2. The unit of work is ONE original MPRA cell line (the `cellline_original`
     label), scored against its matched biosample / ontology. Cell lines that
     map to the SAME ontology are kept SEPARATE: e.g. BLA and CE both map to
     amygdala (UBERON:0001876) but are tested separately in the MPRA, so they
     stay as two groups with two variant sets and two result files.
  3. A chunking parameter splits the cell-line groups across jobs so you can run
     a Slurm job array (--n_chunks / --chunk_index). Groups are balanced by
     variant count so chunks have similar total work.
  4. Plotting has been removed. Use the separate "continue / plot-only" script
     for visualization; output file names are namespaced by cell line so the
     plot script discovers them with --out_prefix <out_prefix>.<cellline>.

Main outputs (per cell line <cl>, scored against its ontology <ont>):
  <out_prefix>.<cl>.track_loopbatch<b>of<n>.variant_scores.<ont>.tsv   [per internal batch]
  <out_prefix>.<cl>.variant_scores.<ont>.tsv                            [combined, filtered]
  <out_prefix>.<cl>.variant_scores.ALL_TRACKS.<ont>.tsv                 [only with --save_all_scores]
  <out_prefix>.<cl>.ranked_by_abs_quantile_score.<ont>.tsv
  <out_prefix>.<cl>.best_score_per_variant_output.<ont>.tsv
  <out_prefix>.<cl>.assay_score_summary.<ont>.tsv
  <out_prefix>.<cl>.ontology_track_batch_plan.<ont>.tsv
Run-level outputs:
  <out_prefix>.celltype_chunk_plan.tsv          [which cell line -> which chunk]
  <out_prefix>.score_error_summary.tsv

Typical Slurm usage:
  # 1) Inspect the chunk plan and find how many chunks you need:
  python run_alphagenome_mpra_scores_by_celltype.py --input mpra_kaiyue.formatted_for_alphagenome.tsv \
      --n_chunks 12 --list_chunks

  # 2) Submit one task per chunk (chunk_index is 1-based; 0 means "all"):
  #SBATCH --array=1-12
  python run_alphagenome_mpra_scores_by_celltype.py \
      --input mpra_kaiyue.formatted_for_alphagenome.tsv \
      --outdir /path/to/out --out_prefix mpra_kaiyue \
      --n_chunks 12 --chunk_index ${SLURM_ARRAY_TASK_ID}
"""

import argparse
import os
import re
import traceback
from pathlib import Path

# Keep TensorFlow/XLA INFO messages quiet. AlphaGenome may import TensorFlow
# internally even when JAX is using the GPU successfully.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import jax

print("[INFO] JAX devices inside AlphaGenome script:", jax.devices())
print("[INFO] JAX default backend inside AlphaGenome script:", jax.default_backend())

if jax.default_backend() != "gpu":
    raise RuntimeError(
        "JAX is not using GPU inside the AlphaGenome script. "
        "Check CUDA/JAX environment before loading AlphaGenome."
    )

import numpy as np
import pandas as pd

from alphagenome.data import genome
from alphagenome_research.model import dna_model

try:
    from alphagenome.models import dna_client, variant_scorers
except Exception:
    # Some AlphaGenome installs expose variant_scorers from alphagenome_research.
    dna_client = None
    from alphagenome_research.model import variant_scorers


HUMAN_ORGANISM = dna_model.Organism.HOMO_SAPIENS


# ============================================================
# helpers
# ============================================================

def sanitize_name(x):
    x = str(x)
    x = re.sub(r"[^A-Za-z0-9_.-]+", "_", x)
    return x.strip("_")


def chrom_with_chr(x):
    x = str(x)
    return x if x.startswith("chr") else f"chr{x}"


def normalize_output_type(x):
    s = str(x).strip()
    if "." in s:
        s = s.split(".")[-1]
    return s.upper().replace("-", "_")


def parse_sequence_length(sequence_length):
    """Map 1MB/500KB/etc. to AlphaGenome supported sequence lengths."""
    sequence_length = str(sequence_length).upper()
    if dna_client is not None and hasattr(dna_client, "SUPPORTED_SEQUENCE_LENGTHS"):
        key = f"SEQUENCE_LENGTH_{sequence_length}"
        if key in dna_client.SUPPORTED_SEQUENCE_LENGTHS:
            return dna_client.SUPPORTED_SEQUENCE_LENGTHS[key]

    fallback = {
        "2KB": 2 * 1024,
        "16KB": 16 * 1024,
        "100KB": 100 * 1024,
        "500KB": 500 * 1024,
        "1MB": 2**20,
    }
    if sequence_length not in fallback:
        raise ValueError(f"Unsupported sequence_length: {sequence_length}")
    return fallback[sequence_length]


def make_variant(row):
    return genome.Variant(
        chromosome=chrom_with_chr(row["CHROM"]),
        position=int(row["POS"]),
        reference_bases=str(row["REF"]).upper(),
        alternate_bases=str(row["ALT"]).upper(),
        name=str(row["variant_id"]),
    )


_VALID_ALLELE = re.compile(r"^[ACGTN]+$")


def split_multiallelic(df, ref_col="REF", alt_col="ALT", id_col="variant_id"):
    """Split multi-allelic rows (ALT like 'A,T') into one biallelic row per allele.

    genome.Variant accepts a single ACGTN allele only, so a VCF-style ALT with
    comma-separated alleles must be expanded. Each resulting row keeps all other
    columns and gets a unique variant_id (the allele is appended). The original
    multi-allelic ALT is preserved in ALT_multiallelic for traceability.
    """
    df = df.copy()
    alt_str = df[alt_col].astype(str)
    multi_mask = alt_str.str.contains(",", na=False)
    n_multi = int(multi_mask.sum())

    df["ALT_multiallelic"] = alt_str
    df["_alt_list"] = alt_str.str.split(",")
    out = df.explode("_alt_list", ignore_index=True)
    out[alt_col] = out["_alt_list"].astype(str).str.strip()
    out = out.drop(columns=["_alt_list"])

    # Make IDs unique only for the rows that were actually split.
    was_multi = out["ALT_multiallelic"].astype(str).str.contains(",", na=False)
    out[id_col] = out[id_col].astype(str)
    out.loc[was_multi, id_col] = out.loc[was_multi, id_col] + "__alt_" + out.loc[was_multi, alt_col]

    return out, n_multi


def drop_invalid_alleles(df, ref_col="REF", alt_col="ALT"):
    """Drop rows whose REF or ALT is not a pure ACGTN string (e.g. '*', '<DEL>', '')."""
    ref = df[ref_col].astype(str).str.upper().str.strip()
    alt = df[alt_col].astype(str).str.upper().str.strip()
    ok = ref.map(lambda s: bool(_VALID_ALLELE.match(s))) & alt.map(lambda s: bool(_VALID_ALLELE.match(s)))
    n_bad = int((~ok).sum())
    if n_bad > 0:
        bad_examples = (
            df.loc[~ok, [ref_col, alt_col]].astype(str)
            .agg(">".join, axis=1).value_counts().head(10)
        )
        print(f"[WARN] Dropping {n_bad} rows with non-ACGTN REF/ALT after splitting. Top examples:")
        print(bad_examples.to_string())
    return df[ok].copy(), n_bad


def select_recommended_scorers(args):
    """Select AlphaGenome recommended variant scorers.

    By default uses ALL recommended human-supported scorers so that, after
    tidy_scores(), we can keep every track matching the requested ontology.
    Optionally restrict with --score_output_types, e.g. ATAC DNASE CHIP_HISTONE.
    """
    all_scorers = variant_scorers.RECOMMENDED_VARIANT_SCORERS

    requested = getattr(args, "score_output_types", None)
    if requested is None or len(requested) == 0:
        selected = list(all_scorers.values())
    else:
        requested_norm = {normalize_output_type(x) for x in requested}
        selected = []
        for key, scorer in all_scorers.items():
            key_norm = normalize_output_type(key)
            scorer_text = normalize_output_type(str(scorer))
            if key_norm in requested_norm or any(x in scorer_text for x in requested_norm):
                selected.append(scorer)

        if len(selected) == 0:
            available = ", ".join(sorted(all_scorers.keys()))
            raise ValueError(
                "No recommended scorers matched --score_output_types="
                f"{requested}. Available scorer keys: {available}"
            )

    # Keep only scorers supported for human, when the package exposes support metadata.
    supported_map = getattr(variant_scorers, "SUPPORTED_ORGANISMS", None)
    if supported_map is not None:
        kept = []
        for scorer in selected:
            try:
                supported = supported_map[scorer.base_variant_scorer]
                if HUMAN_ORGANISM.value in supported:
                    kept.append(scorer)
                else:
                    print(f"[WARN] Excluding unsupported human scorer: {scorer}")
            except Exception:
                kept.append(scorer)
        selected = kept

    if len(selected) == 0:
        raise ValueError("No human-supported variant scorers selected.")

    return selected


def load_full_metadata(model):
    """Load and lightly normalize the full human output metadata once."""
    print("[INFO] Loading AlphaGenome human output metadata...")
    md = model.output_metadata(HUMAN_ORGANISM).concatenate().copy()
    for c in md.columns:
        md[c] = md[c].astype(str)
    if "ontology_curie" not in md.columns:
        raise ValueError("model output metadata does not contain ontology_curie column")
    if "output_type" not in md.columns:
        raise ValueError("model output metadata does not contain output_type column")
    md["ontology_curie_clean"] = md["ontology_curie"].astype(str).str.strip()
    md["output_type_clean"] = md["output_type"].map(normalize_output_type)
    return md


def get_metadata_for_ontologies(full_md, ontologies):
    """Return metadata rows matching any of the given ontology CURIEs."""
    keep = {str(o).strip() for o in ontologies if str(o).strip() != ""}
    sub = full_md[full_md["ontology_curie_clean"].isin(keep)].copy().reset_index(drop=True)
    if len(sub) > 0:
        print("[INFO] Ontology-matched tracks by output type:")
        print(
            sub.groupby("output_type_clean", dropna=False)
            .size()
            .reset_index(name="n_tracks")
            .sort_values(["n_tracks", "output_type_clean"], ascending=[False, True])
            .to_string(index=False)
        )
    else:
        print(f"[WARN] No metadata rows match ontologies={sorted(keep)}")
    return sub


def build_score_batches_by_track_count(ontology_md, tracks_per_batch=7, requested_output_types=None):
    """Pack output types into sequential batches of ~N ontology-matched tracks.

    score_variant() can restrict by scorer / output type, but not by individual
    metadata row within one output type. So we batch whole output types. An
    output type with more tracks than tracks_per_batch is run alone.
    """
    if ontology_md is None or ontology_md.empty:
        return pd.DataFrame(columns=["batch_index", "output_type_clean", "n_tracks", "batch_total_tracks"])

    df = ontology_md.copy()
    if requested_output_types is not None and len(requested_output_types) > 0:
        keep = {normalize_output_type(x) for x in requested_output_types}
        df = df[df["output_type_clean"].isin(keep)].copy()

    counts = (
        df.groupby("output_type_clean", dropna=False)
        .size()
        .reset_index(name="n_tracks")
        .sort_values(["n_tracks", "output_type_clean"], ascending=[False, True])
        .reset_index(drop=True)
    )

    tracks_per_batch = int(tracks_per_batch)
    if tracks_per_batch < 1:
        raise ValueError("--tracks_per_batch must be >= 1")

    batches = []
    current = []
    current_n = 0
    for _, row in counts.iterrows():
        ot = row["output_type_clean"]
        n = int(row["n_tracks"])
        if n > tracks_per_batch:
            if current:
                batches.append(current)
                current = []
                current_n = 0
            print(
                f"[WARN] Output type {ot} has {n} ontology-matched tracks (> --tracks_per_batch="
                f"{tracks_per_batch}); running it alone."
            )
            batches.append([(ot, n)])
            continue
        if current and current_n + n > tracks_per_batch:
            batches.append(current)
            current = []
            current_n = 0
        current.append((ot, n))
        current_n += n
    if current:
        batches.append(current)

    rows = []
    for bidx, batch in enumerate(batches, start=1):
        total = sum(n for _, n in batch)
        for ot, n in batch:
            rows.append({
                "batch_index": bidx,
                "output_type_clean": ot,
                "n_tracks": n,
                "batch_total_tracks": total,
                "tracks_per_batch_target": tracks_per_batch,
            })
    return pd.DataFrame(rows)


def _variant_id_to_string(x):
    """Convert genome.Variant objects from tidy_scores() back to input variant_id strings.

    tidy_scores() may return a genome.Variant in the variant_id column; those are
    unhashable and break merge/groupby. We passed name=<variant_id> when building
    the Variant, so prefer x.name.
    """
    if pd.isna(x):
        return ""
    name = getattr(x, "name", None)
    if name is not None and str(name) not in {"", "None", "nan"}:
        return str(name)
    chrom = getattr(x, "chromosome", None)
    pos = getattr(x, "position", None)
    ref = getattr(x, "reference_bases", None)
    alt = getattr(x, "alternate_bases", None)
    if chrom is not None and pos is not None and ref is not None and alt is not None:
        return f"{chrom}_{pos}_{ref}_{alt}"
    return str(x)


def normalize_score_table_variant_id(df_scores):
    df_scores = df_scores.copy()
    if "variant_id" in df_scores.columns:
        df_scores["variant_id_object_repr"] = df_scores["variant_id"].map(str)
        df_scores["variant_id"] = df_scores["variant_id"].map(_variant_id_to_string).astype(str)
    return df_scores


# MPRA-specific metadata columns to merge back onto the score table.
MPRA_META_COLS = [
    "variant_id", "MPRA_study", "disease", "rsid",
    "cellline", "cellline_original",
    "alphagenome_biosample_target", "alphagenome_ontology_curie",
    "alphagenome_match_rule", "CHROM", "POS", "REF", "ALT",
]


def add_input_metadata(df_scores, df_input):
    df_scores = normalize_score_table_variant_id(df_scores)
    meta_cols = [c for c in MPRA_META_COLS if c in df_input.columns]
    if "variant_id" in df_scores.columns and len(meta_cols) > 0:
        meta = df_input[meta_cols].copy()
        meta["variant_id"] = meta["variant_id"].astype(str)
        meta = meta.drop_duplicates("variant_id")
        df_scores = df_scores.merge(meta, on="variant_id", how="left", suffixes=("", "_input"))
    return df_scores


def filter_scores(df_scores, ontologies, assay_titles=None, output_types=None):
    df = df_scores.copy()

    if ontologies is not None and "ontology_curie" in df.columns:
        keep = {str(o).strip() for o in ontologies}
        df = df[df["ontology_curie"].astype(str).str.strip().isin(keep)].copy()

    if output_types is not None and len(output_types) > 0 and "output_type" in df.columns:
        keep_ot = {normalize_output_type(x) for x in output_types}
        df = df[df["output_type"].map(normalize_output_type).isin(keep_ot)].copy()

    if assay_titles is not None and len(assay_titles) > 0 and "Assay title" in df.columns:
        keep_assay = {str(x).strip() for x in assay_titles}
        df = df[df["Assay title"].astype(str).str.strip().isin(keep_assay)].copy()

    return df.reset_index(drop=True)


def write_ranked_outputs(df_scores, outdir, prefix, ont_tag):
    if df_scores.empty:
        print("[WARN] No score rows after filtering; ranked outputs will be empty.")
        return

    df = df_scores.copy()
    if "quantile_score" in df.columns:
        df["abs_quantile_score"] = pd.to_numeric(df["quantile_score"], errors="coerce").abs()
    if "raw_score" in df.columns:
        df["abs_raw_score"] = pd.to_numeric(df["raw_score"], errors="coerce").abs()

    rank_cols = [c for c in ["abs_quantile_score", "abs_raw_score"] if c in df.columns]
    if len(rank_cols) == 0:
        print("[WARN] Could not rank: neither quantile_score nor raw_score present.")
        return

    ranked = df.sort_values(rank_cols, ascending=[False] * len(rank_cols)).reset_index(drop=True)
    ranked_file = outdir / f"{prefix}.ranked_by_abs_quantile_score.{ont_tag}.tsv"
    ranked.to_csv(ranked_file, sep="\t", index=False)
    print("[DONE] Saved:", ranked_file)

    group_cols = [c for c in ["variant_id", "cellline_original", "MPRA_study", "disease", "output_type"]
                  if c in ranked.columns]
    if len(group_cols) > 0:
        best = ranked.groupby(group_cols, dropna=False).head(1).reset_index(drop=True)
        best_file = outdir / f"{prefix}.best_score_per_variant_output.{ont_tag}.tsv"
        best.to_csv(best_file, sep="\t", index=False)
        print("[DONE] Saved:", best_file)

    summary_group = [c for c in ["output_type", "Assay title", "biosample_name", "biosample_type"]
                     if c in ranked.columns]
    if len(summary_group) > 0:
        agg_kwargs = {"n_scores": ("variant_id", "size"), "n_variants": ("variant_id", "nunique")}
        if "abs_quantile_score" in ranked.columns:
            agg_kwargs["max_abs_quantile_score"] = ("abs_quantile_score", "max")
            agg_kwargs["median_abs_quantile_score"] = ("abs_quantile_score", "median")
        if "abs_raw_score" in ranked.columns:
            agg_kwargs["max_abs_raw_score"] = ("abs_raw_score", "max")
            agg_kwargs["median_abs_raw_score"] = ("abs_raw_score", "median")
        agg = ranked.groupby(summary_group, dropna=False).agg(**agg_kwargs).reset_index()
        if "max_abs_quantile_score" in agg.columns:
            agg = agg.sort_values("max_abs_quantile_score", ascending=False)
        summary_file = outdir / f"{prefix}.assay_score_summary.{ont_tag}.tsv"
        agg.to_csv(summary_file, sep="\t", index=False)
        print("[DONE] Saved:", summary_file)


# ============================================================
# cell-type grouping + chunking
# ============================================================

def _ontology_tag(ontologies):
    """Filename-safe tag for a group's ontology set (single CURIE in nearly all cases)."""
    onts = [str(o).strip() for o in ontologies if str(o).strip() != ""]
    if len(onts) == 1:
        return sanitize_name(onts[0])
    return "_".join(sanitize_name(o) for o in sorted(onts))


def build_celltype_groups(df, ontology_col, cellline_col, biosample_col):
    """Group variants by ORIGINAL MPRA cell line (one cell line = one group).

    Cell lines that share a matched ontology are kept separate (e.g. BLA and CE
    both map to amygdala but are distinct experiments). Each group is scored
    against its own matched ontology/biosample. A cell line's ontology value may
    contain several ';'-separated CURIEs; the union is used to filter tracks.
    """
    df = df.copy()
    if cellline_col not in df.columns:
        raise ValueError(f"Cell-line column {cellline_col!r} not found in input.")

    groups = []
    for cl, sub in df.groupby(df[cellline_col].astype(str)):
        # Collect this cell line's matched ontologies (union over rows, split on ';').
        ont_set = set()
        for val in sub[ontology_col].astype(str):
            ont_set.update(o.strip() for o in val.split(";"))
        ontologies = sorted(o for o in ont_set if o != "" and o.lower() not in {"nan", "none"})
        if len(ontologies) == 0:
            continue  # no scorable ontology for this cell line

        biosamples = (sorted(sub[biosample_col].dropna().astype(str).unique())
                      if biosample_col in sub.columns else [])
        rows = sub.drop_duplicates(subset=["variant_id"]).reset_index(drop=True)
        groups.append({
            "cellline": cl,
            "cl_tag": sanitize_name(cl),
            "ontologies": ontologies,
            "ont_tag": _ontology_tag(ontologies),
            "biosamples": biosamples,
            "rows": rows,
            "n_variants": len(rows),
        })

    groups.sort(key=lambda g: (-g["n_variants"], g["cellline"]))
    return groups


def assign_chunks(groups, n_chunks):
    """Greedily balance ontology groups across n_chunks by variant count."""
    buckets = [[] for _ in range(n_chunks)]
    totals = [0] * n_chunks
    for g in groups:  # already sorted by n_variants desc
        i = min(range(n_chunks), key=lambda k: (totals[k], k))
        buckets[i].append(g)
        totals[i] += g["n_variants"]
    return buckets


def make_chunk_plan(buckets):
    rows = []
    for ci, bucket in enumerate(buckets, start=1):
        for g in bucket:
            rows.append({
                "chunk_index": ci,
                "cellline": g["cellline"],
                "cl_tag": g["cl_tag"],
                "matched_biosample": ";".join(g["biosamples"]),
                "ontology": ";".join(g["ontologies"]),
                "ont_tag": g["ont_tag"],
                "n_variants": g["n_variants"],
            })
    plan = pd.DataFrame(rows)
    if not plan.empty:
        plan = plan.sort_values(["chunk_index", "n_variants"], ascending=[True, False]).reset_index(drop=True)
    return plan


# ============================================================
# scoring one cell-type group
# ============================================================

def score_one_celltype_group(model, group, args, full_md, sequence_length, outdir):
    cl = group["cellline"]
    cl_tag = group["cl_tag"]
    ont_tag = group["ont_tag"]
    df = group["rows"]

    # Per-group prefix so each cell line gets its own file namespace. This keeps
    # BLA and CE separate even though both map to UBERON:0001876, and matches the
    # plot-only script when run with --out_prefix "<out_prefix>.<cl_tag>".
    group_prefix = f"{args.out_prefix}.{cl_tag}"

    print("#" * 80)
    print(f"[INFO] Cell line: {cl} (tag {cl_tag})")
    print(f"[INFO] Matched biosample(s): {group['biosamples']}")
    print(f"[INFO] Matched ontology(ies): {group['ontologies']}")
    print(f"[INFO] Variants in this group: {len(df)}")

    sub_md = get_metadata_for_ontologies(full_md, group["ontologies"])
    plan = build_score_batches_by_track_count(
        ontology_md=sub_md,
        tracks_per_batch=args.tracks_per_batch,
        requested_output_types=args.score_output_types,
    )
    plan_file = outdir / f"{group_prefix}.ontology_track_batch_plan.{ont_tag}.tsv"
    plan.to_csv(plan_file, sep="\t", index=False)
    if plan.empty:
        print(f"[WARN] No ontology-matched output types for {cl} ({group['ontologies']}); skipping.")
        return pd.DataFrame(), []
    print("[DONE] Saved ontology track batch plan:", plan_file)

    num_batches = int(plan["batch_index"].max())
    all_filtered = []
    error_records = []

    for batch_index in range(1, num_batches + 1):
        output_types = sorted(
            plan.loc[plan["batch_index"] == batch_index, "output_type_clean"].dropna().unique().tolist()
        )
        if len(output_types) == 0:
            continue

        # Optional extra restriction of which output types to keep after scoring.
        if args.output_types_to_keep is None or len(args.output_types_to_keep) == 0:
            keep_output_types = output_types
        else:
            req = {normalize_output_type(x) for x in args.output_types_to_keep}
            keep_output_types = [x for x in output_types if normalize_output_type(x) in req]
        if len(keep_output_types) == 0:
            print(f"[WARN] Batch {batch_index}: nothing left after --output_types_to_keep; skipping.")
            continue

        effective_prefix = f"{group_prefix}.track_loopbatch{batch_index}of{num_batches}"

        local_args = argparse.Namespace(**vars(args))
        local_args.score_output_types = output_types
        selected_scorers = select_recommended_scorers(local_args)

        print("=" * 80)
        print(f"[INFO] {cl_tag}: internal track batch {batch_index}/{num_batches}; "
              f"output types {output_types}; retaining {keep_output_types}")

        results = []
        for i, row in df.reset_index(drop=True).iterrows():
            variant = make_variant(row)
            interval = variant.reference_interval.resize(sequence_length)
            print(f"[INFO] {cl_tag}: batch {batch_index}/{num_batches}; variant {i + 1}/{len(df)}: "
                  f"{variant.name} {variant.chromosome}:{variant.position} "
                  f"{variant.reference_bases}>{variant.alternate_bases}")
            try:
                variant_scores = model.score_variant(
                    interval=interval,
                    variant=variant,
                    variant_scorers=selected_scorers,
                    organism=HUMAN_ORGANISM,
                )
                results.append(variant_scores)
            except Exception as e:
                err = str(e)
                print(f"[ERROR] score_variant failed for {variant.name} ({cl_tag}, batch {batch_index}): {err}")
                traceback.print_exc()
                error_records.append({
                    "cellline": cl,
                    "cl_tag": cl_tag,
                    "ontology": ";".join(group["ontologies"]),
                    "score_batch_index": batch_index,
                    "score_batch_output_types": ",".join(output_types),
                    "variant_id": row["variant_id"],
                    "CHROM": row["CHROM"], "POS": row["POS"],
                    "REF": row["REF"], "ALT": row["ALT"],
                    "step": "score_variant",
                    "error": err,
                })

            if args.checkpoint_every > 0 and (i + 1) % args.checkpoint_every == 0 and len(results) > 0:
                ck_all = add_input_metadata(variant_scorers.tidy_scores(results), df)
                ck = filter_scores(ck_all, group["ontologies"], args.assay_titles, keep_output_types)
                ck["cellline"] = cl
                ck["score_batch_index"] = batch_index
                ck_file = outdir / f"{effective_prefix}.variant_scores.checkpoint.{ont_tag}.tsv"
                ck.to_csv(ck_file, sep="\t", index=False)
                print(f"[INFO] Wrote checkpoint after {i + 1} variants: {ck_file} "
                      f"({len(ck)} kept / {len(ck_all)} raw)")

        if len(results) == 0:
            print(f"[WARN] {cl_tag}: batch {batch_index}: no successful results.")
            continue

        df_scores = add_input_metadata(variant_scorers.tidy_scores(results), df)

        if args.save_all_scores:
            out_all = outdir / f"{effective_prefix}.variant_scores.ALL_TRACKS.{ont_tag}.tsv"
            df_scores.to_csv(out_all, sep="\t", index=False)
            print("[DONE] Saved unfiltered all-track scores:", out_all)

        df_filtered = filter_scores(df_scores, group["ontologies"], args.assay_titles, keep_output_types)
        df_filtered["cellline"] = cl
        df_filtered["score_batch_index"] = batch_index
        df_filtered["score_batch_output_types"] = ",".join(output_types)

        out_filtered = outdir / f"{effective_prefix}.variant_scores.{ont_tag}.tsv"
        df_filtered.to_csv(out_filtered, sep="\t", index=False)
        print(f"[DONE] Saved batch result: {out_filtered} "
              f"({len(df_filtered)} kept / {len(df_scores)} raw)")

        if not df_filtered.empty:
            all_filtered.append(df_filtered)

        del results, df_scores
        try:
            import gc
            gc.collect()
        except Exception:
            pass

    if len(all_filtered) == 0:
        print(f"[WARN] {cl_tag}: no filtered rows across batches.")
        return pd.DataFrame(), error_records

    combined = pd.concat(all_filtered, ignore_index=True).drop_duplicates().reset_index(drop=True)
    out_combined = outdir / f"{group_prefix}.variant_scores.{ont_tag}.tsv"
    combined.to_csv(out_combined, sep="\t", index=False)
    print("[DONE] Saved COMBINED filtered scores:", out_combined, f"({len(combined)} rows)")

    write_ranked_outputs(combined, outdir, group_prefix, ont_tag)
    print(f"[HINT] To plot this group, run the plot-only script with: "
          f"--out_prefix {group_prefix} --ontology {group['ontologies'][0]}")
    return combined, error_records


# ============================================================
# main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="/storage/group/dxl46/default/private/fanzhang/Projects/AlphaGenome/MPRA_kaiyue/"
                "mpra_kaiyue.formatted_for_alphagenome.tsv",
        help="Formatted MPRA TSV from 01_format_mpra_for_alphagenome.ipynb.",
    )
    parser.add_argument(
        "--outdir",
        default="/storage/group/dxl46/default/private/fanzhang/Projects/AlphaGenome/MPRA_kaiyue/scores",
        help="Absolute output directory.",
    )
    parser.add_argument("--out_prefix", default="mpra_kaiyue", help="Output prefix inside outdir.")
    parser.add_argument(
        "--sequence_length", default="1MB",
        choices=["2KB", "16KB", "100KB", "500KB", "1MB"],
        help="Sequence length around each variant for score_variant.",
    )
    parser.add_argument("--kaggle_api_token", default=None,
                        help="Optional Kaggle API token. Otherwise uses KAGGLE_API_TOKEN env/cache.")

    # Column names in the formatted MPRA table.
    parser.add_argument("--ontology_column", default="alphagenome_ontology_curie")
    parser.add_argument("--cellline_column", default="cellline_original")
    parser.add_argument("--biosample_column", default="alphagenome_biosample_target")
    parser.add_argument("--species_column", default="alphagenome_target_species")
    parser.add_argument("--use_flag_column", default="use_for_alphagenome_scoring")

    # Scoring controls.
    parser.add_argument("--score_output_types", nargs="*", default=None,
                        help="Optional output-type restriction, e.g. ATAC DNASE CHIP_HISTONE. "
                             "Default: all output types matching each variant's ontology.")
    parser.add_argument("--tracks_per_batch", type=int, default=7,
                        help="Target ontology-matched tracks per internal score batch. Default 7.")
    parser.add_argument("--assay_titles", nargs="*", default=None,
                        help="Optional assay-title filter. Default: keep all.")
    parser.add_argument("--output_types_to_keep", nargs="*", default=None,
                        help="Optional output-type filter beyond the current internal batch.")
    parser.add_argument("--save_all_scores", action="store_true",
                        help="Also save the unfiltered score table per internal batch.")
    parser.add_argument("--checkpoint_every", type=int, default=25,
                        help="Write a filtered checkpoint every N variants per batch (0 to disable).")

    # Chunking across jobs.
    parser.add_argument("--n_chunks", type=int, default=1,
                        help="Number of job chunks to split the cell-type (ontology) groups into.")
    parser.add_argument("--chunk_index", type=int, default=0,
                        help="Which chunk to run, 1-based. 0 means run ALL chunks in this process.")
    parser.add_argument("--only_ontologies", nargs="*", default=None,
                        help="Optional: restrict to these ontology CURIEs before chunking.")
    parser.add_argument("--only_celllines", nargs="*", default=None,
                        help="Optional: restrict to rows whose cellline_original is in this list.")
    parser.add_argument("--list_chunks", action="store_true",
                        help="Print the chunk plan and exit (no model load, no scoring).")

    parser.add_argument("--allow_cpu", action="store_true",
                        help="Allow running without a GPU backend (much slower).")

    args = parser.parse_args()

    if args.kaggle_api_token:
        os.environ["KAGGLE_API_TOKEN"] = args.kaggle_api_token

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Input:", args.input)
    print("[INFO] Output directory:", outdir)
    print("[INFO] Organism: human only / HOMO_SAPIENS")

    # ---- read + validate input ----
    df = pd.read_csv(args.input, sep="\t", dtype=str)
    required = ["variant_id", "CHROM", "POS", "REF", "ALT", args.ontology_column]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Input missing required columns: {missing}")

    n0 = len(df)

    # Defensive filtering (the formatted file is usually already filtered).
    if args.use_flag_column in df.columns:
        flag = df[args.use_flag_column].astype(str).str.lower()
        df = df[flag.isin(["true", "1", "yes"])].copy()
    if args.species_column in df.columns:
        df = df[df[args.species_column].astype(str).str.lower() != "mouse"].copy()
    ont_nonempty = df[args.ontology_column].astype(str).str.strip()
    df = df[(ont_nonempty != "") & (~ont_nonempty.str.lower().isin(["nan", "none"]))].copy()

    if args.only_celllines and args.cellline_column in df.columns:
        keep = {str(x) for x in args.only_celllines}
        df = df[df[args.cellline_column].astype(str).isin(keep)].copy()
    if args.only_ontologies:
        keep = {str(x).strip() for x in args.only_ontologies}
        mask = df[args.ontology_column].astype(str).apply(
            lambda s: any(o.strip() in keep for o in str(s).split(";"))
        )
        df = df[mask].copy()

    df["CHROM"] = df["CHROM"].map(chrom_with_chr)
    df["POS"] = df["POS"].astype(int)
    df["REF"] = df["REF"].astype(str).str.upper()
    df["ALT"] = df["ALT"].astype(str).str.upper()

    # Expand multi-allelic sites (ALT like "A,T") into one biallelic row each.
    n_before_split = len(df)
    df, n_multi = split_multiallelic(df)
    df["REF"] = df["REF"].astype(str).str.upper()
    df["ALT"] = df["ALT"].astype(str).str.upper()
    df, n_bad = drop_invalid_alleles(df)
    if n_multi > 0:
        print(f"[INFO] Split {n_multi} multi-allelic rows: {n_before_split} -> {len(df) + n_bad} rows.")

    # variant_id must stay unique (used as Variant name and merge key).
    dup = df["variant_id"].astype(str).duplicated(keep=False)
    if dup.any():
        df.loc[dup, "variant_id"] = (
            df.loc[dup, "variant_id"].astype(str) + "__row" + df.index[dup].astype(str)
        )
        print(f"[WARN] Made {int(dup.sum())} duplicated variant_id values unique after splitting.")

    print(f"[INFO] Rows: {n0} read -> {len(df)} scorable after filtering.")
    if len(df) == 0:
        raise RuntimeError("No scorable rows remain after filtering. Check the input columns/flags.")

    # ---- group by cell type (ontology) + chunk ----
    groups = build_celltype_groups(
        df, args.ontology_column, args.cellline_column, args.biosample_column
    )
    print(f"[INFO] Distinct cell-line groups: {len(groups)}")

    n_chunks = int(args.n_chunks)
    if n_chunks < 1:
        raise ValueError("--n_chunks must be >= 1")
    if n_chunks > len(groups):
        print(f"[WARN] --n_chunks ({n_chunks}) > number of groups ({len(groups)}); "
              "some chunks will be empty.")

    buckets = assign_chunks(groups, n_chunks)
    chunk_plan = make_chunk_plan(buckets)
    plan_file = outdir / f"{args.out_prefix}.celltype_chunk_plan.tsv"
    chunk_plan.to_csv(plan_file, sep="\t", index=False)
    print("[DONE] Saved cell-type chunk plan:", plan_file)
    print(chunk_plan.to_string(index=False))
    print(f"[INFO] Total chunks: {n_chunks}  (submit a Slurm array 1-{n_chunks})")

    if args.list_chunks:
        print("[INFO] --list_chunks set; exiting before model load.")
        return

    if args.chunk_index < 0 or args.chunk_index > n_chunks:
        raise ValueError(f"--chunk_index must be 0..{n_chunks}; got {args.chunk_index}")

    if args.chunk_index == 0:
        selected_groups = [g for bucket in buckets for g in bucket]
        print(f"[INFO] chunk_index 0: running ALL {len(selected_groups)} groups in this process.")
    else:
        selected_groups = buckets[args.chunk_index - 1]
        print(f"[INFO] Running chunk {args.chunk_index}/{n_chunks}: "
              f"{len(selected_groups)} groups, "
              f"{sum(g['n_variants'] for g in selected_groups)} variants.")
        if len(selected_groups) == 0:
            print("[WARN] This chunk is empty; nothing to do.")
            return

    # ---- load model (GPU required unless --allow_cpu) ----
    print("[INFO] Loading AlphaGenome all_folds model from Kaggle/cache...")
    model = dna_model.create_from_kaggle("all_folds")
    full_md = load_full_metadata(model)
    sequence_length = parse_sequence_length(args.sequence_length)

    all_error_records = []
    for gi, group in enumerate(selected_groups, start=1):
        print("\n" + "@" * 80)
        print(f"[INFO] Group {gi}/{len(selected_groups)} in this chunk.")
        _, errs = score_one_celltype_group(
            model=model, group=group, args=args,
            full_md=full_md, sequence_length=sequence_length, outdir=outdir,
        )
        all_error_records.extend(errs)

    if all_error_records:
        err_df = pd.DataFrame(all_error_records)
        suffix = "" if args.chunk_index == 0 else f".chunk{args.chunk_index}of{n_chunks}"
        err_file = outdir / f"{args.out_prefix}.score_error_summary{suffix}.tsv"
        err_df.to_csv(err_file, sep="\t", index=False)
        print("[DONE] Saved error summary:", err_file)

    print("[DONE] All output written under:", outdir)


if __name__ == "__main__":
    main()