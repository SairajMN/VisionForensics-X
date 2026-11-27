import time
from pathlib import Path
from typing import Any

from forensics import analyze_image_pipeline, ensure_sample_images

_BENCHMARK_CACHE: dict[str, Any] | None = None


def _compute_binary_metrics(pairs: list[tuple[int, float]], threshold: float = 50.0) -> dict[str, float]:
    tp = fp = tn = fn = 0
    for y_true, score in pairs:
        y_pred = 1 if score >= threshold else 0
        if y_true == 1 and y_pred == 1:
            tp += 1
        elif y_true == 0 and y_pred == 1:
            fp += 1
        elif y_true == 0 and y_pred == 0:
            tn += 1
        else:
            fn += 1

    total = max(1, tp + fp + tn + fn)
    acc = (tp + tn) / total
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / max(1, fp + tn)
    return {
        "accuracy": round(acc * 100, 1),
        "precision": round(prec * 100, 1),
        "recall": round(rec * 100, 1),
        "f1": round(f1 * 100, 1),
        "fpr": round(fpr * 100, 1),
    }


async def run_cross_generator_benchmark(samples_dir: Path, force_refresh: bool = False) -> dict[str, Any]:
    """Stage 8 & Section 9: Controlled Cross-Generator Generalization & Baseline Ablation Evaluation."""
    global _BENCHMARK_CACHE
    if _BENCHMARK_CACHE is not None and not force_refresh:
        return _BENCHMARK_CACHE

    t0 = time.perf_counter()
    manifest = ensure_sample_images(samples_dir)

    sample_records = []
    spatial_pairs = []
    freq_pairs = []
    fixed_pairs = []
    adaptive_pairs = []

    split_buckets: dict[str, list[tuple[int, float]]] = {
        "seen": [],
        "unseen": [],
        "manipulation": [],
    }

    for item in manifest:
        fpath = samples_dir / item["id"]
        if not fpath.exists():
            continue
        raw = fpath.read_bytes()
        rep = await analyze_image_pipeline(raw, filename=item["id"], skip_vlm=True, include_visuals=False)
        fc = rep["fusion_comparison"]
        gt = int(item["gt_label"])

        # Evaluate clean / primary benchmark splits (exclude degraded stress sample from clean accuracy)
        if item["split"] != "degraded":
            spatial_pairs.append((gt, fc["spatial_only_score"]))
            freq_pairs.append((gt, fc["frequency_only_score"]))
            fixed_pairs.append((gt, fc["fixed_baseline_score"]))
            adaptive_pairs.append((gt, fc["adaptive_score"]))
            if item["split"] in split_buckets:
                split_buckets[item["split"]].append((gt, fc["adaptive_score"]))

        sample_records.append({
            "id": item["id"],
            "title": item["title"],
            "family": item["family"],
            "split": item["split"],
            "ground_truth": "Synthetic / Edited" if gt == 1 else "Authentic Camera",
            "spatial_score": fc["spatial_only_score"],
            "frequency_score": fc["frequency_only_score"],
            "fixed_score": fc["fixed_baseline_score"],
            "adaptive_score": fc["adaptive_score"],
            "predicted_verdict": rep["verdict"],
            "uncertainty": rep["uncertainty"]["level"],
            "reliability_pct": rep["uncertainty"]["reliability_pct"],
        })

    ablation_models = [
        {
            "model": "Spatial-Only Baseline (RGB + ELA)",
            "role": "Single-Domain Baseline",
            **_compute_binary_metrics(spatial_pairs),
        },
        {
            "model": "Frequency-Only Baseline (2D FFT + 8×8 DCT)",
            "role": "Single-Domain Baseline",
            **_compute_binary_metrics(freq_pairs),
        },
        {
            "model": "Conventional Fixed-Weight Fusion",
            "role": "Static Fusion Baseline",
            **_compute_binary_metrics(fixed_pairs),
        },
        {
            "model": "VisionForensics-X (Adaptive Gated Fusion)",
            "role": "Proposed Framework",
            **_compute_binary_metrics(adaptive_pairs),
        },
    ]

    protocol_breakdown = [
        {
            "protocol": "Same-Generator Testing",
            "subset": "SDXL, Midjourney v6, Canon R5, Sony A7 IV",
            "count": len(split_buckets["seen"]),
            **_compute_binary_metrics(split_buckets["seen"]),
        },
        {
            "protocol": "Cross-Generator (Held-Out Unseen Families)",
            "subset": "Flux.1-Dev, DALL-E 3, Fujifilm X-T5",
            "count": len(split_buckets["unseen"]),
            **_compute_binary_metrics(split_buckets["unseen"]),
        },
        {
            "protocol": "Localized AI Manipulation & Inpainting",
            "subset": "Regional Object Splice & Generative Fill Edit",
            "count": len(split_buckets["manipulation"]),
            **_compute_binary_metrics(split_buckets["manipulation"]),
        },
    ]

    _BENCHMARK_CACHE = {
        "project_title": "VisionForensics-X: Cross-Generator Detection Using Spatial-Frequency Feature Fusion",
        "evaluated_count": len(sample_records),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000),
        "ablation_table": ablation_models,
        "protocols": protocol_breakdown,
        "samples": sample_records,
    }
    return _BENCHMARK_CACHE
