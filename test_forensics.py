import asyncio
from pathlib import Path

from evaluation import run_cross_generator_benchmark
from forensics import (
    analyze_image_pipeline,
    clear_account_history,
    ensure_sample_images,
    load_account_history,
    run_robustness_suite,
    save_to_account_history,
)


async def main():
    base_dir = Path(__file__).resolve().parent
    samples_dir = base_dir / "samples"
    manifest = ensure_sample_images(samples_dir)
    assert len(manifest) == 10, f"Expected 10 forensic sample images, got {len(manifest)}"

    clear_account_history(base_dir, account="mini")

    # Populate Mini account with all 10 cases including 5 visual layers (Original, Heatmap, FFT, DCT, ELA) & Adaptive Fusion
    results = {}
    for item in reversed(manifest):
        raw = (samples_dir / item["id"]).read_bytes()
        rep = await analyze_image_pipeline(raw, filename=item["id"], skip_vlm=True, include_visuals=True)
        save_to_account_history(base_dir, rep, account="mini")
        results[item["id"]] = rep
        assert len(rep["visual_layers"]) == 5, "Expected 5 visual layers (original, heatmap, fft, dct, ela)"
        assert "fusion_comparison" in rep and "gate_weights" in rep["fusion_comparison"]

    for item in manifest:
        rep = results[item["id"]]
        fc = rep["fusion_comparison"]
        print(
            f"[OK] {item['title']:<28} | {rep['verdict']:<24} | "
            f"Adaptive={fc['adaptive_score']:>5.1f}% (Fixed={fc['fixed_baseline_score']:>5.1f}%)"
        )

    # Verify Robustness Suite (Objective 4)
    rob = await run_robustness_suite((samples_dir / "ai_diffusion_synth.png").read_bytes(), "ai_diffusion_synth.png")
    assert len(rob["conditions"]) == 5
    print(f"\n[ROBUSTNESS] Stability={rob['stability_score']}% | Mean Drift=±{rob['mean_abs_drift']}% | Consistency={rob['consistency_rate']}%")

    # Verify Cross-Generator & Ablation Benchmark (Objective 1, 2 & Stage 8)
    bench = await run_cross_generator_benchmark(samples_dir, force_refresh=True)
    proposed = next(m for m in bench["ablation_table"] if m["role"] == "Proposed Framework")
    print(f"[BENCHMARK] Proposed Adaptive Fusion Accuracy={proposed['accuracy']}% | F1={proposed['f1']}% | FPR={proposed['fpr']}%")

    saved = load_account_history(base_dir, account="mini")
    assert len(saved) == 10
    print(f"[SAVED] {len(saved)} updated 5-layer forensic dossiers saved to Mini account.")


if __name__ == "__main__":
    asyncio.run(main())
