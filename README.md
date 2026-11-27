# VisionForensics-X

> **Cross-Generator Detection of AI-Generated and AI-Edited Images Using Spatial-Frequency Feature Fusion**

VisionForensics-X is an explainable, uncertainty-aware image forensics platform that detects **authentic camera photographs**, **fully AI-generated images**, and **localized AI edits (inpainting / splicing)** by fusing **Spatial RGB**, **Multi-Scale SRM Noise**, **Dual Frequency (2D FFT + 8×8 Block DCT)**, and **VLM Semantic Physics** representations.

---

## Part 1 — Plain-English Overview (For Everyone)

### What Does VisionForensics-X Do?
Modern AI image generators (Midjourney, Flux, DALL-E 3, Stable Diffusion) and AI editing tools (Generative Fill, object removal) can make synthetic photos look completely real to the naked eye.

VisionForensics-X acts like a digital darkroom microscope:
1. **Upload 1 Photo (or a Batch of up to 6)**: Drop any `JPG`, `PNG`, or `WEBP` image.
2. **Interactive Split-Curtain Inspection**: Drag the vertical divider left and right across your image to compare the original photo against 4 forensic evidence maps (**Suspicious Heatmap**, **2D FFT Grid Scan**, **8×8 Block DCT**, and **Error Level Analysis**).
3. **Clear Verdict + Reliability Check**: Tells you whether the photo is *Authentic*, *AI-Generated*, *Edited/Inpainted*, or *Uncertain (Low Quality/Compressed)*—and explains *why* in plain language.
4. **Live Robustness Stress-Test**: With one click, test how well the verdict holds up if the image is compressed like WhatsApp (`JPEG Q=45`), resized (`0.5×`), or injected with sensor noise.

```mermaid
flowchart LR
    U["Upload Photo<br/>(Single or Batch)"] --> S["Spatial + Noise Check<br/>(Textures, Edges, ELA)"]
    U --> F["Frequency Check<br/>(2D FFT + 8x8 DCT)"]
    U --> V["Semantic Check<br/>(Lighting & Shadows)"]
    S & F & V --> G["Adaptive Gate Fusion<br/>(Weighs Best Clues)"]
    G --> R["Interactive Curtain Map<br/>+ PDF/JSON Forensic Report"]
```

---

## Part 2 — Research Architecture & Methodology (MCA Synoptic Alignment)

### 5-Layer System Architecture

```mermaid
flowchart TB
    subgraph L1["Client Layer"]
        WEB["Bespoke Darkroom Workbench<br/>Split-Curtain Viewer & Batch Upload"]
        LAB["Robustness & Cross-Generator Research Lab<br/>Ablation & Perturbation Tables"]
        REP["Printable PDF & JSON Report Viewer"]
    end

    subgraph L2["Application Layer (FastAPI / Vercel Serverless)"]
        API_AN["POST /api/analyze & /api/analyze-batch"]
        API_ROB["POST /api/robustness"]
        API_BEN["GET /api/benchmark"]
        API_ACC["GET / DELETE /api/account/{id}/history"]
    end

    subgraph L3["Inference Layer (forensics.py)"]
        PRE["Stage 2: Preprocessing & Provenance<br/>Resize, Normalize, EXIF Optics & C2PA Audit"]
        SPA["Stage 3: Spatial & Multi-Scale SRM Branch<br/>Fine/Mid Gaussian Noise Residuals + Q=90 ELA"]
        FRQ["Stage 4: Dual Frequency Branch<br/>Hanning 2D FFT + Vectorized 8x8 2D DCT-II"]
        VLM["Semantic Physics Branch<br/>Groq -> OpenRouter (:free) -> OpenAI Fallback"]
        FUS["Stage 5: Adaptive Forensic Evidence Selection<br/>Dynamic Gate Weights (α_spatial, α_freq, α_noise, α_sem)"]
        DEC["Stages 6 & 7: 5-Head Decision & Localization<br/>Authenticity · Manipulation · Attribution · Uncertainty · Heatmap"]
    end

    subgraph L4["Evaluation & Persistence Layer (evaluation.py)"]
        STORE["Case Archive Store (data/accounts/mini.json + /tmp)"]
        SUITE["Stage 8: Cross-Generator & Ablation Suite<br/>Seen vs. Held-Out Unseen Generators (Flux.1, DALL-E 3)"]
    end

    L1 --> L2 --> L3 --> L4
```

### Core Research Contributions Implemented

1. **Generator-Independent Spatial-Frequency Representation (`Objective 1`, `Stages 3–4`)**:
   - **Spatial & Noise Branch**: Combines RGB channel correlation, `Q=90` Error Level Analysis (ELA), and multi-scale high-pass SRM-style residuals ($r=1.1, r=2.6$) with 16×16 patch median absolute deviation (MAD) localization.
   - **Dual Frequency Branch**: Computes both a **2D Hanning-windowed FFT** (detecting off-center upsampling grid spikes via `spike_z`) and an orthonormal **8×8 Block 2D DCT-II** ($C \cdot B \cdot C^T$, measuring low/mid/high AC band decay and block kurtosis).
2. **Adaptive Forensic Evidence Selection (`Objective 2`, `Stage 5`)**:
   - Dynamically computes input-conditioned gate weights ($\alpha_{\text{spatial}}, \alpha_{\text{frequency}}, \alpha_{\text{noise}}, \alpha_{\text{semantic}}$) and compares the **Proposed Adaptive Score** directly against a **Conventional Fixed-Weight Fusion Baseline** on every image and across the ablation table.
3. **Multi-Scale Manipulation Localization (`Objective 3`, `Stages 6–7`)**:
   - Distinguishes global synthetic generation from localized edits (object splicing, generative fill) and overlays dashed region bounding boxes + interactive split-curtain heatmaps.
4. **Controlled Robustness & Cross-Generator Evaluation (`Objective 4`, `Stage 8`)**:
   - **Robustness Stress-Tester (`/api/robustness`)**: Perturbs any image across `JPEG Q=75`, `JPEG Q=45`, `0.5× Downscale`, and `Gaussian Noise (σ=8)` to quantify score drift and consistency.
   - **Cross-Generator Benchmark (`/api/benchmark`)**: Evaluates **Same-Generator**, **Held-Out Unseen Generator Families** (`Flux.1-Dev`, `DALL-E 3`, `Fujifilm X-T5`), and **Localized Manipulation** protocols across 4 ablation models.
5. **Uncertainty-Aware Forensic Reporting (`Objective 5`, `Stage 9`)**:
   - Computes Shannon predictive entropy + degradation heuristics to flag low-reliability social-media re-encodes instead of making overconfident claims.

---

## Running Locally & Deploying on Vercel Free

### Local Setup
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env   # Add GROQ_API_KEY and/or OPENROUTER_API_KEY (optional)
.venv/bin/python test_forensics.py
.venv/bin/uvicorn app:app --reload --port 8000
```

### Vercel Hobby (Free Tier) Compatibility
- **Lightweight Pure NumPy + Pillow Math (~45 MB)**: Fits well inside Vercel's 250 MB serverless limit without heavy GPU binaries.
- **4.5 MB Payload Guard**: Browser automatically extracts raw header hints and compresses >3.6 MB camera files client-side before upload so Vercel never rejects mobile photos with `413 Payload Too Large`.
- **Time-Boxed VLM Cascade + `/tmp` Persistence**: Configured via [vercel.json](vercel.json) (`maxDuration: 30`) and [api/index.py](api/index.py).
