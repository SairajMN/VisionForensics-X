(() => {
  let activeReport = null;
  let activeFileBlob = null;
  let activeSampleId = "";
  let activeLayer = "heatmap";
  let splitPct = 55;
  let currentAccount = "mini";
  const scanHistory = [];
  let benchmarkLoaded = false;

  const uploadStage = document.getElementById("uploadStage");
  const resultStage = document.getElementById("resultStage");
  const dropzoneCard = document.getElementById("dropzoneCard");
  const fileInput = document.getElementById("fileInput");
  const chooseFileBtn = document.getElementById("chooseFileBtn");
  const scanOverlay = document.getElementById("scanOverlay");
  const scanStageTitle = document.getElementById("scanStageTitle");
  const scanStageLabel = document.getElementById("scanStageLabel");
  const scanProgressBar = document.getElementById("scanProgressBar");
  const canvasViewport = document.getElementById("canvasViewport");
  const baseImageLayer = document.getElementById("baseImageLayer");
  const overlayImageLayer = document.getElementById("overlayImageLayer");
  const curtainLine = document.getElementById("curtainLine");
  const curtainRange = document.getElementById("curtainRange");
  const curtainControlWrap = document.getElementById("curtainControlWrap");
  const curtainRightLabel = document.getElementById("curtainRightLabel");
  const bboxOverlayContainer = document.getElementById("bboxOverlayContainer");
  const heatmapOpacity = document.getElementById("heatmapOpacity");
  const opacityControlWrap = document.getElementById("opacityControlWrap");
  const toggleRegionsCheck = document.getElementById("toggleRegionsCheck");
  const lensExplainer = document.getElementById("lensExplainer");
  const samplesRow = document.getElementById("samplesRow");
  const loginDialog = document.getElementById("loginDialog");

  const LAYER_META = {
    heatmap: {
      short: "Heatmap",
      desc: "<strong>Suspicious Heatmap:</strong> Drag the vertical divider to compare the original photo (left) against warm glowing anomaly regions (right).",
    },
    fft: {
      short: "2D FFT",
      desc: "<strong>2D FFT Spectrum:</strong> Reveals periodic star-like grid spikes in the frequency domain caused by AI upsampling.",
    },
    dct: {
      short: "8×8 DCT",
      desc: "<strong>8×8 Block DCT Map:</strong> Visualizes Discrete Cosine Transform high-frequency block energy across the image.",
    },
    ela: {
      short: "ELA Map",
      desc: "<strong>Error Level Analysis (ELA):</strong> Highlights regions saved at a different compression level—such as spliced or inpainted objects.",
    },
    original: {
      short: "Original",
      desc: "<strong>Original Photo:</strong> Viewing the unedited input image without forensic overlays.",
    },
  };

  // --- Auto-hiding header fallback where CSS scroll-state isn't supported ---
  if (!window.CSS?.supports?.("container-type", "scroll-state")) {
    const bar = document.querySelector(".topbar");
    let lastY = window.scrollY;
    window.addEventListener(
      "scroll",
      () => {
        const maxScroll = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
        const y = Math.max(0, Math.min(window.scrollY, maxScroll));
        if (y === lastY) return;
        bar?.classList.toggle("is-hidden", y > lastY && y > (bar.offsetHeight || 56));
        lastY = y;
      },
      { passive: true }
    );
  }

  // --- Dialog top-layer animation & light-dismiss fallbacks ---
  let supportsDisplayTransition;
  function canTransitionDisplay() {
    if (supportsDisplayTransition !== undefined) return supportsDisplayTransition;
    if (!window.CSS?.supports?.("transition-behavior", "allow-discrete") || !document.body) return false;
    const probe = document.createElement("div");
    probe.style.cssText = "transition: display 1s allow-discrete !important; display: block;";
    document.body.appendChild(probe);
    getComputedStyle(probe).display;
    probe.style.display = "none";
    supportsDisplayTransition = getComputedStyle(probe).display === "block";
    probe.remove();
    return supportsDisplayTransition;
  }

  function supportsTopLayerExit() {
    return window.CSS?.supports?.("overlay", "auto") && canTransitionDisplay();
  }

  async function closeTopLayer(element) {
    if (!supportsTopLayerExit()) {
      element.setAttribute("data-closing", "");
      const animations = element.getAnimations({ subtree: true });
      if (animations.length > 0) {
        await Promise.race([
          Promise.allSettled(animations.map((a) => a.finished)),
          new Promise((r) => setTimeout(r, 1500)),
        ]);
      }
      if (!element.hasAttribute("data-closing")) return;
      element.removeAttribute("data-closing");
    }
    element.close();
  }

  if (loginDialog) {
    loginDialog.addEventListener("cancel", (e) => {
      e.preventDefault();
      closeTopLayer(loginDialog);
    });
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      loginDialog.addEventListener("click", (e) => {
        if (e.target !== loginDialog) return;
        const r = loginDialog.getBoundingClientRect();
        if (r.top <= e.clientY && e.clientY <= r.bottom && r.left <= e.clientX && e.clientX <= r.right) return;
        closeTopLayer(loginDialog);
      });
    }
  }

  // --- Interactive Split-Curtain Pointer & Touch Dragging ---
  function setSplitPosition(pct) {
    splitPct = Math.max(0, Math.min(100, Number(pct)));
    canvasViewport.style.setProperty("--split-pct", `${splitPct}%`);
    curtainRange.value = String(Math.round(splitPct));
  }

  let draggingCurtain = false;
  function updateCurtainFromClientX(clientX) {
    if (activeLayer === "original") return;
    const rect = canvasViewport.getBoundingClientRect();
    if (!rect.width) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPosition(pct);
  }

  canvasViewport.addEventListener("pointerdown", (e) => {
    if (activeLayer === "original") return;
    draggingCurtain = true;
    canvasViewport.setPointerCapture?.(e.pointerId);
    updateCurtainFromClientX(e.clientX);
  });
  canvasViewport.addEventListener("pointermove", (e) => {
    if (draggingCurtain) updateCurtainFromClientX(e.clientX);
  });
  canvasViewport.addEventListener("pointerup", () => {
    draggingCurtain = false;
  });
  canvasViewport.addEventListener("pointercancel", () => {
    draggingCurtain = false;
  });
  curtainRange.addEventListener("input", (e) => setSplitPosition(e.target.value));

  // --- Vercel Free 4.5 MB Safe Client Pre-flight ---
  async function prepareVercelSafeFile(file) {
    const MAX_VERCEL_BYTES = 3.6 * 1024 * 1024;
    if (file.size <= MAX_VERCEL_BYTES) {
      return { blob: file, filename: file.name, headerHint: "" };
    }
    // Preserve raw container ASCII signatures before browser canvas downscale
    const headBuf = await file.slice(0, 32768).arrayBuffer();
    const headStr = new TextDecoder("latin1").decode(headBuf).toLowerCase();
    const hints = [];
    for (const kw of ["canon", "nikon", "sony", "fujifilm", "apple", "samsung", "midjourney", "stable diffusion", "comfyui", "dall-e", "flux", "c2pa", "synthid"]) {
      if (headStr.includes(kw)) hints.push(kw);
    }
    if (headStr.includes("exif")) hints.push("optical_exif:true");

    const bitmap = await createImageBitmap(file);
    const scale = Math.min(1, 1920 / Math.max(bitmap.width, bitmap.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(bitmap.width * scale);
    canvas.height = Math.round(bitmap.height * scale);
    const ctx = canvas.getContext("2d");
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    const compressedBlob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.91));
    return {
      blob: compressedBlob || file,
      filename: file.name,
      headerHint: hints.join(" "),
    };
  }

  // --- Human-Readable Verdict Formatter ---
  function formatVerdictPresentation(report) {
    const v = report.verdict || "";
    const synth = report.synthetic_probability ?? 50;
    const auth = report.authenticity_score ?? (100 - synth);

    if (v === "Authentic Photograph") {
      return {
        cls: "verdict-real",
        pill: "✓ Authentic Photograph",
        title: "Likely a Real Camera Photo",
        summary: `Natural optical sensor grain, consistent DCT/FFT frequency decay, and coherent scene physics (${auth}% authenticity score).`,
        meterText: `${auth}% Authentic`,
      };
    }
    if (v.includes("Edited")) {
      return {
        cls: "verdict-edited",
        pill: "◆ Localized Manipulation",
        title: "Edited or Inpainted Photo",
        summary: "Patch-level Error Level Analysis (ELA) and SRM noise residuals diverge in localized areas—indicating object splicing or AI generative fill.",
        meterText: `${synth}% Manipulation Prob.`,
      };
    }
    if (v === "AI-Generated") {
      return {
        cls: "verdict-ai",
        pill: "▲ AI-Generated",
        title: "Likely Created by AI",
        summary: `Detected synthetic spatial-frequency signatures and non-optical micro-texture distribution (${synth}% synthetic probability).`,
        meterText: `${synth}% Synthetic Prob.`,
      };
    }
    return {
      cls: "verdict-edited",
      pill: "? Uncertain / Degraded",
      title: "Uncertain (Low Quality / Recompressed)",
      summary: "Heavy compression or low resolution attenuated high-frequency forensic signals; treat as inconclusive screening.",
      meterText: `${synth}% Borderline`,
    };
  }

  // --- Engine Status ---
  async function refreshEngineStatus() {
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      const dot = document.getElementById("engineStatusDot");
      const text = document.getElementById("engineStatusText");
      const groqEl = document.getElementById("groqStatusBadge");
      const orEl = document.getElementById("openrouterStatusBadge");
      const oaiEl = document.getElementById("openaiStatusBadge");

      const hasVlm = data.groq_configured || data.openrouter_configured || data.openai_configured;
      text.textContent = hasVlm ? "VLM + FFT/DCT Ready" : "FFT/DCT Signal Core";
      dot.classList.toggle("warn", !hasVlm);

      if (groqEl) {
        groqEl.textContent = data.groq_configured ? "Active" : "Unset";
        groqEl.className = data.groq_configured ? "ok" : "warn";
      }
      if (orEl) {
        orEl.textContent = data.openrouter_configured ? "Active" : "Unset";
        orEl.className = data.openrouter_configured ? "ok" : "warn";
      }
      if (oaiEl) {
        oaiEl.textContent = data.openai_configured ? "Active" : "Optional";
        oaiEl.className = data.openai_configured ? "ok" : "warn";
      }
    } catch {
      document.getElementById("engineStatusText").textContent = "Signal Core";
    }
  }

  // --- Load 10 Calibrated Samples (into Inspect + How It Works tabs) ---
  async function loadSamples() {
    try {
      const res = await fetch("/api/samples");
      const { samples } = await res.json();
      const guideRow = document.getElementById("guideSamplesRow");
      const targets = [samplesRow, guideRow].filter(Boolean);
      targets.forEach((t) => {
        t.innerHTML = "";
      });

      samples.forEach((s, idx) => {
        const numStr = String(idx + 1).padStart(2, "0");
        const cleanTitle = s.title.replace(/^\d+\s*·\s*/, "");
        targets.forEach((container) => {
          const card = document.createElement("button");
          card.type = "button";
          card.className = "sample-card pressable";
          card.dataset.sampleId = s.id;
          card.innerHTML = `
            <span class="sample-num-pill">#${numStr}</span>
            <img src="${s.url}" alt="${cleanTitle}" loading="lazy" />
            <div class="sample-card-overlay">
              <span class="sample-card-tag">${s.tag}</span>
              <span class="sample-card-title">${cleanTitle}</span>
            </div>
          `;
          card.addEventListener("click", () => runSampleAnalysis(s.id));
          container.appendChild(card);
        });
      });
    } catch (err) {
      console.error("Failed loading samples:", err);
    }
  }

  // --- Animated 5-Stage Synoptic Stepper ---
  function startPipelineAnimation() {
    switchMode("inspect");
    uploadStage.classList.remove("hidden");
    resultStage.classList.add("hidden");
    scanOverlay.classList.remove("hidden");

    const stages = [
      { pct: 20, title: "Stage 1: Preprocessing & Validation", desc: "Checking file integrity & EXIF / C2PA provenance…" },
      { pct: 42, title: "Stage 2: Spatial & Multi-Scale SRM Branch", desc: "Extracting RGB texture coherence & noise residuals…" },
      { pct: 64, title: "Stage 3: 2D FFT & 8×8 DCT Frequency Branch", desc: "Scanning for periodic upsampling grids & DCT decay…" },
      { pct: 82, title: "Stage 4: Adaptive Evidence Selection", desc: "Computing dynamic spatial-frequency gate weights…" },
      { pct: 94, title: "Stage 5: 5-Head Decision & Heatmap", desc: "Synthesizing authenticity, attribution & uncertainty…" },
    ];

    const nodes = document.querySelectorAll("#pipelineStepper .p-node");
    const applyStep = (idx) => {
      scanProgressBar.value = stages[idx].pct;
      scanStageTitle.textContent = stages[idx].title;
      scanStageLabel.textContent = stages[idx].desc;
      nodes.forEach((n, i) => {
        n.classList.toggle("done", i < idx);
        n.classList.toggle("active", i === idx);
      });
    };

    let stepIdx = 0;
    applyStep(0);
    const timer = setInterval(() => {
      stepIdx += 1;
      if (stepIdx < stages.length) applyStep(stepIdx);
    }, 280);

    return () => {
      clearInterval(timer);
      scanOverlay.classList.add("hidden");
    };
  }

  // --- Single & Batch Image Analysis ---
  async function handleFilesSelected(fileList) {
    const files = Array.from(fileList || []).filter((f) => f.type.startsWith("image/"));
    if (!files.length) {
      alert("Please upload still image files (JPG, PNG, WEBP). Video files are disabled.");
      return;
    }

    if (files.length > 1) {
      const stopAnim = startPipelineAnimation();
      try {
        const formData = new FormData();
        for (const f of files.slice(0, 6)) {
          const prepped = await prepareVercelSafeFile(f);
          formData.append("files", prepped.blob, prepped.filename);
        }
        const res = await fetch(`/api/analyze-batch?account=${encodeURIComponent(currentAccount)}`, {
          method: "POST",
          body: formData,
        });
        if (!res.ok) throw new Error("Batch analysis failed.");
        const data = await res.json();
        stopAnim();
        activeFileBlob = files[0];
        activeSampleId = "";
        renderBatchStrip(data.results || []);
        if (data.results?.[0]) renderForensicReport(data.results[0], false);
      } catch (err) {
        stopAnim();
        alert(err.message || "Batch screening failed.");
      }
      return;
    }

    document.getElementById("batchStrip").classList.add("hidden");
    const file = files[0];
    const stopAnim = startPipelineAnimation();
    try {
      const prepped = await prepareVercelSafeFile(file);
      activeFileBlob = prepped.blob;
      activeSampleId = "";
      const formData = new FormData();
      formData.append("file", prepped.blob, prepped.filename);
      formData.append("header_hint", prepped.headerHint);

      const res = await fetch(`/api/analyze?account=${encodeURIComponent(currentAccount)}`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Analysis failed" }));
        throw new Error(err.detail || "Analysis failed");
      }
      const report = await res.json();
      stopAnim();
      renderForensicReport(report, true);
    } catch (err) {
      stopAnim();
      alert(err.message || "Could not analyze image.");
    }
  }

  function renderBatchStrip(results) {
    const strip = document.getElementById("batchStrip");
    const container = document.getElementById("batchPills");
    if (!results.length) {
      strip.classList.add("hidden");
      return;
    }
    strip.classList.remove("hidden");
    container.innerHTML = "";
    results.forEach((rep, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `batch-pill pressable ${i === 0 ? "active" : ""}`;
      btn.textContent = `${rep.filename} (${rep.synthetic_probability}%)`;
      btn.addEventListener("click", () => {
        container.querySelectorAll(".batch-pill").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        renderForensicReport(rep, false);
      });
      container.appendChild(btn);
    });
  }

  async function runSampleAnalysis(sampleId) {
    document.getElementById("batchStrip").classList.add("hidden");
    const stopAnim = startPipelineAnimation();
    try {
      const res = await fetch(`/api/analyze-sample/${encodeURIComponent(sampleId)}?account=${encodeURIComponent(currentAccount)}`, {
        method: "POST",
      });
      if (!res.ok) throw new Error("Sample analysis failed.");
      const report = await res.json();
      activeSampleId = sampleId;
      activeFileBlob = null;
      stopAnim();
      renderForensicReport(report, true);
    } catch (err) {
      stopAnim();
      alert(err.message);
    }
  }

  function renderForensicReport(report, clearBatch) {
    activeReport = report;
    if (clearBatch) document.getElementById("batchStrip").classList.add("hidden");

    if (!scanHistory.some((h) => h.report_id === report.report_id && h.filename === report.filename)) {
      scanHistory.unshift(report);
      updateArchiveUI();
    }

    switchMode("inspect");
    uploadStage.classList.add("hidden");
    resultStage.classList.remove("hidden");
    window.scrollTo({ top: 0, behavior: "smooth" });

    document.getElementById("activeFileName").textContent = report.filename;
    document.querySelectorAll(".sample-card").forEach((c) => {
      c.classList.toggle("active-sample", c.dataset.sampleId === report.filename);
    });
    baseImageLayer.src = report.visual_layers.original;
    applyVisualLayer(activeLayer);
    setSplitPosition(splitPct);
    renderBoundingBoxes(report.suspicious_regions || []);

    // Verdict & Uncertainty
    const vp = formatVerdictPresentation(report);
    const banner = document.getElementById("verdictBanner");
    banner.className = `verdict-box ${vp.cls}`;
    document.getElementById("verdictPill").textContent = vp.pill;
    document.getElementById("verdictLabel").textContent = vp.title;
    document.getElementById("verdictPlainText").textContent = vp.summary;
    document.getElementById("synthProbNum").textContent = vp.meterText;
    document.getElementById("verdictMeterFill").style.width = `${Math.min(100, Math.max(4, report.synthetic_probability))}%`;
    document.getElementById("uncertaintyBadge").textContent = `${report.uncertainty.level} · ${report.uncertainty.reliability_pct}%`;

    // Evidence Prose & Bullets
    const bs = report.branch_scores || {};
    document.getElementById("activeVlmBadge").textContent = bs.vlm_active ? bs.vlm_provider : "FFT + DCT + SRM";
    document.getElementById("vlmReasoningText").textContent = report.vlm_reasoning || "Evaluated via Spatial-Frequency Fusion.";

    const findingsList = document.getElementById("findingsList");
    findingsList.innerHTML = "";
    (report.findings || []).forEach((f) => {
      const li = document.createElement("li");
      li.textContent = f;
      findingsList.appendChild(li);
    });

    // Adaptive Evidence Selection (Objective 2)
    const fc = report.fusion_comparison || {};
    const gw = fc.gate_weights || { spatial: 28, frequency: 28, noise: 24, semantic: 20 };
    document.getElementById("fusionCompareTag").textContent =
      fc.fixed_baseline_score !== undefined
        ? `Adaptive ${fc.adaptive_score}% vs Fixed ${fc.fixed_baseline_score}%`
        : "Dynamic Gate";
    document.getElementById("gateRationaleText").textContent =
      fc.gate_rationale || "Dynamic gate weights computed from resolution, spectral periodicity, and patch variance.";

    document.getElementById("gateSpatialWeight").textContent = `(α=${gw.spatial}%)`;
    document.getElementById("gateFreqWeight").textContent = `(α=${gw.frequency}%)`;
    document.getElementById("gateNoiseWeight").textContent = `(α=${gw.noise}%)`;
    document.getElementById("gateSemWeight").textContent = `(α=${gw.semantic}%)`;

    setBar("Spatial", bs.spatial ?? 50);
    setBar("Freq", bs.frequency ?? 50);
    setBar("Noise", bs.noise ?? bs.spatial ?? 50);
    setBar("Vlm", bs.vlm ?? report.synthetic_probability);

    // Attribution & Radial Curve
    const attrList = document.getElementById("attributionList");
    attrList.innerHTML = "";
    (report.attribution || []).forEach((item) => {
      const row = document.createElement("div");
      row.className = "attr-row";
      row.innerHTML = `<span>${item.family}</span><strong class="mono-num">${item.probability}%</strong>`;
      attrList.appendChild(row);
    });

    renderRadialChart(report.radial_spectrum || []);

    document.getElementById("resReportId").textContent = report.report_id;
    document.getElementById("resDims").textContent = report.dimensions;
    document.getElementById("resFormat").textContent = `${report.format} · ${report.file_size_kb} KB`;
    document.getElementById("resLatency").textContent = `${report.elapsed_ms} ms`;
  }

  function setBar(suffix, val) {
    const v = Math.round(Number(val) * 10) / 10;
    const numEl = document.getElementById(`score${suffix}`);
    const fillEl = document.getElementById(`fill${suffix}`);
    if (numEl) numEl.textContent = `${v}%`;
    if (fillEl) fillEl.style.width = `${Math.min(100, Math.max(4, v))}%`;
  }

  function applyVisualLayer(layerName) {
    // Fallback if older archived item lacks dct layer
    if (layerName === "dct" && activeReport && !activeReport.visual_layers?.dct) {
      layerName = "fft";
    }
    activeLayer = layerName;
    document.querySelectorAll(".layer-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.layer === layerName);
    });
    const meta = LAYER_META[layerName] || LAYER_META.heatmap;
    lensExplainer.innerHTML = meta.desc;
    curtainRightLabel.textContent = meta.short;

    if (!activeReport) return;
    if (layerName === "original") {
      overlayImageLayer.style.opacity = "0";
      curtainLine.classList.add("hidden");
      curtainControlWrap.classList.add("hidden");
      opacityControlWrap.classList.add("hidden");
    } else {
      overlayImageLayer.src = activeReport.visual_layers[layerName] || activeReport.visual_layers.heatmap;
      overlayImageLayer.style.opacity = String(Number(heatmapOpacity.value) / 100);
      curtainLine.classList.remove("hidden");
      curtainControlWrap.classList.remove("hidden");
      opacityControlWrap.classList.remove("hidden");
    }
  }

  function renderBoundingBoxes(regions) {
    bboxOverlayContainer.innerHTML = "";
    if (!toggleRegionsCheck.checked) return;
    regions.forEach((r, idx) => {
      const box = document.createElement("div");
      box.className = "Forensic-bbox";
      box.style.left = `${r.x_pct}%`;
      box.style.top = `${r.y_pct}%`;
      box.style.width = `${r.w_pct}%`;
      box.style.height = `${r.h_pct}%`;
      box.textContent = `R${idx + 1} · ${r.intensity}%`;
      box.title = r.reason;
      bboxOverlayContainer.appendChild(box);
    });
  }

  function renderRadialChart(profile) {
    const svg = document.getElementById("radialSpectrumSvg");
    if (!svg || !profile.length) return;
    const w = 600, h = 120, pad = 16;
    const pts = profile.map((v, i) => {
      const x = pad + (i / (profile.length - 1)) * (w - pad * 2);
      const y = h - pad - v * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    svg.innerHTML = `
      <polygon points="${pad},${h - pad} ${pts.join(" ")} ${w - pad},${h - pad}" fill="rgba(59, 130, 246, 0.16)" />
      <polyline fill="none" stroke="#f3f4f6" stroke-width="2" points="${pts.join(" ")}" />
    `;
  }

  // --- Research & Robustness Lab Loaders ---
  async function loadBenchmarkData(force = false) {
    try {
      const res = await fetch(`/api/benchmark?refresh=${force ? "true" : "false"}`);
      if (!res.ok) return;
      const data = await res.json();
      benchmarkLoaded = true;

      const abBody = document.getElementById("ablationTableBody");
      abBody.innerHTML = "";
      (data.ablation_table || []).forEach((row) => {
        const isProposed = row.role === "Proposed Framework";
        const tr = document.createElement("tr");
        if (isProposed) tr.className = "highlight-row";
        tr.innerHTML = `
          <th>${row.model}</th>
          <td class="mono-num">${row.accuracy}%</td>
          <td class="mono-num">${row.precision}%</td>
          <td class="mono-num">${row.recall}%</td>
          <td class="mono-num"><strong>${row.f1}%</strong></td>
          <td class="mono-num">${row.fpr}%</td>
        `;
        abBody.appendChild(tr);
      });

      const prBody = document.getElementById("protocolTableBody");
      prBody.innerHTML = "";
      (data.protocols || []).forEach((p) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <th>${p.protocol}</th>
          <td>${p.subset}</td>
          <td class="mono-num">${p.accuracy}%</td>
          <td class="mono-num"><strong>${p.f1}%</strong></td>
        `;
        prBody.appendChild(tr);
      });
    } catch (err) {
      console.error("Benchmark load error:", err);
    }
  }

  async function runRobustnessTest({ sampleId = "", fileBlob = null, filename = "" } = {}) {
    switchMode("research");
    const tbody = document.getElementById("robustnessTableBody");
    tbody.innerHTML = `<tr><th colspan="6">Running JPEG Q75, Q45, 0.5× Downscale &amp; Gaussian Noise (σ=8) perturbations…</th></tr>`;

    try {
      let res;
      if (fileBlob) {
        const fd = new FormData();
        fd.append("file", fileBlob, filename || "active_image.jpg");
        res = await fetch("/api/robustness", { method: "POST", body: fd });
      } else {
        const targetSample = sampleId || document.getElementById("robustnessSampleSelect").value;
        res = await fetch(`/api/robustness?sample_id=${encodeURIComponent(targetSample)}`, { method: "POST" });
      }
      if (!res.ok) throw new Error("Robustness test failed.");
      const data = await res.json();

      document.getElementById("robTargetName").textContent = data.filename;
      document.getElementById("robStabilityVal").textContent = `${data.stability_score}%`;
      document.getElementById("robDriftVal").textContent = `±${data.mean_abs_drift}%`;
      document.getElementById("robConsistencyVal").textContent = `${data.consistency_rate}%`;

      tbody.innerHTML = "";
      (data.conditions || []).forEach((c, idx) => {
        const tr = document.createElement("tr");
        if (idx === 0) tr.className = "highlight-row";
        const driftStr = c.drift > 0 ? `+${c.drift}%` : `${c.drift}%`;
        tr.innerHTML = `
          <th>${c.condition}</th>
          <td class="mono-num"><strong>${c.adaptive_prob}%</strong></td>
          <td class="mono-num">${c.fixed_prob}%</td>
          <td class="mono-num">${idx === 0 ? "Baseline" : driftStr}</td>
          <td class="mono-num">${c.reliability_pct}%</td>
          <td>${c.verdict}</td>
        `;
        tbody.appendChild(tr);
      });
    } catch (err) {
      tbody.innerHTML = `<tr><th colspan="6">${err.message || "Could not complete robustness test."}</th></tr>`;
    }
  }

  // --- Saved Case Archive ---
  async function loadAccountHistory() {
    try {
      const res = await fetch(`/api/account/${encodeURIComponent(currentAccount)}/history`);
      if (!res.ok) return;
      const data = await res.json();
      scanHistory.length = 0;
      (data.history || []).forEach((item) => scanHistory.push(item));
      updateArchiveUI();
    } catch (err) {
      console.error("History load error:", err);
    }
  }

  function updateArchiveUI() {
    document.getElementById("historyCountBadge").textContent = String(scanHistory.length);
    const container = document.getElementById("historyListContainer");
    if (!scanHistory.length) {
      container.innerHTML = `<div class="empty-state">No saved inspections under ${currentAccount.toUpperCase()} yet.</div>`;
      return;
    }
    container.innerHTML = "";
    scanHistory.forEach((item) => {
      const vp = formatVerdictPresentation(item);
      const card = document.createElement("button");
      card.type = "button";
      card.className = "history-item pressable";
      const thumb = item.visual_layers?.heatmap || item.visual_layers?.original || "";
      card.innerHTML = `
        ${thumb ? `<img src="${thumb}" alt="${item.filename}" style="width:100%;height:128px;object-fit:cover;border-radius:6px;margin-bottom:0.55rem;" />` : ""}
        <div style="font-size:0.82rem;font-weight:600;color:#f3f4f6;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${item.filename}</div>
        <div style="font-family:var(--font-mono);font-size:0.7rem;color:#9ca3af;margin-top:0.2rem;">${vp.pill} · ${vp.meterText}</div>
      `;
      card.addEventListener("click", () => {
        activeSampleId = item.filename;
        activeFileBlob = null;
        renderForensicReport(item, true);
      });
      container.appendChild(card);
    });
  }

  function showUploadHome() {
    switchMode("inspect");
    resultStage.classList.add("hidden");
    uploadStage.classList.remove("hidden");
    fileInput.value = "";
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function switchMode(modeName) {
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      const active = btn.dataset.view === modeName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".mode-view").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${modeName}`);
    });
    if (modeName === "research" && !benchmarkLoaded) {
      loadBenchmarkData(false);
      runRobustnessTest({ sampleId: document.getElementById("robustnessSampleSelect").value });
    }
  }

  function downloadJsonReport() {
    if (!activeReport) return;
    const blob = new Blob([JSON.stringify(activeReport, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${activeReport.report_id}_${activeReport.filename}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  // --- Wire Events ---
  document.getElementById("brandHomeLink").addEventListener("click", (e) => {
    e.preventDefault();
    showUploadHome();
  });

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchMode(btn.dataset.view));
  });

  chooseFileBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });

  document.getElementById("quickDemoBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    runSampleAnalysis("inpainted_region_edit.jpg");
  });

  dropzoneCard.addEventListener("click", () => fileInput.click());
  dropzoneCard.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files?.length) handleFilesSelected(e.target.files);
  });

  dropzoneCard.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzoneCard.classList.add("drag-over");
  });
  dropzoneCard.addEventListener("dragleave", () => dropzoneCard.classList.remove("drag-over"));
  dropzoneCard.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzoneCard.classList.remove("drag-over");
    if (e.dataTransfer.files?.length) handleFilesSelected(e.dataTransfer.files);
  });

  document.getElementById("newScanBtn").addEventListener("click", showUploadHome);
  document.getElementById("checkAnotherBtn2").addEventListener("click", showUploadHome);

  document.querySelectorAll(".layer-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyVisualLayer(btn.dataset.layer));
  });

  heatmapOpacity.addEventListener("input", () => {
    if (activeLayer !== "original") {
      overlayImageLayer.style.opacity = String(Number(heatmapOpacity.value) / 100);
    }
  });

  toggleRegionsCheck.addEventListener("change", () => {
    if (activeReport) renderBoundingBoxes(activeReport.suspicious_regions || []);
  });

  document.getElementById("runRobustnessOnActiveBtn").addEventListener("click", () => {
    if (!benchmarkLoaded) loadBenchmarkData(false);
    if (activeFileBlob) {
      runRobustnessTest({ fileBlob: activeFileBlob, filename: activeReport?.filename || "uploaded.jpg" });
    } else {
      runRobustnessTest({ sampleId: activeSampleId || activeReport?.filename || "ai_diffusion_synth.png" });
    }
  });

  document.getElementById("runRobustnessSampleBtn").addEventListener("click", () => {
    runRobustnessTest({ sampleId: document.getElementById("robustnessSampleSelect").value });
  });

  document.getElementById("refreshBenchmarkBtn").addEventListener("click", () => {
    loadBenchmarkData(true);
    runRobustnessTest({ sampleId: document.getElementById("robustnessSampleSelect").value });
  });

  document.getElementById("exportJsonBtn").addEventListener("click", downloadJsonReport);
  document.getElementById("exportPdfBtn").addEventListener("click", () => window.print());

  document.getElementById("clearHistoryBtn").addEventListener("click", async () => {
    await fetch(`/api/account/${encodeURIComponent(currentAccount)}/history`, { method: "DELETE" });
    scanHistory.length = 0;
    updateArchiveUI();
  });

  document.getElementById("refreshEnvBtn").addEventListener("click", refreshEngineStatus);

  document.getElementById("openLoginBtn").addEventListener("click", () => loginDialog.showModal());
  document.getElementById("closeLoginBtn").addEventListener("click", () => closeTopLayer(loginDialog));
  document.getElementById("loginForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const email = document.getElementById("loginEmail").value.trim() || "mini@visionforensics.ai";
    const namePart = email.split("@")[0].replace(/[^a-zA-Z0-9]/g, "") || "Mini";
    currentAccount = namePart.toLowerCase();
    const formatted = namePart.charAt(0).toUpperCase() + namePart.slice(1, 12);
    document.getElementById("userNameDisplay").textContent = formatted;
    document.getElementById("userAvatarBadge").textContent = formatted.charAt(0).toUpperCase();
    loadAccountHistory();
    closeTopLayer(loginDialog);
  });

  const toggleMotionBtn = document.getElementById("toggleGuideMotionBtn");
  const guideShell = document.getElementById("guideShell");
  if (toggleMotionBtn && guideShell) {
    toggleMotionBtn.addEventListener("click", () => {
      const paused = guideShell.classList.toggle("guide-paused");
      toggleMotionBtn.textContent = paused ? "Play Motion" : "Pause Motion";
    });
  }

  const jumpLabBtn = document.getElementById("jumpToLabFromGuideBtn");
  if (jumpLabBtn) {
    jumpLabBtn.addEventListener("click", () => {
      switchMode("research");
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  }

  refreshEngineStatus();
  loadSamples();
  loadAccountHistory();
})();
