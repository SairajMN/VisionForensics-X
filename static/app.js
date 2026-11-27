(() => {
  let activeReport = null;
  let activeLayer = "heatmap";
  let currentAccount = "mini";
  const scanHistory = [];

  const introBlock = document.getElementById("introBlock");
  const uploadStage = document.getElementById("uploadStage");
  const resultStage = document.getElementById("resultStage");
  const dropzoneCard = document.getElementById("dropzoneCard");
  const fileInput = document.getElementById("fileInput");
  const chooseFileBtn = document.getElementById("chooseFileBtn");
  const scanOverlay = document.getElementById("scanOverlay");
  const scanStageTitle = document.getElementById("scanStageTitle");
  const scanStageLabel = document.getElementById("scanStageLabel");
  const scanProgressBar = document.getElementById("scanProgressBar");
  const baseImageLayer = document.getElementById("baseImageLayer");
  const overlayImageLayer = document.getElementById("overlayImageLayer");
  const bboxOverlayContainer = document.getElementById("bboxOverlayContainer");
  const heatmapOpacity = document.getElementById("heatmapOpacity");
  const opacityControlWrap = document.getElementById("opacityControlWrap");
  const toggleRegionsCheck = document.getElementById("toggleRegionsCheck");
  const lensExplainer = document.getElementById("lensExplainer");
  const samplesRow = document.getElementById("samplesRow");
  const loginDialog = document.getElementById("loginDialog");

  const LENS_EXPLANATIONS = {
    heatmap: "<strong>What you're seeing:</strong> Warm glowing spots (orange/yellow) point to areas that look edited or artificially smooth.",
    original: "<strong>What you're seeing:</strong> Your uploaded photo as-is, with no forensic overlays.",
    ela: "<strong>What you're seeing:</strong> Resaves the image to spot pasted objects—areas that glow brighter than their surroundings may have been edited in.",
    fft: "<strong>What you're seeing:</strong> A hidden pattern scan. Real photos look like soft clouds; AI generators often leave bright star-like dots or grid lines.",
  };

  // --- Scroll-state fallback for auto-hiding topbar (content-first-noise-reduction) ---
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

  // --- Dialog top-layer exit & light-dismiss fallbacks ---
  let supportsDisplayTransition;
  function canTransitionDisplay() {
    if (supportsDisplayTransition !== undefined) return supportsDisplayTransition;
    if (!window.CSS?.supports?.("transition-behavior", "allow-discrete") || !document.body) {
      return false;
    }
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
          new Promise((r) => setTimeout(r, 2000)),
        ]);
      }
      if (!element.hasAttribute("data-closing")) return;
      element.removeAttribute("data-closing");
    }
    element.close();
  }

  if (loginDialog) {
    loginDialog.addEventListener("cancel", (event) => {
      event.preventDefault();
      closeTopLayer(loginDialog);
    });

    if (!("closedBy" in HTMLDialogElement.prototype)) {
      loginDialog.addEventListener("click", (event) => {
        if (event.target !== loginDialog) return;
        const rect = loginDialog.getBoundingClientRect();
        const isDialogContent =
          rect.top <= event.clientY &&
          event.clientY <= rect.top + rect.height &&
          rect.left <= event.clientX &&
          event.clientX <= rect.left + rect.width;
        if (isDialogContent) return;
        closeTopLayer(loginDialog);
      });
    }
  }

  if (!window.CSS?.supports?.("accent-color", "#6875f5") && heatmapOpacity) {
    heatmapOpacity.addEventListener("input", (e) => {
      e.target.style.setProperty("--progress", `${e.target.value}%`);
    });
  }

  // --- Human-friendly translation helpers ---
  function humanizeSampleTag(tag) {
    const t = (tag || "").toLowerCase();
    if (t.includes("authentic")) return "Real Camera Photo";
    if (t.includes("ai")) return "AI-Generated";
    if (t.includes("manipulated")) return "Edited Photo";
    return "Compressed / Low-Res";
  }

  function humanizeVerdict(report) {
    const v = report.verdict || "";
    const synth = report.synthetic_probability ?? 50;
    const auth = report.authenticity_score ?? (100 - synth);

    if (v === "Authentic Photograph") {
      return {
        cls: "verdict-real",
        pill: "✓ Real Photo",
        heading: "Likely a Real Camera Photo",
        plain: `This image shows natural camera grain and consistent lighting (${auth}% real-photo score).`,
        meterLabel: `${auth}% Real Photo Confidence`,
      };
    }
    if (v.includes("Edited")) {
      return {
        cls: "verdict-edited",
        pill: "◆ Edited / Modified",
        heading: "Photo Appears Edited",
        plain: "Parts of this photo behave differently from the background—suggesting an object or area was pasted or filled in by AI.",
        meterLabel: `${synth}% Tamper / AI Likelihood`,
      };
    }
    if (v === "AI-Generated") {
      return {
        cls: "verdict-ai",
        pill: "▲ AI-Generated",
        heading: "Likely Created by AI",
        plain: `We found strong signs that this image was generated by an AI tool rather than captured by a real camera (${synth}% AI likelihood).`,
        meterLabel: `${synth}% AI Likelihood`,
      };
    }
    return {
      cls: "verdict-edited",
      pill: "? Hard to Tell",
      heading: "Uncertain (Low Image Quality)",
      plain: "This image is small or heavily compressed (common with WhatsApp or social media), which blurs out fine camera vs. AI clues.",
      meterLabel: `${synth}% AI Likelihood (Low Clarity)`,
    };
  }

  function humanizeFinding(raw) {
    if (raw.includes("Authentic camera EXIF optics verified")) {
      return raw.replace("Authentic camera EXIF optics verified", "Original camera lens details found inside the file");
    }
    if (raw.includes("Embedded generator/C2PA signature detected")) {
      return raw.replace("Embedded generator/C2PA signature detected", "AI generator name found inside the file");
    }
    if (raw.includes("Stripped EXIF container")) {
      return "No camera lens info attached (common in AI exports and social media downloads).";
    }
    if (raw.includes("2D FFT spectral peak Z-score")) {
      return `Hidden grid-pattern check completed (${raw.split(":")[1]?.trim() || ""}).`;
    }
    if (raw.includes("Spatial noise floor")) {
      return "Checked surface grain consistency and re-save compression differences across the image.";
    }
    return raw;
  }

  function humanizeConfidence(unc) {
    if (!unc) return "Standard Confidence";
    if (unc.reliability_pct >= 88) return `High Confidence (${unc.reliability_pct}%)`;
    if (unc.reliability_pct >= 72) return `Good Confidence (${unc.reliability_pct}%)`;
    return `Lower Confidence — Compressed Image (${unc.reliability_pct}%)`;
  }

  // --- Engine Status ---
  async function refreshEngineStatus() {
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      const dot = document.getElementById("engineStatusDot");
      const text = document.getElementById("engineStatusText");
      const groqBadge = document.getElementById("groqStatusBadge");
      const openrouterBadge = document.getElementById("openrouterStatusBadge");
      const openaiBadge = document.getElementById("openaiStatusBadge");

      const hasVlm = data.groq_configured || data.openrouter_configured || data.openai_configured;
      text.textContent = hasVlm
        ? "AI Vision + Pixel Forensics Active"
        : "Pixel & Pattern Forensics Ready";
      dot.classList.toggle("warn", !hasVlm);

      if (groqBadge) {
        groqBadge.textContent = data.groq_configured ? "Connected" : "Not Set";
        groqBadge.className = `status-pill ${data.groq_configured ? "pill-ok" : "pill-warn"}`;
      }
      if (openrouterBadge) {
        openrouterBadge.textContent = data.openrouter_configured ? "Connected" : "Not Set";
        openrouterBadge.className = `status-pill ${data.openrouter_configured ? "pill-ok" : "pill-warn"}`;
      }
      if (openaiBadge) {
        openaiBadge.textContent = data.openai_configured ? "Connected" : "Optional";
        openaiBadge.className = `status-pill ${data.openai_configured ? "pill-ok" : "pill-warn"}`;
      }
    } catch {
      document.getElementById("engineStatusText").textContent = "Pixel Forensics Ready";
    }
  }

  // --- Load Example Photos ---
  async function loadSamples() {
    try {
      const res = await fetch("/api/samples");
      const { samples } = await res.json();
      samplesRow.innerHTML = "";
      samples.forEach((s) => {
        const card = document.createElement("button");
        card.type = "button";
        card.className = "sample-card pressable";
        const cleanTitle = s.title.replace(/^\d+\s*·\s*/, "");
        card.innerHTML = `
          <img src="${s.url}" alt="${cleanTitle}" loading="lazy" />
          <div class="sample-card-overlay">
            <span class="sample-card-tag">${humanizeSampleTag(s.tag)}</span>
            <span class="sample-card-title">${cleanTitle}</span>
          </div>
        `;
        card.addEventListener("click", () => runSampleAnalysis(s.id));
        samplesRow.appendChild(card);
      });
    } catch (err) {
      console.error("Could not load samples:", err);
    }
  }

  // --- Friendly Scan Progress ---
  function startScanProgress() {
    switchMainView("check");
    uploadStage.classList.remove("hidden");
    introBlock.classList.remove("hidden");
    resultStage.classList.add("hidden");
    scanOverlay.classList.remove("hidden");

    const stages = [
      { pct: 25, title: "Step 1 of 4: Reading file details…", desc: "Checking for camera lens info or AI generator tags…" },
      { pct: 52, title: "Step 2 of 4: Scanning pixel patterns…", desc: "Looking for hidden repeating grids left by AI tools…" },
      { pct: 78, title: "Step 3 of 4: Checking for edits…", desc: "Highlighting areas that look pasted or touched up…" },
      { pct: 92, title: "Step 4 of 4: Finalizing your answer…", desc: "Reviewing lighting, shadows, and overall realism…" },
    ];
    let idx = 0;
    scanProgressBar.value = stages[0].pct;
    scanStageTitle.textContent = stages[0].title;
    scanStageLabel.textContent = stages[0].desc;

    const timer = setInterval(() => {
      idx += 1;
      if (idx < stages.length) {
        scanProgressBar.value = stages[idx].pct;
        scanStageTitle.textContent = stages[idx].title;
        scanStageLabel.textContent = stages[idx].desc;
      }
    }, 360);

    return () => {
      clearInterval(timer);
      scanOverlay.classList.add("hidden");
    };
  }

  async function runFileAnalysis(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      alert("Please choose an image file (JPG, PNG, or WEBP). Video files are not supported.");
      return;
    }
    const stopProgress = startScanProgress();
    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await fetch(`/api/analyze?account=${encodeURIComponent(currentAccount)}`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Could not check this image." }));
        throw new Error(err.detail || "Could not check this image.");
      }
      const report = await res.json();
      stopProgress();
      renderForensicReport(report);
    } catch (err) {
      stopProgress();
      alert(err.message || "Could not analyze image.");
    }
  }

  async function runSampleAnalysis(sampleId) {
    const stopProgress = startScanProgress();
    try {
      const res = await fetch(`/api/analyze-sample/${encodeURIComponent(sampleId)}?account=${encodeURIComponent(currentAccount)}`, {
        method: "POST",
      });
      if (!res.ok) throw new Error("Sample check failed.");
      const report = await res.json();
      stopProgress();
      renderForensicReport(report);
    } catch (err) {
      stopProgress();
      alert(err.message);
    }
  }

  async function loadAccountHistory() {
    try {
      const res = await fetch(`/api/account/${encodeURIComponent(currentAccount)}/history`);
      if (!res.ok) return;
      const data = await res.json();
      scanHistory.length = 0;
      (data.history || []).forEach((item) => scanHistory.push(item));
      updateHistoryUI();
    } catch (err) {
      console.error("Could not load saved scans:", err);
    }
  }

  function showUploadHome() {
    switchMainView("check");
    resultStage.classList.add("hidden");
    introBlock.classList.remove("hidden");
    uploadStage.classList.remove("hidden");
    fileInput.value = "";
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  // --- Render Plain-English Result ---
  function renderForensicReport(report) {
    activeReport = report;
    if (!scanHistory.some((h) => h.report_id === report.report_id && h.filename === report.filename)) {
      scanHistory.unshift(report);
      updateHistoryUI();
    }

    switchMainView("check");
    introBlock.classList.add("hidden");
    uploadStage.classList.add("hidden");
    resultStage.classList.remove("hidden");
    window.scrollTo({ top: 0, behavior: "smooth" });

    document.getElementById("activeFileName").textContent = report.filename;
    baseImageLayer.src = report.visual_layers.original;
    applyVisualLayer(activeLayer);
    renderBoundingBoxes(report.suspicious_regions || []);

    // Plain-English Verdict Card
    const hv = humanizeVerdict(report);
    const banner = document.getElementById("verdictBanner");
    banner.className = `verdict-card ${hv.cls}`;
    document.getElementById("verdictPill").textContent = hv.pill;
    document.getElementById("verdictLabel").textContent = hv.heading;
    document.getElementById("verdictPlainText").textContent = hv.plain;
    document.getElementById("synthProbNum").textContent = hv.meterLabel;
    document.getElementById("verdictMeterFill").style.width = `${Math.min(100, Math.max(4, report.synthetic_probability))}%`;
    document.getElementById("uncertaintyBadge").textContent = humanizeConfidence(report.uncertainty);

    // Why We Think So
    const rawReason = report.vlm_reasoning || "";
    document.getElementById("vlmReasoningText").textContent = rawReason.startsWith("VLM request fell back")
      ? "Analyzed using local pixel texture, compression consistency, and hidden frequency pattern checks."
      : rawReason;

    const findingsList = document.getElementById("findingsList");
    findingsList.innerHTML = "";
    (report.findings || []).forEach((f) => {
      const li = document.createElement("li");
      li.textContent = humanizeFinding(f);
      findingsList.appendChild(li);
    });

    // Technical Proof (<details>)
    const bs = report.branch_scores;
    document.getElementById("activeVlmBadge").textContent = bs.vlm_active ? bs.vlm_provider : "Local Pixel Core";
    setBar("Spatial", bs.spatial);
    setBar("Freq", bs.frequency);
    setBar("Vlm", bs.vlm);
    setBar("Meta", bs.metadata);

    const attrList = document.getElementById("attributionList");
    attrList.innerHTML = "";
    (report.attribution || []).forEach((item) => {
      const row = document.createElement("div");
      row.className = "attr-row";
      row.innerHTML = `<span>${item.family}</span><strong class="mono-val">${item.probability}%</strong>`;
      attrList.appendChild(row);
    });

    document.getElementById("resReportId").textContent = report.report_id;
    document.getElementById("resDims").textContent = report.dimensions;
    document.getElementById("resFormat").textContent = `${report.format} (${report.file_size_kb} KB)`;
    document.getElementById("resLatency").textContent = `${report.elapsed_ms} ms`;

    document.getElementById("quadOrig").src = report.visual_layers.original;
    document.getElementById("quadHeat").src = report.visual_layers.heatmap;
    document.getElementById("quadFft").src = report.visual_layers.fft;
    document.getElementById("quadEla").src = report.visual_layers.ela;
    renderRadialChart(report.radial_spectrum || []);
  }

  function setBar(suffix, val) {
    const numEl = document.getElementById(`score${suffix}`);
    const fillEl = document.getElementById(`fill${suffix}`);
    if (numEl) numEl.textContent = `${val}%`;
    if (fillEl) fillEl.style.width = `${Math.min(100, Math.max(4, val))}%`;
  }

  function applyVisualLayer(layerName) {
    activeLayer = layerName;
    document.querySelectorAll(".lens-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.layer === layerName);
    });
    if (lensExplainer && LENS_EXPLANATIONS[layerName]) {
      lensExplainer.innerHTML = LENS_EXPLANATIONS[layerName];
    }
    if (!activeReport) return;

    if (layerName === "original") {
      overlayImageLayer.style.opacity = "0";
      opacityControlWrap.classList.add("hidden");
    } else {
      overlayImageLayer.src = activeReport.visual_layers[layerName];
      opacityControlWrap.classList.remove("hidden");
      overlayImageLayer.style.opacity = String(Number(heatmapOpacity.value) / 100);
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
      box.textContent = `Spot ${idx + 1}`;
      box.title = r.reason;
      bboxOverlayContainer.appendChild(box);
    });
  }

  function renderRadialChart(profile) {
    const svg = document.getElementById("radialSpectrumSvg");
    if (!svg || !profile.length) return;
    const w = 600;
    const h = 130;
    const pad = 18;
    const pts = profile.map((v, i) => {
      const x = pad + (i / (profile.length - 1)) * (w - pad * 2);
      const y = h - pad - v * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const areaPts = `${pad},${h - pad} ${pts.join(" ")} ${w - pad},${h - pad}`;
    svg.innerHTML = `
      <defs>
        <linearGradient id="radFill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#818cf8" stop-opacity="0.45"/>
          <stop offset="100%" stop-color="#818cf8" stop-opacity="0.0"/>
        </linearGradient>
      </defs>
      <polygon points="${areaPts}" fill="url(#radFill)" />
      <polyline fill="none" stroke="#818cf8" stroke-width="2.4" points="${pts.join(" ")}" />
    `;
  }

  function updateHistoryUI() {
    document.getElementById("historyCountBadge").textContent = String(scanHistory.length);
    const container = document.getElementById("historyListContainer");
    if (!scanHistory.length) {
      container.innerHTML = `<div class="empty-state">No saved photos under ${currentAccount.toUpperCase()} yet.</div>`;
      return;
    }
    container.innerHTML = "";
    scanHistory.forEach((item) => {
      const hv = humanizeVerdict(item);
      const card = document.createElement("button");
      card.type = "button";
      card.className = "history-item pressable";
      card.style.textAlign = "left";
      const thumb = item.visual_layers?.heatmap || item.visual_layers?.original || "";
      card.innerHTML = `
        ${thumb ? `<img src="${thumb}" alt="${item.filename}" style="width:100%;height:125px;object-fit:cover;border-radius:8px;margin-bottom:0.55rem;" />` : ""}
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;margin-bottom:0.25rem;">
          <strong style="font-size:0.84rem;color:#f8fafc;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${item.filename}</strong>
        </div>
        <div style="font-size:0.78rem;font-weight:600;color:#a5b4fc;">${hv.pill}</div>
        <div style="font-size:0.74rem;color:#94a3b8;margin-top:0.15rem;">${hv.meterLabel}</div>
      `;
      card.addEventListener("click", () => renderForensicReport(item));
      container.appendChild(card);
    });
  }

  function switchMainView(viewName) {
    document.querySelectorAll(".mode-btn").forEach((btn) => {
      const active = btn.dataset.view === viewName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".view-section").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${viewName}`);
    });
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

  // --- Event Listeners ---
  document.getElementById("brandHomeLink").addEventListener("click", (e) => {
    e.preventDefault();
    showUploadHome();
  });

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchMainView(btn.dataset.view));
  });

  chooseFileBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });

  dropzoneCard.addEventListener("click", () => fileInput.click());
  dropzoneCard.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files?.[0]) runFileAnalysis(e.target.files[0]);
  });

  dropzoneCard.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzoneCard.classList.add("drag-over");
  });
  dropzoneCard.addEventListener("dragleave", () => dropzoneCard.classList.remove("drag-over"));
  dropzoneCard.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzoneCard.classList.remove("drag-over");
    if (e.dataTransfer.files?.[0]) runFileAnalysis(e.dataTransfer.files[0]);
  });

  document.getElementById("newScanBtn").addEventListener("click", showUploadHome);
  document.getElementById("checkAnotherBtn2").addEventListener("click", showUploadHome);

  document.querySelectorAll(".lens-btn").forEach((btn) => {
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

  document.getElementById("exportJsonBtn").addEventListener("click", downloadJsonReport);
  document.getElementById("exportPdfBtn").addEventListener("click", () => window.print());

  document.getElementById("clearHistoryBtn").addEventListener("click", async () => {
    await fetch(`/api/account/${encodeURIComponent(currentAccount)}/history`, { method: "DELETE" });
    scanHistory.length = 0;
    updateHistoryUI();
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

  refreshEngineStatus();
  loadSamples();
  loadAccountHistory();
})();
