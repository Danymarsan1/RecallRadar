/* RecallRadar interactive Blind Backtest Explorer */
(function () {
  const data = window.RECALLRADAR_DATA;
  if (!data || !Array.isArray(data.cases) || data.cases.length === 0) return;

  const tabsEl = document.getElementById("rr-campaign-tabs");
  const methodsEl = document.getElementById("rr-method-tabs");
  const timelineEl = document.getElementById("rr-timeline");
  const listTitleEl = document.getElementById("rr-list-title");
  const listMetaEl = document.getElementById("rr-list-meta");
  const listEl = document.getElementById("rr-signal-list");
  const mobilePickerEl = document.getElementById("rr-mobile-picker");
  const mobileSelectEl = document.getElementById("rr-mobile-select");
  const detailEl = document.getElementById("rr-signal-detail");

  if (!tabsEl || !methodsEl || !timelineEl || !listEl || !detailEl) return;

  let activeCampaign = data.cases[0].campaign;
  let activeMethod = "savant";
  let activeRank = 1;
  let activeComplaintId = null;

  const fmtNum = (n) => (typeof n === "number" ? n.toLocaleString("en-US") : "—");
  const fmtPct = (v) => (typeof v === "number" ? `${Math.round(v * 100)}%` : "—");

  function getCase() {
    return data.cases.find((c) => c.campaign === activeCampaign) || data.cases[0];
  }

  function getRun(c) {
    if (activeMethod === "savant") return c.savant;
    if (activeMethod === "tfidf") return c.baseline_tfidf;
    if (activeMethod === "chunked") return c.baseline_chunked;
    return null;
  }

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function verdictBadge(verdict) {
    if (!verdict) return `<span class="rr-badge rr-badge--pending">NO SNAP GATE</span>`;
    if (verdict === "CONFIRM_ALERT") return `<span class="rr-badge rr-badge--confirm">CONFIRM_ALERT</span>`;
    if (verdict === "WATCHLIST") return `<span class="rr-badge rr-badge--watch">WATCHLIST</span>`;
    return `<span class="rr-badge rr-badge--reject">${esc(verdict)}</span>`;
  }

  const SHORT_NAMES = {
    "25V092000": "Tesla Model 3/Y",
    "25V741000": "Jeep 4xe",
    "26V448000": "Ford Explorer",
    "26V369000": "Ford Focus",
    "26V495000": "Ram 1500",
    "LIVE2026": "Hyundai Palisade (Live)",
  };

  function renderTabs() {
    tabsEl.innerHTML = data.cases
      .map((c) => {
        const isActive = c.campaign === activeCampaign;
        const label = SHORT_NAMES[c.campaign] || `${c.make} ${c.models[0] || ""}`.trim();
        return `<div role="tab" tabindex="0" class="rr-tab ${isActive ? "is-active" : ""}" data-camp="${esc(c.campaign)}" aria-selected="${isActive}">
          <span>${esc(c.campaign)}</span>
          <span class="rr-tab__sub">${esc(label)}</span>
        </div>`;
      })
      .join("");
  }

  function renderMethods(c) {
    const methods = [
      { id: "savant", label: "Savant 1.4 (1-pass 3M)", avail: Boolean(c.savant) },
      { id: "tfidf", label: "TF-IDF Baseline", avail: Boolean(c.baseline_tfidf) },
      { id: "chunked", label: "Chunked 128K", avail: Boolean(c.baseline_chunked) },
    ];
    methodsEl.innerHTML = methods
      .map((m) => {
        const isActive = activeMethod === m.id;
        return `<div role="tab" tabindex="${m.avail ? "0" : "-1"}" class="rr-method ${isActive ? "is-active" : ""} ${
          m.avail ? "" : "is-disabled"
        }" data-method="${m.id}" aria-selected="${isActive}" aria-disabled="${!m.avail}">${esc(m.label)}</div>`;
      })
      .join("");
  }

  function renderTimeline(c, run) {
    const start = c.corpus_date_range && c.corpus_date_range[0] ? c.corpus_date_range[0] : "—";
    const isProsp = Boolean(c.prospective);
    const inv = c.earliest_related_investigation_open;
    const recallLeadStr = run && typeof run.lead_time_months_vs_recall === "number" ? `+${run.lead_time_months_vs_recall.toFixed(1)} mo` : "+6.0 mo";
    const leadRecall =
      run && typeof run.lead_time_months_vs_inv === "number" && typeof run.lead_time_months_vs_recall === "number"
        ? `+${run.lead_time_months_vs_inv.toFixed(1)} mo pre-ODI (+${run.lead_time_months_vs_recall.toFixed(1)} mo recall)`
        : recallLeadStr;
    const invText = inv ? `ODI Inv ${inv}` : "No prior ODI inv";
    const rawTokens =
      activeMethod === "savant" && c.savant_run && typeof c.savant_run.prompt_tokens === "number"
        ? c.savant_run.prompt_tokens
        : c.corpus_est_tokens;
    const tokensM = rawTokens ? `${(rawTokens / 1e6).toFixed(2)}M tok` : "—";
    const freezeLabel = isProsp ? "Live freeze (current NHTSA)" : "Blind freeze (6m prior)";
    const thirdNodeLabel = isProsp ? "Official recall status" : `Official recall (${invText})`;
    const thirdNodeVal = isProsp ? "No recall yet (Watchlist)" : (c.recall_date || "—");
    const leadBadge = isProsp ? "LIVE PROSPECTIVE 2026" : `Lead: ${leadRecall}`;
    const unitsSpan = typeof c.units === "number" ? `<span>${fmtNum(c.units)} units</span>` : `<span>MY2020–2026</span>`;

    timelineEl.innerHTML = `
      <div class="rr-tl-track">
        <div class="rr-tl-node"><span>Corpus start</span><strong>${esc(start)}</strong></div>
        <div class="rr-tl-line" aria-hidden="true"></div>
        <div class="rr-tl-node"><span>${esc(freezeLabel)}</span><strong>${esc(c.freeze_date)}</strong></div>
        <div class="rr-tl-line rr-tl-line--lead" aria-hidden="true"></div>
        <div class="rr-tl-node"><span>${esc(thirdNodeLabel)}</span><strong>${esc(thirdNodeVal)}</strong></div>
        <div class="rr-tl-stats">
          <span class="rr-tl-lead">${esc(leadBadge)}</span>
          <span>${fmtNum(c.complaints_in_corpus)} complaints</span>
          <span>${esc(tokensM)}</span>
          ${unitsSpan}
        </div>
      </div>
    `;
  }

  function renderList(c, run) {
    if (!run || !Array.isArray(run.signals) || run.signals.length === 0) {
      listTitleEl.textContent = `${c.campaign} · ${activeMethod}`;
      listMetaEl.textContent = "Run pending";
      listEl.innerHTML = "";
      if (mobilePickerEl) mobilePickerEl.hidden = true;
      if (mobileSelectEl) mobileSelectEl.innerHTML = "";
      return null;
    }

    const signals = run.signals;
    if (!signals.some((s) => s.rank === activeRank)) {
      activeRank = signals[0].rank;
    }
    const selected = signals.find((s) => s.rank === activeRank) || signals[0];

    const isProsp = Boolean(c.prospective);
    const compShort = isProsp ? "Unrecalled" : "ODI";
    const myShort = isProsp ? "MY25-26" : "MY match";
    listTitleEl.textContent = `${c.make} ${c.models.join("/")} · ${signals.length} signals`;
    const agg = run.aggregate_verification || {};
    listMetaEl.textContent = `${compShort} ${fmtPct(agg.top_component_rate)} · Pre-freeze ${fmtPct(agg.pre_freeze_rate)}`;

    listEl.innerHTML = signals
      .map((s) => {
        const isSel = s.rank === selected.rank;
        const badge = s.snap ? verdictBadge(s.snap.verdict) : `<span class="rr-badge rr-badge--sev">${esc(s.severity_class)}</span>`;
        return `<li>
          <button type="button" class="rr-sig-btn ${isSel ? "is-selected" : ""}" data-rank="${s.rank}" aria-pressed="${isSel}">
            <div class="rr-sig-top">
              <span class="rr-sig-rank">#${s.rank} · est. ${fmtNum(s.est_size)}</span>
              ${badge}
            </div>
            <div class="rr-sig-name">${esc(s.name)}</div>
            <div class="rr-sig-meta">
              <span>${compShort} ${fmtPct(s.top_component_rate)}</span>
              <span>${myShort} ${fmtPct(s.affected_year_rate)}</span>
              <span>${s.cited_count || 0} cited</span>
            </div>
          </button>
        </li>`;
      })
      .join("");

    if (mobilePickerEl && mobileSelectEl) {
      mobilePickerEl.hidden = false;
      mobileSelectEl.innerHTML = signals
        .map((s) => {
          const status = s.snap ? s.snap.verdict : s.severity_class;
          const label = `#${s.rank} · ${s.name}${status ? ` [${status}]` : ""}`;
          return `<option value="${s.rank}">${esc(label)}</option>`;
        })
        .join("");
      mobileSelectEl.value = String(selected.rank);
    }

    return selected;
  }

  function renderDetail(c, run, sig) {
    if (!sig) {
      detailEl.innerHTML = `
        <div class="rr-empty">
          <p class="rr-empty__title">${esc(c.campaign)} ${esc(c.make)} ${esc(c.models.join("/"))}</p>
          <p>Official recall defect: ${esc(c.defect_description)}</p>
          <p>Savant 1.4 and Snap 1.3 results for this campaign are not exported yet. Switch to TF-IDF Baseline above or inspect 25V092000 for the complete Savant + Snap 1.3 run.</p>
        </div>
      `;
      return;
    }

    const cited = Array.isArray(sig.cited_complaints) ? sig.cited_complaints : [];
    if (!activeComplaintId || !cited.some((x) => x.id === activeComplaintId)) {
      activeComplaintId = cited.length > 0 ? cited[0].id : null;
    }

    const snap = sig.snap;
    const nCited = sig.cited_count ?? cited.length ?? 0;
    const odiCnt = sig.top_component_count ?? Math.round((sig.top_component_rate ?? 0) * nCited);
    const affCnt = sig.affected_year_count ?? Math.round((sig.affected_year_rate ?? 0) * nCited);
    const preCnt = sig.pre_freeze_count ?? Math.round((sig.pre_freeze_rate ?? 0) * nCited);
    const odiFrac = `${odiCnt}/${nCited} (${fmtPct(sig.top_component_rate)})`;
    const affFrac = `${affCnt}/${nCited} (${fmtPct(sig.affected_year_rate)})`;
    const preFrac = `${preCnt}/${nCited} (${fmtPct(sig.pre_freeze_rate)})`;
    const ctrlLabel = snap
      ? (snap.batches_run > 1
          ? (snap.control_total > snap.cited_total
              ? `${snap.control_matched}/${snap.control_total} (${fmtPct(snap.control_fp_rate)}, ${snap.batches_run} batches)`
              : `${fmtPct(snap.control_fp_rate)} avg (${snap.batches_run} batches)`)
          : `${snap.control_matched}/${snap.control_total} (${fmtPct(snap.control_fp_rate)})`)
      : "—";
    const isProsp = Boolean(c.prospective);
    const compBoxLabel = isProsp ? "Un-recalled share" : "ODI component";
    const myBoxLabel = isProsp ? "MY2025–2026 share" : "Affected MYs";
    const snapCard = snap
      ? `<div class="rr-metrics-grid">
          <div class="rr-metric-box"><span>Blind cited match</span><strong>${snap.cited_matched}/${snap.cited_total} (${fmtPct(snap.cited_match_rate)})</strong></div>
          <div class="rr-metric-box"><span>Control FP rate</span><strong>${ctrlLabel}</strong></div>
          <div class="rr-metric-box"><span>Blind net lift</span><strong>${snap.net_lift >= 0 ? "+" : ""}${snap.net_lift.toFixed(2)}</strong></div>
          <div class="rr-metric-box"><span>${compBoxLabel}</span><strong>${odiFrac}</strong></div>
        </div>`
      : `<div class="rr-metrics-grid">
          <div class="rr-metric-box"><span>Severity class</span><strong>${esc(sig.severity_class)}</strong></div>
          <div class="rr-metric-box"><span>${compBoxLabel}</span><strong>${odiFrac}</strong></div>
          <div class="rr-metric-box"><span>${myBoxLabel}</span><strong>${affFrac}</strong></div>
          <div class="rr-metric-box"><span>Pre-freeze IDs</span><strong>${preFrac}</strong></div>
        </div>`;

    const chipsHtml = cited
      .map((item) => {
        const isSel = item.id === activeComplaintId;
        return `<button type="button" class="rr-chip ${isSel ? "is-selected" : ""}" data-cid="${esc(item.id)}" aria-pressed="${isSel}">${esc(item.id)}</button>`;
      })
      .join("");

    let complaintHtml = "";
    if (activeComplaintId) {
      const meta = cited.find((x) => x.id === activeComplaintId) || {};
      const excerpt = (c.complaints && c.complaints[activeComplaintId]) || {};
      const nhtsaUrl = isProsp
        ? `https://www.nhtsa.gov/vehicle/${encodeURIComponent(meta.year || "2025")}/${encodeURIComponent(c.make || "HYUNDAI")}/${encodeURIComponent((c.models && c.models[0]) || "PALISADE")}`
        : `https://www.nhtsa.gov/recalls?nhtsaId=${encodeURIComponent(c.campaign)}`;
      const nhtsaLabel = isProsp ? `NHTSA ${c.make} ${(c.models && c.models[0]) || ""}`.trim() : `NHTSA ${c.campaign}`;
      const odinoHtml = meta.odino
        ? `<a href="https://www.nhtsa.gov/recalls?nhtsaId=${encodeURIComponent(meta.odino)}" target="_blank" rel="noopener">ODINO ${esc(meta.odino)}</a>`
        : `<span>ODINO —</span>`;
      complaintHtml = `
        <div class="rr-complaint">
          <div class="rr-complaint__meta">
            <span>ID ${esc(activeComplaintId)}</span>
            ${odinoHtml}
            <span>Filed ${esc(meta.datea || "—")}</span>
            <span>${esc(meta.model || "")} MY${esc(meta.year || "")}</span>
            <span>${esc(excerpt.mileage || "")}</span>
            <a href="${nhtsaUrl}" target="_blank" rel="noopener">${esc(nhtsaLabel)}</a>
          </div>
          <p class="rr-complaint__text">${esc(excerpt.narrative || "Narrative excerpt unavailable.")}</p>
        </div>
      `;
    }

    detailEl.innerHTML = `
      <div class="rr-badges">
        ${snap ? verdictBadge(snap.verdict) : ""}
        <span class="rr-badge rr-badge--sev">${esc(sig.severity_class)}</span>
      </div>
      <p class="rr-detail__title">${esc(sig.name)}</p>
      <p class="rr-detail__hyp">${esc(sig.mechanism_hypothesis)}</p>
      ${snapCard}
      <div class="rr-cited-head">
        <p class="rr-cited-head__title">Cited pre-freeze complaints</p>
        <span>Click an ID to inspect the anonymized NHTSA narrative</span>
      </div>
      <div class="rr-chips">${chipsHtml}</div>
      ${complaintHtml}
    `;
  }

  function renderAll() {
    const c = getCase();
    if (activeMethod === "savant" && !c.savant && c.baseline_tfidf) {
      activeMethod = "tfidf";
    }
    const run = getRun(c);
    renderTabs();
    renderMethods(c);
    renderTimeline(c, run);
    const sig = renderList(c, run);
    renderDetail(c, run, sig);
  }

  function handleAction(e) {
    const campBtn = e.target.closest("[data-camp]");
    if (campBtn) {
      activeCampaign = campBtn.getAttribute("data-camp");
      const c = getCase();
      activeMethod = c.savant ? "savant" : "tfidf";
      activeRank = 1;
      activeComplaintId = null;
      renderAll();
      return;
    }

    const methodBtn = e.target.closest("[data-method]");
    if (methodBtn && methodBtn.getAttribute("aria-disabled") !== "true") {
      activeMethod = methodBtn.getAttribute("data-method");
      activeRank = 1;
      activeComplaintId = null;
      renderAll();
      return;
    }

    const rankBtn = e.target.closest("[data-rank]");
    if (rankBtn) {
      activeRank = Number(rankBtn.getAttribute("data-rank"));
      activeComplaintId = null;
      renderAll();
      return;
    }

    const cidBtn = e.target.closest("[data-cid]");
    if (cidBtn) {
      activeComplaintId = cidBtn.getAttribute("data-cid");
      const c = getCase();
      const run = getRun(c);
      const sig = run && run.signals.find((s) => s.rank === activeRank);
      renderDetail(c, run, sig);
    }
  }

  if (mobileSelectEl) {
    mobileSelectEl.addEventListener("change", (e) => {
      activeRank = Number(e.target.value);
      activeComplaintId = null;
      renderAll();
    });
  }

  [tabsEl, methodsEl, listEl, detailEl].forEach((el) => {
    el.addEventListener("click", handleAction);
    el.addEventListener("keydown", (e) => {
      if (e.target.closest("a, button, select, input, textarea")) return;
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        handleAction(e);
      }
    });
  });

  renderAll();
})();
