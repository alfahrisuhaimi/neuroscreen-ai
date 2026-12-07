const PRESETS = {
  high: {
    label: "Pasien A (Risiko Tinggi)",
    MMSE: 9.5,
    FunctionalAssessment: 2.4,
    ADL: 2.1,
    MemoryComplaints: 1,
    BehavioralProblems: 1,
    DiastolicBP: 94,
    CholesterolTotal: 248,
    CholesterolLDL: 152,
    CholesterolTriglycerides: 280,
    CholesterolHDL: 45.2,
    TG_HDL_Index: 6.2,
    BMI: 29.4,
    DietQuality: 3.2,
    SleepQuality: 5.2,
    PhysicalActivity: 2.1,
    AlcoholConsumption: 11.5,
  },
  borderline: {
    label: "Pasien C (Borderline)",
    MMSE: 16.5,
    FunctionalAssessment: 5.1,
    ADL: 4.2,
    MemoryComplaints: 1,
    BehavioralProblems: 0,
    DiastolicBP: 85,
    CholesterolTotal: 225,
    CholesterolLDL: 130,
    CholesterolTriglycerides: 215,
    CholesterolHDL: 52.4,
    TG_HDL_Index: 4.1,
    BMI: 27.5,
    DietQuality: 4.8,
    SleepQuality: 6.4,
    PhysicalActivity: 4.2,
    AlcoholConsumption: 8.5,
  },
  low: {
    label: "Pasien B (Risiko Rendah)",
    MMSE: 26.8,
    FunctionalAssessment: 8.2,
    ADL: 8.6,
    MemoryComplaints: 0,
    BehavioralProblems: 0,
    DiastolicBP: 76,
    CholesterolTotal: 188,
    CholesterolLDL: 98,
    CholesterolTriglycerides: 132,
    CholesterolHDL: 62.9,
    TG_HDL_Index: 2.1,
    BMI: 23.1,
    DietQuality: 7.8,
    SleepQuality: 8.4,
    PhysicalActivity: 7.6,
    AlcoholConsumption: 3.0,
  },
};

const sessionHistory = [];

// 1. Tab Navigation
document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// 2. Sync sliders and number inputs
["MMSE", "FunctionalAssessment", "ADL"].forEach((id) => {
  const rangeEl = document.getElementById(`range-${id}`);
  const numEl = document.getElementById(id);
  const badgeEl = document.getElementById(`val-${id}`);

  const sync = (val) => {
    rangeEl.value = val;
    numEl.value = val;
    badgeEl.textContent = Number(val).toFixed(1);
  };

  rangeEl.addEventListener("input", (e) => sync(e.target.value));
  numEl.addEventListener("input", (e) => {
    if (e.target.value !== "") sync(e.target.value);
  });
});

// 3. Auto-compute TG/HDL Index when Triglycerides or HDL changes
const tgInput = document.getElementById("CholesterolTriglycerides");
const hdlInput = document.getElementById("CholesterolHDL");
const tgHdlInput = document.getElementById("TG_HDL_Index");

function updateTgHdl() {
  const tg = parseFloat(tgInput.value);
  const hdl = parseFloat(hdlInput.value);
  if (tg > 0 && hdl > 0) {
    tgHdlInput.value = (tg / hdl).toFixed(2);
  }
}

tgInput.addEventListener("input", updateTgHdl);
hdlInput.addEventListener("input", updateTgHdl);

// 4. Apply Preset & Run Prediction
function applyPreset(key) {
  const p = PRESETS[key];
  if (!p) return;
  Object.entries(p).forEach(([k, v]) => {
    if (k === "label") return;
    const el = document.getElementById(k);
    if (!el) return;
    if (el.type === "checkbox") {
      el.checked = Boolean(v);
    } else {
      el.value = v;
      const rangeEl = document.getElementById(`range-${k}`);
      const badgeEl = document.getElementById(`val-${k}`);
      if (rangeEl) rangeEl.value = v;
      if (badgeEl) badgeEl.textContent = Number(v).toFixed(1);
    }
  });
  runPrediction(p.label);
}

document.querySelectorAll(".btn-preset").forEach((btn) => {
  btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
});

document.getElementById("btn-reset").addEventListener("click", () => {
  applyPreset("borderline");
});

// 5. Collect Form Data & Call Flask API
function collectPayload() {
  const numIds = [
    "ADL",
    "FunctionalAssessment",
    "MMSE",
    "DietQuality",
    "CholesterolTotal",
    "CholesterolTriglycerides",
    "SleepQuality",
    "TG_HDL_Index",
    "BMI",
    "PhysicalActivity",
    "AlcoholConsumption",
    "CholesterolLDL",
    "DiastolicBP",
  ];
  const data = {};
  numIds.forEach((id) => {
    data[id] = parseFloat(document.getElementById(id).value);
  });
  data.MemoryComplaints = document.getElementById("MemoryComplaints").checked ? 1 : 0;
  data.BehavioralProblems = document.getElementById("BehavioralProblems").checked ? 1 : 0;
  return data;
}

async function runPrediction(sourceLabel = "Input Kustom") {
  const btn = document.getElementById("btn-predict");
  const spinner = document.getElementById("predict-spinner");
  btn.disabled = true;
  spinner.classList.remove("hidden");

  try {
    const payload = collectPayload();
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await res.json();
    if (!res.ok) {
      alert(result.error || "Terjadi kesalahan saat memprediksi.");
      return;
    }
    renderResult(result, sourceLabel);
  } catch (err) {
    alert("Gagal terhubung ke server NeuroScreen-AI: " + err.message);
  } finally {
    btn.disabled = false;
    spinner.classList.add("hidden");
  }
}

function renderResult(data, sourceLabel) {
  document.getElementById("result-empty").classList.add("hidden");
  document.getElementById("result-content").classList.remove("hidden");

  // Consensus
  const banner = document.getElementById("consensus-banner");
  banner.className = `consensus-banner level-${data.consensus.level}`;
  document.getElementById("consensus-title").textContent = data.consensus.title;
  document.getElementById("consensus-summary").textContent = data.consensus.summary;
  document.getElementById("avg-score").textContent = `Rerata Risiko: ${data.average_risk.toFixed(1)}%`;

  // K-NN
  const knnLabel = document.getElementById("knn-label");
  knnLabel.textContent = data.knn.label;
  knnLabel.className = `model-pred ${data.knn.prediction === 1 ? "pred-pos" : "pred-neg"}`;
  document.getElementById("knn-prob").textContent = `${data.knn.prob_alzheimer.toFixed(2)}%`;
  document.getElementById("knn-bar").style.width = `${data.knn.prob_alzheimer}%`;

  // GNB
  const gnbLabel = document.getElementById("gnb-label");
  gnbLabel.textContent = data.gnb.label;
  gnbLabel.className = `model-pred ${data.gnb.prediction === 1 ? "pred-pos" : "pred-neg"}`;
  document.getElementById("gnb-prob").textContent = `${data.gnb.prob_alzheimer.toFixed(2)}%`;
  document.getElementById("gnb-bar").style.width = `${data.gnb.prob_alzheimer}%`;

  // Highlights
  const hlList = document.getElementById("highlights-list");
  hlList.innerHTML = "";
  data.highlights.forEach((item) => {
    const li = document.createElement("li");
    li.className = `hl-${item.level}`;
    li.textContent = item.text;
    hlList.appendChild(li);
  });

  // History
  const timeStr = new Date().toLocaleTimeString("id-ID", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  sessionHistory.unshift({
    time: timeStr,
    source: sourceLabel,
    knn: data.knn.prob_alzheimer.toFixed(1),
    gnb: data.gnb.prob_alzheimer.toFixed(1),
    level: data.consensus.level,
  });
  if (sessionHistory.length > 6) sessionHistory.pop();
  renderHistory();
}

function renderHistory() {
  const sec = document.getElementById("history-section");
  const list = document.getElementById("history-list");
  if (!sessionHistory.length) {
    sec.classList.add("hidden");
    return;
  }
  sec.classList.remove("hidden");
  list.innerHTML = "";
  sessionHistory.forEach((h) => {
    const row = document.createElement("div");
    row.className = "history-item";
    row.innerHTML = `
      <span><strong>${h.source}</strong> <span style="color:#64748b">(${h.time})</span></span>
      <span>K-NN: <strong>${h.knn}%</strong> • GNB: <strong>${h.gnb}%</strong></span>
    `;
    list.appendChild(row);
  });
}

document.getElementById("btn-clear-history").addEventListener("click", () => {
  sessionHistory.length = 0;
  renderHistory();
});

document.getElementById("screening-form").addEventListener("submit", (e) => {
  e.preventDefault();
  runPrediction("Input Kustom");
});

// 6. Load Model Metrics Table
async function loadMetrics() {
  try {
    const res = await fetch("/api/metrics");
    const data = await res.json();
    const tbody = document.getElementById("metrics-tbody");
    tbody.innerHTML = "";
    data.comparison.forEach((row) => {
      const tr = document.createElement("tr");
      if (row.is_saved) tr.className = "row-highlight";
      tr.innerHTML = `
        <td>${row.model}${row.is_saved ? " ★" : ""}</td>
        <td>${row.accuracy.toFixed(2)}</td>
        <td>${row.precision.toFixed(2)}</td>
        <td>${row.recall.toFixed(2)}</td>
        <td>${row.specificity.toFixed(2)}</td>
        <td>${row.f1.toFixed(2)}</td>
        <td>${row.roc_auc.toFixed(4)}</td>
      `;
      tbody.appendChild(tr);
    });
  } catch (e) {
    console.error("Gagal memuat metrik:", e);
  }
}

loadMetrics();
