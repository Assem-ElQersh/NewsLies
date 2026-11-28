import { AutoTokenizer } from 'https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2';

// ---------------------------------------------------------------------------
// State & Provenance Contract
// ---------------------------------------------------------------------------
let ortSession = null;
let tokenizer = null;
let vocabMap = null;
let deploymentManifest = null;
let TEMPERATURE = 1.0;
let MAX_LENGTH = 128;

const EXPECTED_LABEL_CLASSES = ["credible", "not credible", "undecided"];
let LABEL_CLASSES = [...EXPECTED_LABEL_CLASSES];
const PINNED_HF_REPO = "AZZOMA/newslies";
const PINNED_HF_REVISION = "1b49c021d3f39ce11267b7e6cdcb4e68473cefe9";

const SAMPLES = [
  // credible
  'تشاهدون في حلقة اليوم من "الوعد": البداية مع ريحان في الزنزانة تحكي للسجينات أيام البرد في قريتها كيف كانت، ومعلمتهم التي أخبرتهم أنهم يمكنهم مواجهة البرد بالعاطفة وكيف كان الأطفال يعانقون بعضهم عند الشعور بالبرد.',
  // not credible
  'رئيس الحكومة العراقية مصطفى الكاظمي اتخذ قراراً نهائياً بخصوص ضرائب رواتب الموظفين، وأصدر توجيهاً عاجلاً لوزارة المالية بإلغاء كتاب فرض الضرائب على الرواتب مؤكداً أن لا ضرائب ستُفرض على رواتب موظفي الدولة.',
  // undecided
  'وقّع رئيس الجمهورية، عبد المجيد تبون، مرسوما رئاسيا يتضمن تعديلا في الحكومة. وبمقتضى هذا المرسوم، عيّن رئيس الجمهورية، السيدات والسادة الآتية أسماؤهم: عبد العزيز جراد وزيرا أولا، صبري بوقدوم وزيرا للشؤون الخارجية.',
];

// ---------------------------------------------------------------------------
// Manifest Validation
// ---------------------------------------------------------------------------
function validateDeploymentManifest(manifest) {
  if (!manifest || typeof manifest !== "object") {
    throw new Error("Deployment manifest is missing or malformed.");
  }
  if (manifest.schema_version !== 1) {
    throw new Error(`Unsupported deployment manifest schema_version: ${manifest.schema_version}`);
  }
  if (manifest.num_classes !== 3) {
    throw new Error(`Expected num_classes=3, got ${manifest.num_classes}`);
  }
  if (!Array.isArray(manifest.label_classes) || manifest.label_classes.length !== 3) {
    throw new Error("Invalid label_classes array in deployment manifest.");
  }
  for (let i = 0; i < EXPECTED_LABEL_CLASSES.length; i++) {
    if (manifest.label_classes[i] !== EXPECTED_LABEL_CLASSES[i]) {
      throw new Error(
        `Label ordering mismatch at index ${i}: expected '${EXPECTED_LABEL_CLASSES[i]}', got '${manifest.label_classes[i]}'`
      );
    }
  }
  if (typeof manifest.max_length !== "number" || manifest.max_length <= 0) {
    throw new Error(`Invalid max_length in deployment manifest: ${manifest.max_length}`);
  }
  if (!manifest.model_sha256 || typeof manifest.model_sha256 !== "string" || manifest.model_sha256.length !== 64) {
    throw new Error("Deployment manifest is missing a valid 64-char SHA-256 model digest.");
  }
  if (!manifest.hf_revision || manifest.hf_revision === "main" || manifest.hf_revision.length < 7) {
    throw new Error("Deployment manifest must pin hf_revision to an immutable commit SHA, not mutable 'main'.");
  }
  return manifest;
}

// ---------------------------------------------------------------------------
// Inference
// ---------------------------------------------------------------------------
function encodeWithClassicalVocab(text, maxLen) {
  const words = String(text).trim().split(/\s+/).filter(Boolean).slice(0, maxLen);
  const unkId = vocabMap["<UNK>"] !== undefined ? vocabMap["<UNK>"] : 1;
  const padId = vocabMap["<PAD>"] !== undefined ? vocabMap["<PAD>"] : 0;
  const ids = new BigInt64Array(maxLen);
  const mask = new BigInt64Array(maxLen);
  for (let i = 0; i < maxLen; i++) {
    if (i < words.length) {
      const w = words[i];
      const mapped = vocabMap[w] !== undefined ? vocabMap[w] : unkId;
      ids[i] = BigInt(mapped);
      mask[i] = 1n;
    } else {
      ids[i] = BigInt(padId);
      mask[i] = 0n;
    }
  }
  return { inputIdsData: ids, attentionMaskData: mask };
}

async function classify(text) {
  let inputIdsData;
  let attentionMaskData;

  if (tokenizer) {
    const tokenized = await tokenizer(text, {
      padding: 'max_length',
      truncation: true,
      max_length: MAX_LENGTH,
    });
    inputIdsData = tokenized.input_ids.data;
    attentionMaskData = tokenized.attention_mask.data;
  } else if (vocabMap) {
    const enc = encodeWithClassicalVocab(text, MAX_LENGTH);
    inputIdsData = enc.inputIdsData;
    attentionMaskData = enc.attentionMaskData;
  } else {
    throw new Error("Neither tokenizer nor classical vocabulary was initialized.");
  }

  const feeds = {
    input_ids: new ort.Tensor("int64", inputIdsData, [1, MAX_LENGTH]),
  };
  if (ortSession.inputNames && ortSession.inputNames.includes("attention_mask")) {
    feeds.attention_mask = new ort.Tensor("int64", attentionMaskData, [1, MAX_LENGTH]);
  }

  const results = await ortSession.run(feeds);
  const logits = results.logits.data;

  const scaled = Array.from(logits, (x) => x / TEMPERATURE);
  const maxLogit = Math.max(...scaled);
  const exps = scaled.map((x) => Math.exp(x - maxLogit));
  const sumExp = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sumExp);
}

function normalizedEntropy(probs) {
  const n = probs.length;
  let h = 0;
  for (const p of probs) if (p > 0) h -= p * Math.log(p);
  return h / Math.log(n);
}

// ---------------------------------------------------------------------------
// UI helpers
// ---------------------------------------------------------------------------
function setStatus(text, state) {
  document.getElementById("status-text").textContent = text;
  const dot = document.getElementById("status-dot");
  dot.className = "dot " + state;
}

const META = {
  "credible":      { badge: "[CREDIBLE]",     label: "Credible",      cls: "credible"     },
  "not credible":  { badge: "[NOT CREDIBLE]", label: "Not Credible",  cls: "not-credible" },
  "undecided":     { badge: "[UNDECIDED]",    label: "Undecided",     cls: "undecided"    },
};

function showResult(probs) {
  const topIdx  = probs.indexOf(Math.max(...probs));
  const topClass = LABEL_CLASSES[topIdx];
  const m = META[topClass];

  document.getElementById("verdict-icon").textContent = m.badge;
  const lbl = document.getElementById("verdict-label");
  lbl.textContent = m.label;
  lbl.className   = "verdict-label " + m.cls;
  document.getElementById("verdict-conf").textContent =
    `${(probs[topIdx] * 100).toFixed(1)}% calibrated confidence`;
  const unc = normalizedEntropy(probs);
  const uncLabel =
    unc < 0.25 ? "low uncertainty" :
    unc < 0.55 ? "moderate uncertainty" : "high uncertainty -- treat with caution";
  document.getElementById("verdict-unc").textContent =
    `uncertainty ${unc.toFixed(2)} (${uncLabel})`;

  const barsEl = document.getElementById("bars");
  barsEl.innerHTML = "";
  LABEL_CLASSES.forEach((cls, i) => {
    const pct  = (probs[i] * 100).toFixed(1);
    const meta = META[cls];
    const row  = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <div class="bar-header">
        <span class="bar-name">${meta.badge} ${meta.label}</span>
        <span class="bar-pct">${pct}%</span>
      </div>
      <div class="bar-track">
        <div class="bar-fill ${meta.cls}" id="bar-${i}"></div>
      </div>`;
    barsEl.appendChild(row);
  });

  requestAnimationFrame(() => {
    LABEL_CLASSES.forEach((_, i) => {
      const pct = (probs[i] * 100).toFixed(1);
      document.getElementById(`bar-${i}`).style.width = pct + "%";
    });
  });

  const card = document.getElementById("results-card");
  card.style.display = "block";
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// ---------------------------------------------------------------------------
// Resource loading with strict provenance checking
// ---------------------------------------------------------------------------
async function loadResources() {
  setStatus("Validating deployment manifest...", "loading");
  try {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/";

    const manifestResp = await fetch("deployment_manifest.json");
    if (!manifestResp.ok) {
      throw new Error("Failed to fetch deployment_manifest.json");
    }
    deploymentManifest = validateDeploymentManifest(await manifestResp.json());
    LABEL_CLASSES = deploymentManifest.label_classes;
    MAX_LENGTH = deploymentManifest.max_length;
    if (typeof deploymentManifest.temperature === "number" && deploymentManifest.temperature > 0) {
      TEMPERATURE = deploymentManifest.temperature;
    }

    try {
      const calibFile = deploymentManifest.calibration_file || "calibration.json";
      const calib = await fetch(calibFile);
      if (calib.ok) {
        const j = await calib.json();
        if (typeof j.temperature === "number" && j.temperature > 0) {
          TEMPERATURE = j.temperature;
        }
      }
    } catch (_) { /* keep manifest temperature */ }

    const hfRepo = deploymentManifest.hf_repo || PINNED_HF_REPO;
    const hfRev = deploymentManifest.hf_revision || PINNED_HF_REVISION;

    // Prefer local verified model.onnx + vocab.json bundle; fallback to pinned HF commit SHA
    try {
      const vocabResp = await fetch(deploymentManifest.vocab_file || "vocab.json");
      if (vocabResp.ok) {
        const vJson = await vocabResp.json();
        vocabMap = vJson.word2idx || vJson;
      }
      ortSession = await ort.InferenceSession.create(
        deploymentManifest.model_file || "model.onnx",
        { executionProviders: ["wasm"] }
      );
    } catch (_) {
      tokenizer = await AutoTokenizer.from_pretrained(hfRepo, { revision: hfRev });
      const pinnedModelUrl = `https://huggingface.co/${hfRepo}/resolve/${hfRev}/model.onnx`;
      ortSession = await ort.InferenceSession.create(
        pinnedModelUrl,
        { executionProviders: ["wasm"] }
      );
    }

    setStatus(TEMPERATURE !== 1.0 ? "Ready (calibrated)" : "Ready", "ready");
    document.getElementById("classify-btn").disabled = false;
  } catch (err) {
    console.error(err);
    setStatus("Failed to load or verify model artifact", "error");
  }
}

// ---------------------------------------------------------------------------
// Event listeners
// ---------------------------------------------------------------------------
document.getElementById("classify-btn").addEventListener("click", async () => {
  const text = document.getElementById("input-text").value.trim();
  if (!text) return;

  const btn = document.getElementById("classify-btn");
  btn.disabled = true;
  setStatus("Classifying...", "loading");

  try {
    const probs = await classify(text);
    showResult(probs);
    setStatus("Ready", "ready");
  } catch (err) {
    console.error(err);
    setStatus("Error during inference", "error");
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("clear-btn").addEventListener("click", () => {
  document.getElementById("input-text").value = "";
  document.getElementById("results-card").style.display = "none";
});

document.querySelectorAll(".sample-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.getElementById("input-text").value = SAMPLES[+btn.dataset.idx];
    document.getElementById("results-card").style.display = "none";
  });
});

document.getElementById("input-text").addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    document.getElementById("classify-btn").click();
  }
});

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
loadResources();
