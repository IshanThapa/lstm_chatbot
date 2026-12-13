const messagesEl = document.getElementById("messages");
const emptyStateEl = document.getElementById("empty-state");
const chatForm = document.getElementById("chat-form");
const promptInput = document.getElementById("prompt-input");
const sendBtn = document.getElementById("send-btn");
const reloadBtn = document.getElementById("reload-btn");
const clearBtn = document.getElementById("clear-btn");
const statusPill = document.getElementById("status-pill");
const statusText = document.getElementById("status-text");
const missingBanner = document.getElementById("missing-banner");
const expectedPathEl = document.getElementById("expected-path");
const contextIndicator = document.getElementById("context-indicator");
const modeIndicator = document.getElementById("mode-indicator");
const metaVocab = document.getElementById("meta-vocab");
const metaLoss = document.getElementById("meta-loss");
const metaChunks = document.getElementById("meta-chunks");
const metaChunkLen = document.getElementById("meta-chunk-len");
const settingsPanel = document.getElementById("settings-panel");
const toggleSettingsBtn = document.getElementById("toggle-settings-btn");
const resetSettingsBtn = document.getElementById("reset-settings-btn");

const strategyButtons = document.querySelectorAll("#strategy-segmented .seg-btn");
const modeButtons = document.querySelectorAll("#mode-segmented .seg-btn");
const decodingGroup = document.getElementById("decoding-group");
const bm25Controls = document.getElementById("bm25-controls");
const samplingControls = document.getElementById("sampling-controls");
const beamControls = document.getElementById("beam-controls");

const sliders = {
  maxTurns: document.getElementById("max-turns"),
  minReplyLen: document.getElementById("min-reply-len"),
  maxReplyLen: document.getElementById("max-reply-len"),
  topKChunks: document.getElementById("top-k-chunks"),
  bm25Threshold: document.getElementById("bm25-threshold"),
  temperature: document.getElementById("temperature"),
  topK: document.getElementById("top-k"),
  topP: document.getElementById("top-p"),
  repPenalty: document.getElementById("rep-penalty"),
  beamWidth: document.getElementById("beam-width"),
  lengthPenalty: document.getElementById("length-penalty"),
};

const sliderLabels = {
  maxTurns: document.getElementById("max-turns-val"),
  minReplyLen: document.getElementById("min-reply-len-val"),
  maxReplyLen: document.getElementById("max-reply-len-val"),
  topKChunks: document.getElementById("top-k-chunks-val"),
  bm25Threshold: document.getElementById("bm25-threshold-val"),
  temperature: document.getElementById("temperature-val"),
  topK: document.getElementById("top-k-val"),
  topP: document.getElementById("top-p-val"),
  repPenalty: document.getElementById("rep-penalty-val"),
  beamWidth: document.getElementById("beam-width-val"),
  lengthPenalty: document.getElementById("length-penalty-val"),
};

let currentStrategy = "hybrid";
let currentMode = "sample";
let historyTurns = []; // chronological list of utterances (user + bot)
let isSending = false;

function updateModeUI() {
  strategyButtons.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.strategy === currentStrategy);
  });
  modeButtons.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === currentMode);
  });

  const usesLstm = currentStrategy !== "bm25";
  const usesBm25 = currentStrategy !== "lstm";
  decodingGroup.classList.toggle("hidden", !usesLstm);
  bm25Controls.classList.toggle("hidden", !usesBm25);
  samplingControls.classList.toggle("hidden", !usesLstm || currentMode !== "sample");
  beamControls.classList.toggle("hidden", !usesLstm || currentMode !== "beam");

  if (currentStrategy === "bm25") {
    modeIndicator.textContent = `Strategy: BM25 Retrieval (top ${sliders.topKChunks.value})`;
  } else if (currentStrategy === "hybrid") {
    modeIndicator.textContent = `Strategy: Hybrid BM25 + LSTM (${currentMode})`;
  } else if (currentMode === "sample") {
    modeIndicator.textContent = `Mode: Top-k / Top-p (T=${Number(sliders.temperature.value).toFixed(2)})`;
  } else if (currentMode === "beam") {
    modeIndicator.textContent = `Mode: Beam Search (w=${sliders.beamWidth.value})`;
  } else {
    modeIndicator.textContent = "Mode: Greedy";
  }
}

function updateContextIndicator() {
  const maxT = Number(sliders.maxTurns.value);
  const used = Math.min(historyTurns.length, Math.max(maxT - 1, 0));
  contextIndicator.textContent = `Context memory: ${used} / ${maxT} turns`;
}

function syncSliders() {
  sliderLabels.maxTurns.textContent = sliders.maxTurns.value;
  sliderLabels.minReplyLen.textContent = sliders.minReplyLen.value;
  sliderLabels.maxReplyLen.textContent = sliders.maxReplyLen.value;
  sliderLabels.topKChunks.textContent = sliders.topKChunks.value;
  sliderLabels.bm25Threshold.textContent = Number(sliders.bm25Threshold.value).toFixed(1);
  sliderLabels.temperature.textContent = Number(sliders.temperature.value).toFixed(2);
  sliderLabels.topK.textContent = sliders.topK.value;
  sliderLabels.topP.textContent = Number(sliders.topP.value).toFixed(2);
  sliderLabels.repPenalty.textContent = Number(sliders.repPenalty.value).toFixed(2);
  sliderLabels.beamWidth.textContent = sliders.beamWidth.value;
  sliderLabels.lengthPenalty.textContent = Number(sliders.lengthPenalty.value).toFixed(2);
  updateModeUI();
  updateContextIndicator();
}

async function refreshHealth(endpoint = "/api/health", method = "GET") {
  try {
    const res = await fetch(endpoint, { method });
    const data = await res.json();
    expectedPathEl.textContent = data.model_path || "c:\\z\\Antigravity_Colab\\movie_chatbot_step2.pt";

    metaChunks.textContent = data.bm25_ready ? data.bm25_chunks.toLocaleString() : "Not built";
    metaChunkLen.textContent = data.bm25_ready ? `${data.avg_chunk_tokens} tok` : "—";

    statusPill.classList.remove("status-loading", "status-ready", "status-missing", "status-error");
    if (data.model_loaded || data.bm25_ready) {
      statusPill.classList.add("status-ready");
      const bm25Label = data.bm25_ready ? "BM25" : "No BM25";
      const lstmLabel = data.model_loaded ? data.device.toUpperCase() : "No LSTM";
      statusText.textContent = `Ready · ${bm25Label} + ${lstmLabel}`;
      missingBanner.classList.toggle("hidden", Boolean(data.model_loaded));
      metaVocab.textContent = data.vocab_size ? data.vocab_size.toLocaleString() : "—";
      if (data.best_val_loss) {
        metaLoss.textContent = `${data.best_val_loss.toFixed(2)} / ${Math.exp(data.best_val_loss).toFixed(2)}`;
      }
    } else {
      statusPill.classList.add("status-missing");
      statusText.textContent = "Model Missing";
      missingBanner.classList.remove("hidden");
      metaVocab.textContent = "Not loaded";
    }
  } catch (err) {
    statusPill.classList.remove("status-loading", "status-ready", "status-missing");
    statusPill.classList.add("status-error");
    statusText.textContent = "Server Offline";
  }
}

function appendMessage(role, text, meta = "", retrievedChunks = []) {
  emptyStateEl.classList.add("hidden");
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  bubble.textContent = text;
  row.appendChild(bubble);

  if (retrievedChunks && retrievedChunks.length > 0) {
    const details = document.createElement("details");
    details.className = "chunk-drawer";
    const summary = document.createElement("summary");
    summary.textContent = `Semantic Chunks (${retrievedChunks.length}) · Top BM25 ${retrievedChunks[0].bm25_score}`;
    details.appendChild(summary);

    retrievedChunks.forEach((chunk, idx) => {
      const card = document.createElement("div");
      card.className = "chunk-item";
      const header = document.createElement("div");
      header.className = "chunk-item-header";
      header.textContent = `#${idx + 1} · Movie ${chunk.movie_id} · BM25 ${chunk.bm25_score} · ${chunk.token_count} tok`;
      const pre = document.createElement("pre");
      pre.className = "chunk-item-text";
      pre.textContent = chunk.chunk_text;
      card.appendChild(header);
      card.appendChild(pre);
      details.appendChild(card);
    });
    row.appendChild(details);
  }

  if (meta) {
    const metaEl = document.createElement("div");
    metaEl.className = "msg-meta";
    metaEl.textContent = meta;
    row.appendChild(metaEl);
  }

  messagesEl.appendChild(row);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return row;
}

function appendTyping() {
  emptyStateEl.classList.add("hidden");
  const row = document.createElement("div");
  row.className = "msg-row bot";
  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  bubble.innerHTML = `<span class="typing-dots"><span></span><span></span><span></span></span>`;
  row.appendChild(bubble);
  messagesEl.appendChild(row);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return row;
}

async function sendMessage(text) {
  const clean = text.trim();
  if (!clean || isSending) return;

  isSending = true;
  sendBtn.disabled = true;
  promptInput.value = "";
  promptInput.style.height = "auto";

  appendMessage("user", clean);
  const typingRow = appendTyping();

  const maxTurns = Number(sliders.maxTurns.value);
  const priorHistory = historyTurns.slice(-Math.max(maxTurns - 1, 0));

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: clean,
        history: priorHistory,
        strategy: currentStrategy,
        mode: currentMode,
        max_turns: maxTurns,
        min_reply_len: Number(sliders.minReplyLen.value),
        max_reply_len: Number(sliders.maxReplyLen.value),
        top_k_chunks: Number(sliders.topKChunks.value),
        bm25_threshold: Number(sliders.bm25Threshold.value),
        temperature: Number(sliders.temperature.value),
        top_k: Number(sliders.topK.value),
        top_p: Number(sliders.topP.value),
        repetition_penalty: Number(sliders.repPenalty.value),
        beam_width: Number(sliders.beamWidth.value),
        length_penalty: Number(sliders.lengthPenalty.value),
      }),
    });

    const data = await res.json();
    typingRow.remove();

    if (!res.ok) {
      appendMessage("bot", data.detail || "Failed to generate reply.", "Error");
      await refreshHealth();
    } else {
      const scorePart = data.bm25_score != null ? ` · BM25 ${data.bm25_score}` : "";
      const meta = `${data.latency_ms} ms · ${data.tokens} tok · ${data.source.toUpperCase()}${scorePart}`;
      appendMessage("bot", data.reply, meta, data.retrieved_chunks || []);
      historyTurns.push(clean, data.reply);
      updateContextIndicator();
    }
  } catch (err) {
    typingRow.remove();
    appendMessage("bot", "Network error communicating with FastAPI server.", "Error");
  } finally {
    isSending = false;
    sendBtn.disabled = false;
    promptInput.focus();
  }
}

// Event listeners
chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage(promptInput.value);
});

promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage(promptInput.value);
  }
});

promptInput.addEventListener("input", () => {
  promptInput.style.height = "auto";
  promptInput.style.height = `${Math.min(promptInput.scrollHeight, 120)}px`;
});

document.querySelectorAll(".starter-chip").forEach((chip) => {
  chip.addEventListener("click", () => sendMessage(chip.dataset.prompt));
});

strategyButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    currentStrategy = btn.dataset.strategy;
    updateModeUI();
  });
});

modeButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    currentMode = btn.dataset.mode;
    updateModeUI();
  });
});

Object.values(sliders).forEach((el) => {
  el.addEventListener("input", syncSliders);
});

resetSettingsBtn.addEventListener("click", () => {
  currentStrategy = "hybrid";
  currentMode = "sample";
  sliders.maxTurns.value = "3";
  sliders.minReplyLen.value = "5";
  sliders.maxReplyLen.value = "48";
  sliders.topKChunks.value = "5";
  sliders.bm25Threshold.value = "3.0";
  sliders.temperature.value = "0.50";
  sliders.topK.value = "20";
  sliders.topP.value = "0.80";
  sliders.repPenalty.value = "1.25";
  sliders.beamWidth.value = "5";
  sliders.lengthPenalty.value = "1.10";
  syncSliders();
});

reloadBtn.addEventListener("click", async () => {
  reloadBtn.disabled = true;
  await refreshHealth("/api/reload", "POST");
  reloadBtn.disabled = false;
});

clearBtn.addEventListener("click", () => {
  historyTurns = [];
  messagesEl.querySelectorAll(".msg-row").forEach((n) => n.remove());
  emptyStateEl.classList.remove("hidden");
  updateContextIndicator();
});

toggleSettingsBtn.addEventListener("click", () => {
  settingsPanel.classList.toggle("open");
});

syncSliders();
refreshHealth();
