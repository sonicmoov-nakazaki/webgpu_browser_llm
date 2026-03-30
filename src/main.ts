import { getDevice } from "./gpu/device";
import { loadSafetensors, type ModelWeights } from "./model/weights";
import { clearWeightCache } from "./model/gpt2";
import { tokenize, detokenize } from "./model/tokenizer";
import { generate } from "./inference/generate";
import { loadQ4Weights, type Q4ModelWeights } from "./model/weights_q4";
import { GPT2_MEDIUM, GPT2_SMALL } from "./model/config";

const app = document.getElementById("app")!;
const gpuInfo = document.getElementById("gpu-info")!;

const MODEL_MAP = {
  "gpt2": {
    config: GPT2_SMALL,
    fp32: "models/gpt2/model.safetensors",
    q4: "models/gpt2/model_q4.bin",
  },
  "gpt2-medium": {
    config: GPT2_MEDIUM,
    fp32: null,
    q4: "models/gpt2-medium/model_q4.bin",
  },
} as const;

async function main() {
  const device = await getDevice();

  const adapter = await navigator.gpu.requestAdapter();
  gpuInfo.textContent = `GPU: ${adapter?.info?.vendor ?? "unknown"} / ${adapter?.info?.architecture ?? "unknown"}`;

  // --- UI ---
  app.innerHTML = `
    <div class="controls">
      <textarea id="prompt" placeholder="Enter a prompt...">Hello, I am</textarea>
      <div class="row">
        <select id="model">
          <option value="gpt2">GPT-2 Small</option>
          <option value="gpt2-medium">GPT-2 Medium</option>
        </select>
        <label><input type="checkbox" id="q4"> Q4</label>
        <label><input type="checkbox" id="kv-cache" checked> KV Cache</label>
        <label>Tokens <input type="number" id="max-tokens" value="50" min="1" max="200"></label>
        <button id="generate">Generate</button>
      </div>
    </div>
    <div class="output" id="output"></div>
    <div class="stats" id="stats"></div>
  `;

  const promptEl = document.getElementById("prompt") as HTMLTextAreaElement;
  const modelEl = document.getElementById("model") as HTMLSelectElement;
  const q4El = document.getElementById("q4") as HTMLInputElement;
  const kvEl = document.getElementById("kv-cache") as HTMLInputElement;
  const maxTokensEl = document.getElementById("max-tokens") as HTMLInputElement;
  const generateBtn = document.getElementById("generate") as HTMLButtonElement;
  const outputEl = document.getElementById("output")!;
  const statsEl = document.getElementById("stats")!;

  const fp32Cache = new Map<string, ModelWeights>();
  const q4Cache = new Map<string, Q4ModelWeights>();

  modelEl.onchange = () => {
    clearWeightCache();
    if (modelEl.value === "gpt2-medium") {
      q4El.checked = true;
      q4El.disabled = true;
    } else {
      q4El.disabled = false;
    }
  };

  generateBtn.onclick = async () => {
    const promptText = promptEl.value.trim();
    if (!promptText) return;

    generateBtn.disabled = true;
    const model = modelEl.value as keyof typeof MODEL_MAP;
    const modelInfo = MODEL_MAP[model];
    const useQ4 = q4El.checked;

    // Load weights
    generateBtn.textContent = "Loading weights...";
    let weights: ModelWeights | Q4ModelWeights;
    if (useQ4) {
      if (!q4Cache.has(model)) {
        q4Cache.set(model, await loadQ4Weights(`/${modelInfo.q4}`));
      }
      weights = q4Cache.get(model)!;
    } else {
      if (!modelInfo.fp32) {
        alert("This model supports Q4 only");
        generateBtn.disabled = false;
        generateBtn.textContent = "Generate";
        return;
      }
      if (!fp32Cache.has(model)) {
        fp32Cache.set(model, await loadSafetensors(`/${modelInfo.fp32}`));
      }
      weights = fp32Cache.get(model)!;
    }

    // Generate
    generateBtn.textContent = "Generating...";
    outputEl.style.display = "block";
    statsEl.style.display = "none";
    outputEl.innerHTML = `<span class="prompt-text">${escapeHtml(promptText)}</span><span class="generated-text"></span>`;
    const generatedSpan = outputEl.querySelector(".generated-text")!;

    const inputTokens = tokenize(promptText);
    const maxTokens = Number(maxTokensEl.value);
    const useKVCache = kvEl.checked;

    const t0 = performance.now();
    const allTokens = await generate(device, weights, inputTokens, {
      maxTokens,
      topK: 40,
      temperature: 0.8,
      useKVCache,
      quantized: useQ4,
      config: modelInfo.config,
      onToken: (token) => {
        generatedSpan.textContent += detokenize([token]);
      },
    });

    const totalTime = performance.now() - t0;
    const generatedTokens = allTokens.slice(inputTokens.length);
    const tokPerSec = generatedTokens.length / (totalTime / 1000);

    statsEl.style.display = "block";
    statsEl.textContent = `${generatedTokens.length} tokens in ${(totalTime / 1000).toFixed(1)}s — ${tokPerSec.toFixed(2)} tok/s`;

    generateBtn.disabled = false;
    generateBtn.textContent = "Generate";
  };
}

function escapeHtml(text: string): string {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

main().catch((e) => {
  app.textContent = `Error: ${e.message}`;
});
