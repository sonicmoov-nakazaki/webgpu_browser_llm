import { getDevice } from "./gpu/device";
import { gpuVecAdd, cpuVecAdd } from "./kernels/vecadd";
import { gpuMatmul, cpuMatmul } from "./kernels/matmul_naive";
import { gpuSum, cpuSum } from "./kernels/reduction";
import { gpuTiledMatmul, type GemmVariant } from "./kernels/gemm";
import { cpuEmbedding, gpuEmbedding } from "./kernels/embedding";
import { cpuLayerNorm, gpuLayerNorm } from "./kernels/layernorm";
import { cpuSoftmax, gpuSoftmax } from "./kernels/softmax";
import { cpuAttention, gpuAttention } from "./kernels/attention";
import { loadSafetensors, type ModelWeights } from "./model/weights";
import { clearWeightCache, gpt2Forward } from "./model/gpt2";
import { tokenize, detokenize } from "./model/tokenizer";
import { generate } from "./inference/generate";
import { destroyGpuKVCache } from "./inference/kv_cache";
import { loadQ4Weights, type Q4ModelWeights } from "./model/weights_q4";
import { GPT2_MEDIUM, GPT2_SMALL } from "./model/config";

const app = document.getElementById("app")!;
const gpuInfo = document.getElementById("gpu-info")!;

function addResult(label: string, lines: string[], pass: boolean) {
  const div = document.createElement("div");
  div.className = `result ${pass ? "pass" : "fail"}`;
  div.textContent = `[${label}]\n${lines.join("\n")}`;
  app.appendChild(div);
}

async function main() {
  const device = await getDevice();

  const adapter = await navigator.gpu.requestAdapter();
  gpuInfo.textContent = `GPU: ${adapter?.info?.vendor ?? "unknown"} /
  ${adapter?.info?.architecture ?? "unknown"}`;

  // --- Vec Add ---
  const vecAddBtn = document.createElement("button");
  vecAddBtn.textContent = "Run Vec Add (1024)";
  app.appendChild(vecAddBtn);

  vecAddBtn.onclick = async () => {
    const n = 1024;
    const a = new Float32Array(n).map(() => Math.random());
    const b = new Float32Array(n).map(() => Math.random());

    const t0 = performance.now();
    const gpuResult = await gpuVecAdd(device, a, b);
    const gpuTime = performance.now() - t0;

    const t1 = performance.now();
    const cpuResult = cpuVecAdd(a, b);
    const cpuTime = performance.now() - t1;

    let maxError = 0;
    for (let i = 0; i < n; i++) {
      maxError = Math.max(maxError, Math.abs(gpuResult[i] - cpuResult[i]));
    }

    const pass = maxError < 1e-6;
    addResult(`Vec Add (${n})`, [
      `Max error: ${maxError.toExponential(4)}`,
      `GPU: ${gpuTime.toFixed(2)}ms / CPU: ${cpuTime.toFixed(2)}ms`,
      `Pass: ${pass}`,
    ], pass);
  };

  // --- Matmul ---
  const matmulDiv = document.createElement("div");
  const matmulSelect = document.createElement("select");
  [64, 128, 256, 512, 1024].forEach((s) => {
    const opt = document.createElement("option");
    opt.value = String(s);
    opt.textContent = `${s}x${s}`;
    matmulSelect.appendChild(opt);
  });
  const variantSelect = document.createElement("select");
  [
    "naive",
    "tiled",
    "tiled+vec4",
    "tiled+unroll",
    "tile-8x8"
  ].forEach((v) => {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    variantSelect.appendChild(opt);
  });
  const matmulBtn = document.createElement("button");
  matmulBtn.textContent = "Run Matmul";
  matmulDiv.appendChild(matmulSelect);
  matmulDiv.appendChild(matmulBtn);
  matmulDiv.appendChild(variantSelect);
  app.appendChild(matmulDiv);

  matmulBtn.onclick = async () => {
    const size = Number(matmulSelect.value);
    const M = size, N = size, K = size;
    const a = new Float32Array(M * K).map(() => Math.random());
    const b = new Float32Array(K * N).map(() => Math.random());
    const variant = variantSelect.value;

    const t0 = performance.now();
    let gpuResult: Float32Array = new Float32Array;
    switch (variant) {
      case "naive":
        gpuResult = await gpuMatmul(device, a, b, M, N, K);
        break;
      default:
        gpuResult = await gpuTiledMatmul(device, a, b, M, N, K, variant as GemmVariant);
        break;
    }
    const gpuTime = performance.now() - t0;

    const t1 = performance.now();
    const cpuResult = cpuMatmul(a, b, M, N, K);
    const cpuTime = performance.now() - t1;

    let maxError = 0;
    for (let i = 0; i < M * N; i++) {
      maxError = Math.max(maxError, Math.abs(gpuResult[i] - cpuResult[i]));
    }

    const gflops = (2 * M * N * K) / (gpuTime * 1e6);
    const pass = maxError < 1e-3;
    addResult(`${variant} Matmul ${M}x${K} * ${K}x${N}`, [
      `Max error: ${maxError.toExponential(4)}`,
      `GPU: ${gpuTime.toFixed(2)}ms (${gflops.toFixed(2)} GFLOPS) / CPU: ${cpuTime.toFixed(2)}ms`,
      `Speedup: ${(cpuTime / gpuTime).toFixed(1)}x`,
      `Pass: ${pass}`,
    ], pass);
  };

  // --- Reduction ---
  const reductionBtn = document.createElement("button");
  reductionBtn.textContent = "Run Reduction (100000)";
  app.appendChild(reductionBtn);

  reductionBtn.onclick = async () => {
    const n = 100000;
    const data = new Float32Array(n).map(() => Math.random());

    const t0 = performance.now();
    const gpuResult = await gpuSum(device, data);
    const gpuTime = performance.now() - t0;

    const t1 = performance.now();
    const cpuResult = cpuSum(data);
    const cpuTime = performance.now() - t1;

    const relError = Math.abs(gpuResult - cpuResult) / Math.abs(cpuResult);
    const pass = relError < 1e-4;
    addResult(`Reduction Sum (${n})`, [
      `GPU: ${gpuResult.toFixed(6)} / CPU: ${cpuResult.toFixed(6)}`,
      `Relative error: ${relError.toExponential(4)}`,
      `GPU: ${gpuTime.toFixed(2)}ms / CPU: ${cpuTime.toFixed(2)}ms`,
      `Pass: ${pass}`,
    ], pass);
  };

  // --- Embedding ---
  const embeddingBtn = document.createElement("button");
  embeddingBtn.textContent = "Run Embedding";
  app.appendChild(embeddingBtn);

  embeddingBtn.onclick = async () => {
    const vocab_size = 1000;
    const embed_dim = 768;
    const seq_len = 64;

    const table = new Float32Array(vocab_size * embed_dim).map(() => Math.random());
    const indices = new Uint32Array(seq_len).map(() => Math.floor(Math.random() * vocab_size));

    const t0 = performance.now();
    const gpuResult = await gpuEmbedding(device, table, indices, embed_dim);
    const gpuTime = performance.now() - t0;

    const t1 = performance.now();
    const cpuResult = cpuEmbedding(table, indices, embed_dim);
    const cpuTime = performance.now() - t1;

    let maxError = 0;
    for (let i = 0; i < seq_len * embed_dim; i++) {
      maxError = Math.max(maxError, Math.abs(gpuResult[i] - cpuResult[i]));
    }

    const pass = maxError === 0;
    addResult(`Embedding (vocab=${vocab_size}, dim=${embed_dim}, seq=${seq_len})`, [
      `Max error: ${maxError}`,
      `GPU: ${gpuTime.toFixed(2)}ms / CPU: ${cpuTime.toFixed(2)}ms`,
      `Pass: ${pass}`,
    ], pass);
  };

  // --- LayerNorm ---
  const layerNormBtn = document.createElement("button");
  layerNormBtn.textContent = "Run LayerNorm";
  app.appendChild(layerNormBtn);

  layerNormBtn.onclick = async () => {
    const seq_len = 64;
    const embed_dim = 768;

    const input = new Float32Array(seq_len * embed_dim).map(() => Math.random() * 2 - 1);
    const gamma = new Float32Array(embed_dim).map(() => Math.random() * 0.5 + 0.75);
    const beta = new Float32Array(embed_dim).map(() => Math.random() * 0.1);

    const t0 = performance.now();
    const gpuResult = await gpuLayerNorm(device, input, gamma, beta, seq_len, embed_dim);
    const gpuTime = performance.now() - t0;

    const t1 = performance.now();
    const cpuResult = cpuLayerNorm(input, gamma, beta, seq_len, embed_dim);
    const cpuTime = performance.now() - t1;

    let maxError = 0;
    for (let i = 0; i < seq_len * embed_dim; i++) {
      maxError = Math.max(maxError, Math.abs(gpuResult[i] - cpuResult[i]));
    }

    const pass = maxError < 1e-4;
    addResult(`LayerNorm (seq=${seq_len}, dim=${embed_dim})`, [
      `Max error: ${maxError.toExponential(4)}`,
      `GPU: ${gpuTime.toFixed(2)}ms / CPU: ${cpuTime.toFixed(2)}ms`,
      `Pass: ${pass}`,
    ], pass);
  };

  // --- Softmax ---
  const softmaxBtn = document.createElement("button");
  softmaxBtn.textContent = "Run Softmax";
  app.appendChild(softmaxBtn);

  softmaxBtn.onclick = async () => {
    const rows = 64;
    const cols = 768;
    const input = new Float32Array(rows * cols).map(() => Math.random() * 10 - 5);

    const t0 = performance.now();
    const gpuResult = await gpuSoftmax(device, input, rows, cols);
    const gpuTime = performance.now() - t0;

    const t1 = performance.now();
    const cpuResult = cpuSoftmax(input, rows, cols);
    const cpuTime = performance.now() - t1;

    let maxError = 0;
    for (let i = 0; i < rows * cols; i++) {
      maxError = Math.max(maxError, Math.abs(gpuResult[i] - cpuResult[i]));
    }

    const pass = maxError < 1e-5;
    addResult(`Softmax (rows=${rows}, cols=${cols})`, [
      `Max error: ${maxError.toExponential(4)}`,
      `GPU: ${gpuTime.toFixed(2)}ms / CPU: ${cpuTime.toFixed(2)}ms`,
      `Pass: ${pass}`,
    ], pass);
  };

  // --- Attention ---
  const attentionBtn = document.createElement("button");
  attentionBtn.textContent = "Run Attention";
  app.appendChild(attentionBtn);

  attentionBtn.onclick = async () => {
    const seq_len = 16;
    const embed_dim = 64;
    const n_heads = 4;

    const input = new Float32Array(seq_len * embed_dim).map(() => Math.random() * 0.1);
    const wQ = new Float32Array(embed_dim * embed_dim).map(() => Math.random() * 0.02 - 0.01);
    const wK = new Float32Array(embed_dim * embed_dim).map(() => Math.random() * 0.02 - 0.01);
    const wV = new Float32Array(embed_dim * embed_dim).map(() => Math.random() * 0.02 - 0.01);
    const wO = new Float32Array(embed_dim * embed_dim).map(() => Math.random() * 0.02 - 0.01);

    const t0 = performance.now();
    const gpuResult = await gpuAttention(device, input, wQ, wK, wV, wO, seq_len, embed_dim,
      n_heads);
    const gpuTime = performance.now() - t0;

    const t1 = performance.now();
    const cpuResult = cpuAttention(input, wQ, wK, wV, wO, seq_len, embed_dim, n_heads);
    const cpuTime = performance.now() - t1;

    let maxError = 0;
    for (let i = 0; i < seq_len * embed_dim; i++) {
      maxError = Math.max(maxError, Math.abs(gpuResult[i] - cpuResult[i]));
    }

    const pass = maxError < 1e-3;
    addResult(`Attention (seq=${seq_len}, dim=${embed_dim}, heads=${n_heads})`, [
      `Max error: ${maxError.toExponential(4)}`,
      `GPU: ${gpuTime.toFixed(2)}ms / CPU: ${cpuTime.toFixed(2)}ms`,
      `Pass: ${pass}`,
    ], pass);
  };

  // --- GPT-2 Forward ---
  const gpt2Div = document.createElement("div");
  const gpt2Input = document.createElement("input");
  gpt2Input.type = "text";
  gpt2Input.value = "Hello, I am";
  gpt2Input.style.width = "300px";
  const gpt2Btn = document.createElement("button");
  gpt2Btn.textContent = "Run GPT-2 Forward";
  gpt2Div.appendChild(gpt2Input);
  gpt2Div.appendChild(gpt2Btn);
  app.appendChild(gpt2Div);

  let weightsCache: Awaited<ReturnType<typeof loadSafetensors>> | null = null;
  let q4WeightsCache: Q4ModelWeights | null = null;

  gpt2Btn.onclick = async () => {
    gpt2Btn.disabled = true;
    gpt2Btn.textContent = "Loading...";

    if (!weightsCache) {
      weightsCache = await loadSafetensors("/models/gpt2/model.safetensors");
    }

    gpt2Btn.textContent = "Running...";

    const tokens = tokenize(gpt2Input.value);

    const t0 = performance.now();
    const result = await gpt2Forward(device, tokens, weightsCache);
    const elapsed = performance.now() - t0;
    destroyGpuKVCache(result.cache);
    const logits = result;

    // 最後のトークンのlogitsから次のトークンを取得（greedy）
    const vocabSize = 50257;
    const lastLogits = logits.logits.slice((tokens.length - 1) * vocabSize, tokens.length * vocabSize);

    let maxIdx = 0;
    let maxVal = -Infinity;
    for (let i = 0; i < vocabSize; i++) {
      if (lastLogits[i] > maxVal) {
        maxVal = lastLogits[i];
        maxIdx = i;
      }
    }

    const nextToken = detokenize([maxIdx]);

    addResult("GPT-2 Forward", [
      `Input: "${gpt2Input.value}"`,
      `Tokens: [${Array.from(tokens).join(", ")}]`,
      `Next token: "${nextToken}" (id=${maxIdx})`,
      `Time: ${elapsed.toFixed(0)}ms`,
    ], true);

    gpt2Btn.disabled = false;
    gpt2Btn.textContent = "Run GPT-2 Forward";
  };

  // --- GPT-2 Generate ---
  const genDiv = document.createElement("div");
  const genInput = document.createElement("input");
  genInput.type = "text";
  genInput.value = "Hello, I am";
  genInput.style.width = "300px";
  const genCount = document.createElement("input");
  genCount.type = "number";
  genCount.value = "10";
  genCount.style.width = "60px";
  const kvLabel = document.createElement("label");
  const kvCheckbox = document.createElement("input");
  kvCheckbox.type = "checkbox";
  kvCheckbox.checked = true;
  kvLabel.appendChild(kvCheckbox);
  kvLabel.appendChild(document.createTextNode("KV Cache"));
  const genBtn = document.createElement("button");
  genBtn.textContent = "Generate";
  genDiv.appendChild(genInput);
  genDiv.appendChild(genCount);
  genDiv.appendChild(kvLabel);
  genDiv.appendChild(genBtn);
  app.appendChild(genDiv);
  const q4Label = document.createElement("label");
  const q4Checkbox = document.createElement("input");
  q4Checkbox.type = "checkbox";
  q4Checkbox.checked = false;
  const modelselect = document.createElement("select");
  modelselect.innerHTML = `
    <option value="gpt2">GPT-2 Small</option>
    <option value="gpt2-medium">GPT-2 Medium</option>
  `;
  q4Label.appendChild(q4Checkbox);
  q4Label.appendChild(document.createTextNode("Use Q4 Weights"));
  genDiv.appendChild(q4Label);
  genDiv.appendChild(modelselect);

  const fp32Cache = new Map<string, ModelWeights>();
  const q4Cache = new Map<string, Q4ModelWeights>();

  genBtn.onclick = async () => {
    genBtn.disabled = true;
    const model = modelselect.value;
    const MODEL_MAP = {
      "gpt2": {
        config: GPT2_SMALL,
        fp32: "models/gpt2/model.safetensors",
        q4: "models/gpt2/model_q4.bin"
      },
      "gpt2-medium": {
        config: GPT2_MEDIUM,
        fp32: null,
        q4: "models/gpt2-medium/model_q4.bin"
      },
    };

    const modelInfo = MODEL_MAP[model as keyof typeof MODEL_MAP];

    genBtn.textContent = "Loading weights...";

    const useQ4 = q4Checkbox.checked;

    let weights: ModelWeights | Q4ModelWeights;
    if (useQ4) {
      genBtn.textContent = "Loading Q4 weights...";
      if (!q4Cache.has(model)) {
        const q4Weights = await loadQ4Weights(`/${modelInfo.q4}`);
        q4Cache.set(model, q4Weights);
      }
      weights = q4Cache.get(model)!;
    } else {
      genBtn.textContent = "Using full precision weights...";
      if (!modelInfo.fp32) {
        alert("this model supports Q4 only");
        genBtn.disabled = false;
        genBtn.textContent = "Generate";
        return;
      }

      if (!fp32Cache.has(model)) {
        const fp32Weights = await loadSafetensors(`/${modelInfo.fp32}`);
        fp32Cache.set(model, fp32Weights);
      }
      weights = fp32Cache.get(model)!;
    }

    genBtn.textContent = "Generating...";

    const inputTokens = tokenize(genInput.value);
    const maxTokens = Number(genCount.value);

    const useKVCache = kvCheckbox.checked;

    const t0 = performance.now();
    const allTokens = await generate(device, weights, inputTokens, {
      maxTokens,
      topK: 40,
      temperature: 0.8,
      useKVCache,
      quantized: useQ4,
      config: modelInfo.config,
      onToken: (token, elapsed) => {
        console.log(`Token: "${detokenize([token])}" (${elapsed.toFixed(0)}ms)`);
      },
    });

    const totalTime = performance.now() - t0;
    const generatedTokens = allTokens.slice(inputTokens.length);
    const generatedText = detokenize(generatedTokens);
    const tokPerSec = generatedTokens.length / (totalTime / 1000);

    addResult(`GPT-2 Generate (KV Cache: ${useKVCache ? "ON" : "OFF"})`, [
      `Input: "${genInput.value}"`,
      `Output: "${genInput.value}${generatedText}"`,
      `Tokens: ${generatedTokens.length}`,
      `Time: ${(totalTime / 1000).toFixed(1)}s`,
      `Speed: ${tokPerSec.toFixed(2)} tok/s`,
    ], true);

    genBtn.disabled = false;
    genBtn.textContent = "Generate";
  };

  modelselect.onchange = () => {
    clearWeightCache();
    if (modelselect.value === "gpt2-medium") {
      q4Checkbox.checked = true;
      q4Checkbox.disabled = true;
    } else {
      q4Checkbox.disabled = false;
    }
  };

}

main().catch((e) => {
  app.textContent = `Error: ${e.message}`;
});