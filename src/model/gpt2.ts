import { createGpuKVCache, appendToGpuCache, type GpuKVCache } from "../inference/kv_cache";
import { gpuCausalMaskScale } from "../kernels/causal_mask";
import { gpuEmbeddingBuf } from "../kernels/embedding";
import { gpuGeluBuf } from "../kernels/gelu";
import { gpuTiledMatmulBuf } from "../kernels/gemm";
import { gpuHeadScatter } from "../kernels/head_scatter";
import { gpuLayerNormBuf } from "../kernels/layernorm";
import { gpuSoftmaxBuf } from "../kernels/softmax";
import { cpuTranspose, gpuSlice, gpuTranspose } from "../kernels/tensor_ops";
import { gpuVecAddBuf } from "../kernels/vecadd";
import { createEmptyStorageBuffer, createStorageBuffer, readBuffer } from "../gpu/buffer";
import { GPT2_SMALL, type GPT2Config } from "./config";
import { getTensor, type ModelWeights } from "./weights";
import { createQ4GpuBuffers, getF32Tensor, getQ4Tensor, type Q4GpuBuffer, type Q4ModelWeights } from "./weights_q4";
import { gpuTiledMatmulQ4Buf } from "../kernels/gemm_q4";

const weightBufCache = new Map<string, GPUBuffer>();

function getWeightBuf(device: GPUDevice, weights: ModelWeights | Q4ModelWeights, name: string): GPUBuffer {
    let buf = weightBufCache.get(name);
    if (!buf) {
        buf = createStorageBuffer(device, getTensorCompat(weights, name));
        weightBufCache.set(name, buf);
    }
    return buf;
}

const q4BufCache = new Map<string, Q4GpuBuffer>();

const getQ4WeightBuf = (
    device: GPUDevice,
    weights: Q4ModelWeights,
    name: string
): Q4GpuBuffer => {
    let bufs = q4BufCache.get(name);
    if (!bufs) {
        const q4 = getQ4Tensor(weights, name);
        bufs = createQ4GpuBuffers(device, q4);
        q4BufCache.set(name, bufs);
    }
    return bufs;
}

let wteTBuf: GPUBuffer | null = null;

const broadcastBias = (
    bias: Float32Array, seq_len: number,
): Float32Array => {
    const result = new Float32Array(seq_len * bias.length);
    for (let i = 0; i < seq_len; i++) {
        result.set(bias, i * bias.length);
    }
    return result;
}

function getBiasBuf(device: GPUDevice, weights: ModelWeights | Q4ModelWeights, name: string, seq_len: number): GPUBuffer {
    const cacheKey = `${name}:broadcast:${seq_len}`;
    let buf = weightBufCache.get(cacheKey);
    if (!buf) {
        const bias = getTensorCompat(weights, name);
        buf = createStorageBuffer(device, broadcastBias(bias, seq_len));
        weightBufCache.set(cacheKey, buf);
    }
    return buf;
}

const multiHeadAttentionGpu = (
    device: GPUDevice,
    Q: GPUBuffer,
    fullK: GPUBuffer,
    fullV: GPUBuffer,
    seq_len: number,
    total_len: number,
    embed_dim: number,
    n_heads: number,
    encoder: GPUCommandEncoder,
    tempBufs: GPUBuffer[],
): GPUBuffer => {
    const d_k = embed_dim / n_heads;
    const outputBuf = createEmptyStorageBuffer(device, seq_len * embed_dim * 4);

    for (let h = 0; h < n_heads; h++) {
        const hQ = gpuSlice(device, Q, seq_len, embed_dim, h * d_k, (h + 1) * d_k, encoder);
        const hK = gpuSlice(device, fullK, total_len, embed_dim, h * d_k, (h + 1) * d_k, encoder);
        const hV = gpuSlice(device, fullV, total_len, embed_dim, h * d_k, (h + 1) * d_k, encoder);

        const KT = gpuTranspose(device, hK, total_len, d_k, encoder);
        tempBufs.push(hK);

        const scoresBuf = gpuTiledMatmulBuf(device, hQ, KT, seq_len, total_len, d_k, "tiled", encoder);
        tempBufs.push(hQ, KT);

        const scale = 1 / Math.sqrt(d_k);
        const pos_offset = total_len - seq_len;
        const maskedBuf = gpuCausalMaskScale(device, scoresBuf, seq_len, total_len, pos_offset, scale, encoder);
        tempBufs.push(scoresBuf);

        const weightsBuf = gpuSoftmaxBuf(device, maskedBuf, seq_len, total_len, encoder);
        tempBufs.push(maskedBuf);

        const headOutBuf = gpuTiledMatmulBuf(device, weightsBuf, hV, seq_len, d_k, total_len, "tiled", encoder);
        tempBufs.push(weightsBuf, hV);

        gpuHeadScatter(device, headOutBuf, outputBuf, seq_len, d_k, embed_dim, h, encoder);
        tempBufs.push(headOutBuf);
    }
    return outputBuf;
}

const isQ4Tensor = (
    weights: any,
    name: string
): boolean => {
    return weights.header[name]?.dtype === 'q4';
}

const matmul = (
    device: GPUDevice,
    input: GPUBuffer,
    weightName: string,
    M: number,
    N: number,
    K: number,
    weights: ModelWeights | Q4ModelWeights,
    quantized: boolean,
    encoder?: GPUCommandEncoder,
): GPUBuffer => {
    if (quantized && isQ4Tensor(weights, weightName)) {
        const q4 = getQ4WeightBuf(device, weights as Q4ModelWeights, weightName);
        return gpuTiledMatmulQ4Buf(
            device,
            input,
            q4.packedData,
            q4.scales,
            q4.zeroPoints,
            M,
            N,
            K,
            encoder
        );
    } else {
        const wBuf = getWeightBuf(device, weights as ModelWeights, weightName);
        return gpuTiledMatmulBuf(device, input, wBuf, M, N, K, "tiled", encoder);
    }
}

const getTensorCompat = (
    weight: ModelWeights | Q4ModelWeights,
    name: string
):Float32Array => {
    if ("dataOffset" in weight) {
        return getF32Tensor(weight as Q4ModelWeights, name);
    } else {
        return getTensor(weight, name);
    }
}

export const clearWeightCache = (): void => {
    for (const buf of weightBufCache.values()) buf.destroy();
    weightBufCache.clear();
    for (const bufs of q4BufCache.values()) {
        bufs.scales.destroy();
        bufs.zeroPoints.destroy();
        bufs.packedData.destroy();
    }
    q4BufCache.clear();
    if (wteTBuf) {
        wteTBuf.destroy();
        wteTBuf = null;
    }
}

export const gpt2Forward = async (
    device: GPUDevice,
    tokens: Uint32Array,
    weights: ModelWeights | Q4ModelWeights,
    cache?: GpuKVCache,
    quantized: boolean = false,
    config: GPT2Config = GPT2_SMALL,
): Promise<{ logits: Float32Array, cache: GpuKVCache }> => {
    const { vocab_size, embed_dim, n_heads, n_layers, ffn_dim, max_seq_len } = config;

    const isDecoding = cache && cache.length > 0;
    const seq_len = isDecoding ? 1 : tokens.length;

    if (!cache) {
        cache = createGpuKVCache(device, n_layers, max_seq_len, embed_dim);
    }

    const newTokens = isDecoding
        ? new Uint32Array([tokens[tokens.length - 1]])
        : tokens;

    const positions = isDecoding
        ? new Uint32Array([cache.length])
        : new Uint32Array(seq_len).map((_, i) => i);

    const encoder = device.createCommandEncoder();
    const tempBufs: GPUBuffer[] = [];

    const wteBuf = getWeightBuf(device, weights, "wte.weight");
    const wpeBuf = getWeightBuf(device, weights, "wpe.weight");
    const tokenEmbedBuf = gpuEmbeddingBuf(device, wteBuf, newTokens, embed_dim, encoder);
    const posEmbedBuf = gpuEmbeddingBuf(device, wpeBuf, positions, embed_dim, encoder);

    let hidden = gpuVecAddBuf(device, tokenEmbedBuf, posEmbedBuf, seq_len * embed_dim, encoder);
    tempBufs.push(tokenEmbedBuf, posEmbedBuf);

    for (let i = 0; i < n_layers; i++) {
        const prefix = `h.${i}`;

        const ln1GammaBuf = getWeightBuf(device, weights, `${prefix}.ln_1.weight`);
        const ln1BetaBuf = getWeightBuf(device, weights, `${prefix}.ln_1.bias`);
        const ln1Out = gpuLayerNormBuf(device, hidden, ln1GammaBuf, ln1BetaBuf, seq_len, embed_dim, encoder);

        const qkvBuf = matmul(
            device, 
            ln1Out, 
            `${prefix}.attn.c_attn.weight`,
            seq_len, 
            embed_dim * 3, 
            embed_dim, 
            weights, 
            quantized, 
            encoder
        );
        tempBufs.push(ln1Out);

        const c_attn_b_buf = getBiasBuf(device, weights, `${prefix}.attn.c_attn.bias`, seq_len);
        const qkvBiasedBuf = gpuVecAddBuf(device, qkvBuf, c_attn_b_buf, seq_len * 3 * embed_dim, encoder);
        tempBufs.push(qkvBuf);

        const Q_buf = gpuSlice(device, qkvBiasedBuf, seq_len, 3 * embed_dim, 0, embed_dim, encoder);
        const K_buf = gpuSlice(device, qkvBiasedBuf, seq_len, 3 * embed_dim, embed_dim, 2 * embed_dim, encoder);
        const V_buf = gpuSlice(device, qkvBiasedBuf, seq_len, 3 * embed_dim, 2 * embed_dim, 3 * embed_dim, encoder);
        tempBufs.push(qkvBiasedBuf);

        appendToGpuCache(device, cache, i, K_buf, V_buf, seq_len, embed_dim, encoder);
        tempBufs.push(K_buf, V_buf);

        const fullK_buf = cache.keys[i];
        const fullV_buf = cache.values[i];
        const total_len = cache.seqLens[i];

        const attnOutBuf = multiHeadAttentionGpu(
            device, Q_buf, fullK_buf, fullV_buf, seq_len, total_len, embed_dim, n_heads, encoder, tempBufs,
        );
        tempBufs.push(Q_buf);

        const projBuf = matmul(
            device, 
            attnOutBuf, 
            `${prefix}.attn.c_proj.weight`,
            seq_len, 
            embed_dim, 
            embed_dim, 
            weights,
            quantized, 
            encoder
        );
        tempBufs.push(attnOutBuf);

        const c_proj_b_buf = getBiasBuf(device, weights, `${prefix}.attn.c_proj.bias`, seq_len);
        const projBiasedBuf = gpuVecAddBuf(device, projBuf, c_proj_b_buf, seq_len * embed_dim, encoder);
        tempBufs.push(projBuf);

        const newHidden1 = gpuVecAddBuf(device, hidden, projBiasedBuf, seq_len * embed_dim, encoder);
        tempBufs.push(hidden, projBiasedBuf);
        hidden = newHidden1;

        const ln2GammaBuf = getWeightBuf(device, weights, `${prefix}.ln_2.weight`);
        const ln2BetaBuf = getWeightBuf(device, weights, `${prefix}.ln_2.bias`);
        const ln2Out = gpuLayerNormBuf(device, hidden, ln2GammaBuf, ln2BetaBuf, seq_len, embed_dim, encoder);

        const fcOutBuf = matmul(
            device, 
            ln2Out, 
            `${prefix}.mlp.c_fc.weight`,
            seq_len,
            ffn_dim,
            embed_dim,
            weights,
            quantized,
            encoder
        );
        tempBufs.push(ln2Out);

        const fc_b_buf = getBiasBuf(device, weights, `${prefix}.mlp.c_fc.bias`, seq_len);
        const fcBiasedBuf = gpuVecAddBuf(device, fcOutBuf, fc_b_buf, seq_len * ffn_dim, encoder);
        tempBufs.push(fcOutBuf);

        const geluOutBuf = gpuGeluBuf(device, fcBiasedBuf, seq_len * ffn_dim, encoder);
        tempBufs.push(fcBiasedBuf);

        const ffnOutBuf = matmul(
            device, 
            geluOutBuf, 
            `${prefix}.mlp.c_proj.weight`, 
            seq_len, 
            embed_dim, 
            ffn_dim, 
            weights,
            quantized, 
            encoder
        );
        tempBufs.push(geluOutBuf);

        const mlp_proj_b_buf = getBiasBuf(device, weights, `${prefix}.mlp.c_proj.bias`, seq_len);
        const ffnBiasedBuf = gpuVecAddBuf(device, ffnOutBuf, mlp_proj_b_buf, seq_len * embed_dim, encoder);
        tempBufs.push(ffnOutBuf);

        const newHidden2 = gpuVecAddBuf(device, hidden, ffnBiasedBuf, seq_len * embed_dim, encoder);
        tempBufs.push(hidden, ffnBiasedBuf);
        hidden = newHidden2;
    }

    const lnFGammaBuf = getWeightBuf(device, weights, "ln_f.weight");
    const lnFBetaBuf = getWeightBuf(device, weights, "ln_f.bias");
    const finalLnBuf = gpuLayerNormBuf(device, hidden, lnFGammaBuf, lnFBetaBuf, seq_len, embed_dim, encoder);
    tempBufs.push(hidden);

    if (!wteTBuf) {
        const wte = getTensorCompat(weights, "wte.weight");
        const wteT = cpuTranspose(wte, vocab_size, embed_dim);
        wteTBuf = createStorageBuffer(device, wteT);
    }
    const logitsBuf = gpuTiledMatmulBuf(device, finalLnBuf, wteTBuf, seq_len, vocab_size, embed_dim, "tiled", encoder);
    tempBufs.push(finalLnBuf);

    device.queue.submit([encoder.finish()]);

    const logits = await readBuffer(device, logitsBuf);
    logitsBuf.destroy();

    for (const buf of tempBufs) {
        buf.destroy();
    }

    cache.length += seq_len;

    return { logits, cache };
}
