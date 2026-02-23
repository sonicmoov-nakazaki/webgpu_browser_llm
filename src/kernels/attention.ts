import { createStorageBuffer, createUniformBuffer, readBuffer } from "../gpu/buffer";
import { createBindGroup, createComputePipeline } from "../gpu/pipeline";
import { gpuTiledMatmul } from "./gemm";
import { cpuMatmul } from "./matmul_naive";
import { cpuSoftmax, gpuSoftmax } from "./softmax";
import { cpuTranspose } from "./tensor_ops";

const shader = /* wgsl */`
    struct Params {
        seq_len: u32,
        d_k: u32,
    }

    @group(0) @binding(0) var<uniform> params: Params;
    @group(0) @binding(1) var<storage, read_write> scores: array<f32>;

    @compute @workgroup_size(256)
    fn main(
        @builtin(global_invocation_id) gid: vec3u
    ) {
        let idx = gid.x;
        let total = params.seq_len * params.seq_len;
        if (idx >= total) {
            return ;
        }

        let row = idx / params.seq_len;
        let col = idx % params.seq_len;
        let scala = 1.0 / sqrt(f32(params.d_k));

        if (col > row) {
            scores[idx] = -3.402823e+38;
        } else {
            scores[idx] *= scala;
        }
    }
`;

export const extractHead = (
    data: Float32Array,
    seq_len: number,
    embed_dim: number,
    d_k: number,
    head: number,
): Float32Array => {
    const out = new Float32Array(seq_len * d_k);
    for (let i = 0; i < seq_len; i++) {
        for (let j = 0; j < d_k; j++) {
            out[i * d_k + j] = data[i * embed_dim + head * d_k + j];
        }
    }
    return out;
}

const insertHead = (
    dest: Float32Array,
    src: Float32Array,
    seq_len: number,
    embed_dim: number,
    d_k: number,
    head: number,
): void => {
    for (let i = 0; i < seq_len; i++) {
        for (let j = 0; j < d_k; j++) {
            dest[i * embed_dim + head * d_k + j] = src[i * d_k + j];
        }
    }
}


const applyCausalMask = async (
    device: GPUDevice,
    scores: Float32Array,
    seq_len: number,
    d_k: number,
) => {
    const total = seq_len * seq_len;
    const params = new Uint32Array([seq_len, d_k]);
    const uniformBuf = createUniformBuffer(device, params);
    const scoresBuf = createStorageBuffer(device, scores);

    const pipeline = createComputePipeline(device, shader);
    const bindgroup = createBindGroup(device, pipeline, [
        uniformBuf,
        scoresBuf,
    ]);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindgroup);
    pass.dispatchWorkgroups(Math.ceil(total / 256));
    pass.end();
    device.queue.submit([encoder.finish()]);

    const result = await readBuffer(device, scoresBuf);

    uniformBuf.destroy();
    scoresBuf.destroy();

    return result;
}

export const gpuAttention = async (
    device: GPUDevice,
    input: Float32Array,
    wQ: Float32Array,
    wK: Float32Array,
    wV: Float32Array,
    wO: Float32Array,
    seq_len: number,
    embed_dim: number,
    n_heads: number,
): Promise<Float32Array> => {
    const d_k = embed_dim / n_heads;

    const Q = await gpuTiledMatmul(
        device, input, wQ, seq_len, embed_dim, embed_dim, "tiled"
    );
    const K = await gpuTiledMatmul(
        device, input, wK, seq_len, embed_dim, embed_dim, "tiled"
    );
    const V = await gpuTiledMatmul(
        device, input, wV, seq_len, embed_dim, embed_dim, "tiled"
    );

    const headOutputs = new Float32Array(seq_len * embed_dim);

    for (let h = 0; h < n_heads; h++) {
        const hQ = extractHead(Q, seq_len, embed_dim, d_k, h);
        const hK = extractHead(K, seq_len, embed_dim, d_k, h);
        const hV = extractHead(V, seq_len, embed_dim, d_k, h);

        const KT = cpuTranspose(hK, seq_len, d_k);
        const scores = await gpuTiledMatmul(device, hQ, KT, seq_len, seq_len, d_k, "tiled");

        const maskedScores = await applyCausalMask(device, scores, seq_len, d_k);

        const weights = await gpuSoftmax(device, maskedScores, seq_len, seq_len);

        const headOut = await gpuTiledMatmul(device, weights, hV, seq_len, d_k, seq_len, "tiled");

        insertHead(headOutputs, headOut, seq_len, embed_dim, d_k, h);
    }

    return await gpuTiledMatmul(device, headOutputs, wO, seq_len, embed_dim, embed_dim, "tiled");
}

export function cpuAttention(
    input: Float32Array,
    wQ: Float32Array,
    wK: Float32Array,
    wV: Float32Array,
    wO: Float32Array,
    seq_len: number,
    embed_dim: number,
    n_heads: number,
): Float32Array {
    const d_k = embed_dim / n_heads;

    const Q = cpuMatmul(input, wQ, seq_len, embed_dim, embed_dim);
    const K = cpuMatmul(input, wK, seq_len, embed_dim, embed_dim);
    const V = cpuMatmul(input, wV, seq_len, embed_dim, embed_dim);

    const headOutputs = new Float32Array(seq_len * embed_dim);

    for (let h = 0; h < n_heads; h++) {
        const hQ = extractHead(Q, seq_len, embed_dim, d_k, h);
        const hK = extractHead(K, seq_len, embed_dim, d_k, h);
        const hV = extractHead(V, seq_len, embed_dim, d_k, h);

        // scores = Q × K^T / sqrt(d_k)
        const KT = cpuTranspose(hK, seq_len, d_k);
        const scores = cpuMatmul(hQ, KT, seq_len, seq_len, d_k);
        const scale = 1 / Math.sqrt(d_k);

        // scale + causal mask + softmax
        for (let i = 0; i < seq_len; i++) {
            for (let j = 0; j < seq_len; j++) {
                const idx = i * seq_len + j;
                if (j > i) {
                    scores[idx] = -Infinity;
                } else {
                    scores[idx] *= scale;
                }
            }
        }

        const weights = cpuSoftmax(scores, seq_len, seq_len);
        const headOut = cpuMatmul(weights, hV, seq_len, d_k, seq_len);

        insertHead(headOutputs, headOut, seq_len, embed_dim, d_k, h);
    }

    return cpuMatmul(headOutputs, wO, seq_len, embed_dim, embed_dim);
}