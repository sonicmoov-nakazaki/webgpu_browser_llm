import { createEmptyStorageBuffer, createStorageBuffer, createUniformBuffer, readBuffer } from "../gpu/buffer";
import { recordComputePass } from "../gpu/encoder";
import { createBindGroup, createComputePipeline } from "../gpu/pipeline";

const shader = /* wgsl */`
    struct Params {
        seq_len: u32,
        embed_dim: u32,
    }

    @group(0) @binding(0) var<uniform> params: Params;
    @group(0) @binding(1) var<storage, read> table: array<f32>;
    @group(0) @binding(2) var<storage, read> indices: array<u32>;
    @group(0) @binding(3) var<storage, read_write> output: array<f32>;

    @compute @workgroup_size(256)
    fn main(@builtin(global_invocation_id) gid: vec3u) {
        let index = gid.x;

        if (index >= params.seq_len * params.embed_dim) {
            return;
        }

        let row = index / params.embed_dim;
        let col = index % params.embed_dim;
        let token_id = indices[row];

        output[index] = table[token_id * params.embed_dim + col];
    }
`;

export const gpuEmbedding = async (
    device: GPUDevice,
    table: Float32Array,
    indices: Uint32Array,
    embed_dim: number,
): Promise<Float32Array> => {
    const seq_len = indices.length;
    const totalElements = seq_len * embed_dim;

    const params = new Uint32Array([seq_len, embed_dim]);
    const uniformBuffer = createUniformBuffer(device, params);

    const tableBuf = createStorageBuffer(device, table);

    const indicesBuf = createStorageBuffer(device, indices);

    const outputBuf = createEmptyStorageBuffer(device, totalElements * 4);

    const pipeline = createComputePipeline(device, shader);
    const bindGroup = createBindGroup(device, pipeline, [
        uniformBuffer,
        tableBuf,
        indicesBuf,
        outputBuf,
    ]);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();

    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(totalElements / 256));
    pass.end();

    device.queue.submit([encoder.finish()]);

    const result = await readBuffer(device, outputBuf);

    uniformBuffer.destroy();
    tableBuf.destroy();
    indicesBuf.destroy();
    outputBuf.destroy();

    return result;
}

// GPUBuffer版（readbackなし、tableはGPUBuffer）
export function gpuEmbeddingBuf(
    device: GPUDevice,
    tableBuf: GPUBuffer,
    indices: Uint32Array,
    embed_dim: number,
    encoder?: GPUCommandEncoder,
): GPUBuffer {
    const seq_len = indices.length;
    const totalElements = seq_len * embed_dim;
    const params = new Uint32Array([seq_len, embed_dim]);
    const uniformBuf = createUniformBuffer(device, params);
    const indicesBuf = createStorageBuffer(device, indices);
    const outputBuf = createEmptyStorageBuffer(device, totalElements * 4);
    const pipeline = createComputePipeline(device, shader);
    const bindGroup = createBindGroup(device, pipeline, [uniformBuf, tableBuf, indicesBuf, outputBuf]);
    recordComputePass(device, pipeline, bindGroup, Math.ceil(totalElements / 256), 1, 1, encoder);
    return outputBuf;
}

// CPU参照実装
export function cpuEmbedding(
    table: Float32Array,
    indices: Uint32Array,
    embed_dim: number,
): Float32Array {
    const seq_len = indices.length;
    const output = new Float32Array(seq_len * embed_dim);
    for (let i = 0; i < seq_len; i++) {
        const token_id = indices[i];
        for (let j = 0; j < embed_dim; j++) {
            output[i * embed_dim + j] = table[token_id * embed_dim + j];
        }
    }
    return output;
}
