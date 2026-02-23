import { createUniformBuffer } from "../gpu/buffer";
import { recordComputePass } from "../gpu/encoder";
import { createBindGroup, createComputePipeline } from "../gpu/pipeline";

const shader = /* wgsl */`
    struct Params {
        seq_len: u32,
        d_k: u32,
        embed_dim: u32,
        head_idx: u32,
    }

    @group(0) @binding(0) var<uniform> params: Params;
    @group(0) @binding(1) var<storage, read> head_input: array<f32>;
    @group(0) @binding(2) var<storage, read_write> output: array<f32>;

    @compute @workgroup_size(64)
    fn main(@builtin(global_invocation_id) gid: vec3u) {
        let idx = gid.x;
        if (idx >= params.seq_len * params.d_k) { return; }
        let row = idx / params.d_k;
        let col = idx % params.d_k;
        output[row * params.embed_dim + params.head_idx * params.d_k + col] = head_input[idx];
    }
`;

export function gpuHeadScatter(
    device: GPUDevice,
    headInput: GPUBuffer,
    output: GPUBuffer,
    seq_len: number,
    d_k: number,
    embed_dim: number,
    head_idx: number,
    encoder?: GPUCommandEncoder,
): void {
    const paramsData = new Uint32Array([seq_len, d_k, embed_dim, head_idx]);
    const uniformBuf = createUniformBuffer(device, paramsData);

    const pipeline = createComputePipeline(device, shader);
    const bindGroup = createBindGroup(device, pipeline, [uniformBuf, headInput, output]);
    recordComputePass(device, pipeline, bindGroup, Math.ceil(seq_len * d_k / 64), 1, 1, encoder);
}
