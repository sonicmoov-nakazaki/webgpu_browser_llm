import { createEmptyStorageBuffer, createUniformBuffer } from "../gpu/buffer";
import { recordComputePass } from "../gpu/encoder";
import { createBindGroup, createComputePipeline } from "../gpu/pipeline";

const shader = /* wgsl */`
    struct Params {
        seq_len: u32,
        total_len: u32,
        pos_offset: u32,
        scale: f32,
    }

    @group(0) @binding(0) var<uniform> params: Params;
    @group(0) @binding(1) var<storage, read> input: array<f32>;
    @group(0) @binding(2) var<storage, read_write> output: array<f32>;

    @compute @workgroup_size(256)
    fn main(@builtin(global_invocation_id) gid: vec3u) {
        let idx = gid.x;
        if (idx >= params.seq_len * params.total_len) { return; }

        let i = idx / params.total_len;
        let j = idx % params.total_len;

        if (j > i + params.pos_offset) {
            output[idx] = -3.402823e+38;
        } else {
            output[idx] = input[idx] * params.scale;
        }
    }
`;

export function gpuCausalMaskScale(
    device: GPUDevice,
    scores: GPUBuffer,
    seq_len: number,
    total_len: number,
    pos_offset: number,
    scale: number,
    encoder?: GPUCommandEncoder,
): GPUBuffer {
    const paramsData = new ArrayBuffer(16);
    const u32View = new Uint32Array(paramsData);
    const f32View = new Float32Array(paramsData);
    u32View[0] = seq_len;
    u32View[1] = total_len;
    u32View[2] = pos_offset;
    f32View[3] = scale;

    const uniformBuf = createUniformBuffer(device, paramsData);
    const outputBuf = createEmptyStorageBuffer(device, seq_len * total_len * 4);

    const pipeline = createComputePipeline(device, shader);
    const bindGroup = createBindGroup(device, pipeline, [uniformBuf, scores, outputBuf]);
    recordComputePass(device, pipeline, bindGroup, Math.ceil(seq_len * total_len / 256), 1, 1, encoder);
    return outputBuf;
}
