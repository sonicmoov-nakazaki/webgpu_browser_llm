import { createEmptyStorageBuffer, createStorageBuffer, createUniformBuffer, readBuffer } from "../gpu/buffer";
import { recordComputePass } from "../gpu/encoder";
import { createBindGroup, createComputePipeline } from "../gpu/pipeline";

const shader = /* wgsl */`
    struct Params {
        seq_len: u32,
        embed_dim: u32,
    }

    @group(0) @binding(0) var<uniform> params: Params;
    @group(0) @binding(1) var<storage, read> input: array<f32>;
    @group(0) @binding(2) var<storage, read> gamma: array<f32>;
    @group(0) @binding(3) var<storage, read> beta: array<f32>;
    @group(0) @binding(4) var<storage, read_write> output: array<f32>;

    var<workgroup> sharedData: array<f32, 256>;

    @compute @workgroup_size(256)
    fn main(
        @builtin(workgroup_id) wid: vec3u,
        @builtin(local_invocation_id) lid: vec3u,
    ) {
        let row = wid.x;
        let local = lid.x;
        let dim = params.embed_dim;
        let offset = row * dim;

        var local_sum: f32 = 0.0;
        for (var i: u32 = local; i < dim; i += 256u) {
            local_sum += input[offset + i];
        }
        sharedData[local] = local_sum;
        workgroupBarrier();

        var stride: u32 = 128u;
        while (stride > 0u) {
            if (local < stride) {
                sharedData[local] += sharedData[local + stride];
            }
            workgroupBarrier();
            stride /= 2u;
        }
        let mean = sharedData[0] / f32(dim);
        workgroupBarrier();

        var local_var: f32 = 0.0;
        for (var i: u32 = local; i < dim; i += 256u) {
            let diff = input[offset + i] - mean;
            local_var += diff * diff;
        }
        sharedData[local] = local_var;
        workgroupBarrier();

        stride = 128u;
        while (stride > 0u) {
            if (local < stride) {
                sharedData[local] += sharedData[local + stride];
            }
            workgroupBarrier();
            stride /= 2u;
        }
        let variance = sharedData[0] / f32(dim);
        let inv_std = 1.0 / sqrt(variance + 1e-5);
        workgroupBarrier();

        for (var i: u32 = local; i < dim; i += 256u) {
            let normalized = (input[offset + i] - mean) * inv_std;
            output[offset + i] = gamma[i] * normalized + beta[i];
        }
    }
`;

export const gpuLayerNorm = async (
    device: GPUDevice,
    input: Float32Array,
    gamma: Float32Array,
    beta: Float32Array,
    seq_len: number,
    embed_dim: number,
): Promise<Float32Array> => {
    const params = new Uint32Array([seq_len, embed_dim]);
    const uniformBuf = createUniformBuffer(device, params);

    const inputBuf = createStorageBuffer(device, input);
    const gammaBuf = createStorageBuffer(device, gamma);
    const betaBuf = createStorageBuffer(device, beta);

    const outputBuf = createEmptyStorageBuffer(device, input.byteLength);

    const pipeline = createComputePipeline(device, shader);
    const bindgroup = createBindGroup(device, pipeline, [
        uniformBuf,
        inputBuf,
        gammaBuf,
        betaBuf,
        outputBuf,
    ]);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindgroup);
    pass.dispatchWorkgroups(seq_len);
    pass.end();
    device.queue.submit([encoder.finish()]);

    const result = await readBuffer(device, outputBuf);

    uniformBuf.destroy();
    inputBuf.destroy();
    gammaBuf.destroy();
    betaBuf.destroy();
    outputBuf.destroy();

    return result;
}

// GPUBuffer版（readbackなし）
export function gpuLayerNormBuf(
    device: GPUDevice,
    input: GPUBuffer,
    gammaBuf: GPUBuffer,
    betaBuf: GPUBuffer,
    seq_len: number,
    embed_dim: number,
    encoder?: GPUCommandEncoder,
): GPUBuffer {
    const params = new Uint32Array([seq_len, embed_dim]);
    const uniformBuf = createUniformBuffer(device, params);
    const outputBuf = createEmptyStorageBuffer(device, seq_len * embed_dim * 4);
    const pipeline = createComputePipeline(device, shader);
    const bindGroup = createBindGroup(device, pipeline, [uniformBuf, input, gammaBuf, betaBuf, outputBuf]);
    recordComputePass(device, pipeline, bindGroup, seq_len, 1, 1, encoder);
    return outputBuf;
}

  // CPU参照実装
  export function cpuLayerNorm(
    input: Float32Array,
    gamma: Float32Array,
    beta: Float32Array,
    seq_len: number,
    embed_dim: number,
  ): Float32Array {
    const output = new Float32Array(input.length);
    for (let row = 0; row < seq_len; row++) {
      const offset = row * embed_dim;

      // 平均
      let sum = 0;
      for (let i = 0; i < embed_dim; i++) {
        sum += input[offset + i];
      }
      const mean = sum / embed_dim;

      // 分散
      let varSum = 0;
      for (let i = 0; i < embed_dim; i++) {
        const diff = input[offset + i] - mean;
        varSum += diff * diff;
      }
      const variance = varSum / embed_dim;
      const invStd = 1 / Math.sqrt(variance + 1e-5);

      // 正規化
      for (let i = 0; i < embed_dim; i++) {
        const normalized = (input[offset + i] - mean) * invStd;
        output[offset + i] = gamma[i] * normalized + beta[i];
      }
    }
    return output;
  }