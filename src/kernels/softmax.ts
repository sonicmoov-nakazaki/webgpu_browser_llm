import { createEmptyStorageBuffer, createStorageBuffer, createUniformBuffer, readBuffer } from "../gpu/buffer";
import { recordComputePass } from "../gpu/encoder";
import { createBindGroup, createComputePipeline } from "../gpu/pipeline";

const shader = /* wgsl */`
    struct Params {
        rows: u32,
        cols: u32,
    }
    
    @group(0) @binding(0) var<uniform> params: Params;
    @group(0) @binding(1) var<storage, read> input: array<f32>;
    @group(0) @binding(2) var<storage, read_write> output: array<f32>;

    var<workgroup> sharedData: array<f32, 256>;

    @compute @workgroup_size(256)
    fn main(
        @builtin(workgroup_id) wid: vec3u,
        @builtin(local_invocation_id) lid: vec3u,
    ) {
        let row = wid.x;
        let local = lid.x;
        let cols = params.cols;
        let offset = cols * row;

        var local_max: f32 = -3.402823e+38;
        for (var i: u32 = local; i < cols; i += 256u) {
            local_max = max(local_max, input[offset + i]);
        }
        sharedData[local] = local_max;
        workgroupBarrier();

        var stride: u32 = 128u;
        while(stride > 0u) {
            if (local < stride) {
                sharedData[local] = max(sharedData[local], sharedData[local + stride]);
            }
            workgroupBarrier();
            stride /= 2u;
        }
        let row_max = sharedData[0];
        workgroupBarrier();

        var local_sum: f32 = 0.0;
        for (var i: u32 = local; i < cols; i += 256u) {
            let e = exp(input[offset + i] - row_max);
            output[offset + i] = e;
            local_sum += e;
        }
        sharedData[local] = local_sum;
        workgroupBarrier();

        stride = 128u;
        while(stride > 0u) {
            if (local < stride) {
                sharedData[local] += sharedData[local + stride];
            }
            workgroupBarrier();
            stride /= 2u;
        }

        let row_sum = sharedData[0];
        workgroupBarrier();

        for (var i: u32 = local; i < cols; i += 256u) {
            output[offset + i] /= row_sum;
        }
    }
`;

export const gpuSoftmax = async (
    device: GPUDevice,
    input: Float32Array,
    rows: number,
    cols: number,
): Promise<Float32Array> => {
    const params = new Uint32Array([rows, cols]);
    const uniformBuf = createUniformBuffer(device, params);
    const inputBuf = createStorageBuffer(device, input);
    const outputBuf = createEmptyStorageBuffer(device, input.byteLength);

    const pipeline = createComputePipeline(device, shader);
    const bindgroup = createBindGroup(device, pipeline, [
        uniformBuf,
        inputBuf,
        outputBuf,
    ]);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindgroup);
    pass.dispatchWorkgroups(rows);
    pass.end();
    device.queue.submit([encoder.finish()]);

    const result = await readBuffer(device, outputBuf);

    uniformBuf.destroy();
    inputBuf.destroy();
    outputBuf.destroy();

    return result;
}

// GPUBuffer版（readbackなし）
export function gpuSoftmaxBuf(
    device: GPUDevice,
    input: GPUBuffer,
    rows: number,
    cols: number,
    encoder?: GPUCommandEncoder,
): GPUBuffer {
    const params = new Uint32Array([rows, cols]);
    const uniformBuf = createUniformBuffer(device, params);
    const outputBuf = createEmptyStorageBuffer(device, rows * cols * 4);
    const pipeline = createComputePipeline(device, shader);
    const bindGroup = createBindGroup(device, pipeline, [uniformBuf, input, outputBuf]);
    recordComputePass(device, pipeline, bindGroup, rows, 1, 1, encoder);
    return outputBuf;
}

// CPU参照実装
export function cpuSoftmax(
    input: Float32Array,
    rows: number,
    cols: number,
): Float32Array {
    const output = new Float32Array(input.length);
    for (let row = 0; row < rows; row++) {
        const offset = row * cols;

        // max
        let rowMax = -Infinity;
        for (let i = 0; i < cols; i++) {
            rowMax = Math.max(rowMax, input[offset + i]);
        }

        // exp + sum
        let sum = 0;
        for (let i = 0; i < cols; i++) {
            output[offset + i] = Math.exp(input[offset + i] - rowMax);
            sum += output[offset + i];
        }

        // 除算
        for (let i = 0; i < cols; i++) {
            output[offset + i] /= sum;
        }
    }
    return output;
}

