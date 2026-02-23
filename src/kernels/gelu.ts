import { createEmptyStorageBuffer, createStorageBuffer, readBuffer } from "../gpu/buffer";
import { recordComputePass } from "../gpu/encoder";
import { createBindGroup, createComputePipeline } from "../gpu/pipeline";

const shader = /* wgsl */`
    const SQRT_2_OVER_PI: f32 = 0.7978845608;

    @group(0) @binding(0) var<storage, read> input: array<f32>;
    @group(0) @binding(1) var<storage, read_write> output: array<f32>;

    @compute @workgroup_size(256)
    fn main(@builtin(global_invocation_id) gid: vec3u) {
        let i = gid.x;
        if (i >= arrayLength(&input)) {
            return ;
        }

        let x = input[i];
        let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
        output[i] = 0.5 * x * (1.0 + tanh(inner));
    }
`;

export const gpuGelu = async (
    device: GPUDevice,
    input: Float32Array,
): Promise<Float32Array> => {
    const bufIn = createStorageBuffer(device, input);
    const bufOut = createEmptyStorageBuffer(device, input.byteLength);

    const pipeline = createComputePipeline(device, shader);
    const bindgroup = createBindGroup(device, pipeline, [
        bufIn,
        bufOut,
    ]);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindgroup);
    pass.dispatchWorkgroups(Math.ceil(input.length / 256));
    pass.end();
    device.queue.submit([encoder.finish()]);

    const result = await readBuffer(device, bufOut);

    bufIn.destroy();
    bufOut.destroy();

    return result;
}

// GPUBuffer版（readbackなし）
export function gpuGeluBuf(
    device: GPUDevice,
    input: GPUBuffer,
    length: number,
    encoder?: GPUCommandEncoder,
): GPUBuffer {
    const bufOut = createEmptyStorageBuffer(device, length * 4);
    const pipeline = createComputePipeline(device, shader);
    const bindGroup = createBindGroup(device, pipeline, [input, bufOut]);
    recordComputePass(device, pipeline, bindGroup, Math.ceil(length / 256), 1, 1, encoder);
    return bufOut;
}

export function cpuGelu(input: Float32Array): Float32Array {
    const output = new Float32Array(input.length);
    const SQRT_2_OVER_PI = 0.7978845608;
    for (let i = 0; i < input.length; i++) {
        const x = input[i];
        const inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
        output[i] = 0.5 * x * (1 + Math.tanh(inner));
    }
    return output;
}