import shaderCode from "./reduction.wgsl?raw";
import { createEmptyStorageBuffer, createStorageBuffer, readBuffer } from "../gpu/buffer";
import { createBindGroup, createComputePipeline } from "../gpu/pipeline";

const WORKGROUP_SIZE = 256;

export async function gpuSum(
    device: GPUDevice,
    data: Float32Array,
): Promise<number> {
    let input = data;
    while (input.length > 1) {
        const numWorkgroups = Math.ceil(input.length / WORKGROUP_SIZE);

        const bufIn = createStorageBuffer(device, input);
        const bufOut = createEmptyStorageBuffer(device, numWorkgroups * Float32Array.BYTES_PER_ELEMENT);

        const pipeline = createComputePipeline(device, shaderCode);
        const bindGroup = createBindGroup(device, pipeline, [bufIn, bufOut]);

        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(numWorkgroups);
        pass.end();
        device.queue.submit([encoder.finish()]);

        input = await readBuffer(device, bufOut);

        bufIn.destroy();
        bufOut.destroy();
    }

    return input[0];
}

export function cpuSum(data: Float32Array): number {
    let sum = 0;
    for (let i = 0; i < data.length; i++) {
        sum += data[i];
    }
    return sum;
}