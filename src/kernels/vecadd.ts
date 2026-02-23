import { createEmptyStorageBuffer, createStorageBuffer, readBuffer } from "../gpu/buffer";
import { recordComputePass } from "../gpu/encoder";
import { createBindGroup, createComputePipeline } from "../gpu/pipeline";
import shaderCode from "./vecadd.wgsl?raw";

export async function gpuVecAdd(
    device: GPUDevice,
    a: Float32Array,
    b: Float32Array
): Promise<Float32Array> {
    const bufferA = createStorageBuffer(device, a);
    const bufferB = createStorageBuffer(device, b);
    const resultBuffer = createEmptyStorageBuffer(device, a.byteLength);

    const pipeline = createComputePipeline(device, shaderCode);
    const bindgroup = createBindGroup(device, pipeline, [bufferA, bufferB, resultBuffer]);

    const commandEncoder = device.createCommandEncoder();
    const passEncoder = commandEncoder.beginComputePass();
    passEncoder.setPipeline(pipeline);
    passEncoder.setBindGroup(0, bindgroup);
    passEncoder.dispatchWorkgroups(Math.ceil(a.length / 64));
    passEncoder.end();

    const gpuCommands = commandEncoder.finish();
    device.queue.submit([gpuCommands]);

    const result = await readBuffer(device, resultBuffer);

    bufferA.destroy();
    bufferB.destroy();
    resultBuffer.destroy();

    return result;
}

// GPUBuffer版（readbackなし）
export function gpuVecAddBuf(
    device: GPUDevice,
    a: GPUBuffer,
    b: GPUBuffer,
    length: number,
    encoder?: GPUCommandEncoder,
): GPUBuffer {
    const resultBuffer = createEmptyStorageBuffer(device, length * 4);
    const pipeline = createComputePipeline(device, shaderCode);
    const bindGroup = createBindGroup(device, pipeline, [a, b, resultBuffer]);
    recordComputePass(device, pipeline, bindGroup, Math.ceil(length / 64), 1, 1, encoder);
    return resultBuffer;
}

// CPU参照実装
export function cpuVecAdd(a: Float32Array, b: Float32Array): Float32Array {
    const result = new Float32Array(a.length);
    for (let i = 0; i < a.length; i++) {
        result[i] = a[i] + b[i];
    }
    return result;
}