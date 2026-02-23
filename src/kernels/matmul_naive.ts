import { createEmptyStorageBuffer, createStorageBuffer, readBuffer } from '../gpu/buffer';
import { createBindGroup, createComputePipeline } from '../gpu/pipeline';
import shaderCode from './matmul_naive.wgsl?raw';

export async function gpuMatmul(
    device: GPUDevice,
    a: Float32Array,
    b: Float32Array,
    M: number,
    N: number,
    K: number
): Promise<Float32Array> {
    const dims = new Uint32Array([M, N, K]);
    const uniformBuffer = device.createBuffer({
        size: dims.byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(uniformBuffer, 0, dims);

    const bufferA = createStorageBuffer(device, a);
    const bufferB = createStorageBuffer(device, b);
    const resultBuffer = createEmptyStorageBuffer(device, M * N * 4);

    const pipeline = createComputePipeline(device, shaderCode);

    const bindGroup = createBindGroup(
        device,
        pipeline,
        [
            uniformBuffer,
            bufferA,
            bufferB,
            resultBuffer
        ]
    )

    const commandEncoder = device.createCommandEncoder()
    const passEncoder = commandEncoder.beginComputePass()
    passEncoder.setPipeline(pipeline)
    passEncoder.setBindGroup(0, bindGroup)
    passEncoder.dispatchWorkgroups(
        Math.ceil(M / 16),
        Math.ceil(N / 16)
    )
    passEncoder.end();
    device.queue.submit([commandEncoder.finish()]);

    const result = await readBuffer(device, resultBuffer);

    bufferA.destroy();
    bufferB.destroy();
    uniformBuffer.destroy();
    resultBuffer.destroy();

    return result;
}

// CPU参照実装
export function cpuMatmul(
    a: Float32Array,
    b: Float32Array,
    M: number,
    N: number,
    K: number,
): Float32Array {
    const result = new Float32Array(M * N);
    for (let row = 0; row < M; row++) {
        for (let col = 0; col < N; col++) {
            let sum = 0;
            for (let k = 0; k < K; k++) {
                sum += a[row * K + k] * b[k * N + col];
            }
            result[row * N + col] = sum;
        }
    }
    return result;
}