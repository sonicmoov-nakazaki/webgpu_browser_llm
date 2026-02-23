import { createEmptyStorageBuffer, createStorageBuffer, createUniformBuffer, readBuffer } from "../gpu/buffer";
import { recordComputePass } from "../gpu/encoder";
import { createBindGroup, createComputePipeline } from "../gpu/pipeline";

export type GemmVariant = "tiled" | "tiled+vec4" | "tiled+unroll" | "tile-8x8";

const generateGemmShader = (tileSize: number, variant: GemmVariant = "tiled"): string => {
    const unrolledLoop = Array.from({ length: tileSize }, (_, k) =>
        `sum += tileA[localRow][${k}] * tileB[${k}][localCol];`
    ).join("\n");

    const vec4Loop =
        `
        for (var k: u32 = 0; k < TILE_SIZE; k += 4u ) {
            let a4 = vec4<f32>(
                tileA[localRow][k],
                tileA[localRow][k + 1u],
                tileA[localRow][k + 2u],
                tileA[localRow][k + 3u],
            );
            let b4 = vec4<f32>(
                tileB[k][localCol],
                tileB[k + 1u][localCol],
                tileB[k + 2u][localCol],
                tileB[k + 3u][localCol],
            );
            sum += dot(a4, b4);
        }
    `;

    const tiledLoop =
        `
        for (var k: u32 = 0; k < TILE_SIZE; k++) {
            sum += tileA[localRow][k] * tileB[k][localCol];
        }
    `

    let loop = "";

    switch (variant) {
        case "tiled":
        case "tile-8x8":
            loop = tiledLoop;
            break;
        case "tiled+vec4":
            loop = vec4Loop;
            break;
        case "tiled+unroll":
            loop = unrolledLoop;
            break;
    };

    return /* wgsl */`
    const TILE_SIZE: u32 = ${tileSize};
        struct Dimensions {
        M: u32,
            N: u32,
                K: u32
    }

    @group(0) @binding(0) var<uniform>dims: Dimensions;
    @group(0) @binding(1) var<storage, read > a: array<f32>;
    @group(0) @binding(2) var<storage, read > b: array<f32>;
    @group(0) @binding(3) var<storage, read_write > result: array<f32>;

    var<workgroup>tileA: array < array < f32, ${tileSize}>, ${tileSize}>;
    var<workgroup>tileB: array < array < f32, ${tileSize}>, ${tileSize}>;

    @compute @workgroup_size(${tileSize}, ${tileSize})
        fn main(
        @builtin(global_invocation_id) gid: vec3u,
        @builtin(local_invocation_id) lid: vec3u,
    ) {
        let row = gid.x;
        let col = gid.y;

        let localRow = lid.x;
        let localCol = lid.y;

        var sum: f32 = 0.0;

        let numTiles = (dims.K + TILE_SIZE - 1) / TILE_SIZE;

        for (var t: u32 = 0; t < numTiles; t++) {
            let aCol = t * TILE_SIZE + localCol;
            if (row < dims.M && aCol < dims.K) {
                tileA[localRow][localCol] = a[row * dims.K + aCol];
            } else {
                tileA[localRow][localCol] = 0.0;
            }

            let bRow = t * TILE_SIZE + localRow;
            if (bRow < dims.K && col < dims.N) {
                tileB[localRow][localCol] = b[bRow * dims.N + col];
            } else {
                tileB[localRow][localCol] = 0.0;
            }

            workgroupBarrier();

            ${loop}

            workgroupBarrier();
        }

        if (row < dims.M && col < dims.N) {
            result[row * dims.N + col] = sum;
        }
    }
    `
}

// GPUBuffer版（readbackなし）
export function gpuTiledMatmulBuf(
    device: GPUDevice,
    a: GPUBuffer,
    b: GPUBuffer,
    M: number,
    N: number,
    K: number,
    variant: GemmVariant,
    encoder?: GPUCommandEncoder,
): GPUBuffer {
    const tileSize = variant === "tile-8x8" ? 8 : 16;
    const dims = new Uint32Array([M, N, K]);
    const uniformBuffer = createUniformBuffer(device, dims);
    const resultBuffer = createEmptyStorageBuffer(device, M * N * 4);
    const pipeline = createComputePipeline(device, generateGemmShader(tileSize, variant));
    const bindGroup = createBindGroup(device, pipeline, [uniformBuffer, a, b, resultBuffer]);
    recordComputePass(device, pipeline, bindGroup, Math.ceil(M / tileSize), Math.ceil(N / tileSize), 1, encoder);
    return resultBuffer;
}

export const gpuTiledMatmul = async (
    device: GPUDevice,
    a: Float32Array,
    b: Float32Array,
    M: number,
    N: number,
    K: number,
    variant: GemmVariant,
): Promise<Float32Array> => {
    const tileSize = variant === "tile-8x8" ? 8 : 16;

    const dims = new Uint32Array([M, N, K]);
    const uniformBuffer = device.createBuffer({
        size: dims.byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });
    device.queue.writeBuffer(uniformBuffer, 0, dims);

    const bufferA = createStorageBuffer(device, a);
    const bufferB = createStorageBuffer(device, b);
    const resultBuffer = createEmptyStorageBuffer(device, M * N * 4);

    const pipeline = createComputePipeline(device, generateGemmShader(tileSize, variant));

    const bindGroup = createBindGroup(device, pipeline, [uniformBuffer, bufferA, bufferB, resultBuffer]);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(
        Math.ceil(M / tileSize),
        Math.ceil(N / tileSize),
    );
    pass.end();
    device.queue.submit([encoder.finish()]);

    const result = await readBuffer(device, resultBuffer);

    uniformBuffer.destroy();
    bufferA.destroy();
    bufferB.destroy();
    resultBuffer.destroy();

    return result;
}