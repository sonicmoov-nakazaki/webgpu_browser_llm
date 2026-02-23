import { createEmptyStorageBuffer, createUniformBuffer } from "../gpu/buffer";
import { recordComputePass } from "../gpu/encoder";
import { createBindGroup, createComputePipeline } from "../gpu/pipeline";

const GEMM_Q4_SHADER = /* wgsl */ `
    struct Dims {
        M: u32,
        N: u32,
        K: u32,
    }

    const BLOCK_SIZE: u32 = 128u;
    const TILE_SIZE: u32 = 16u;

    @group(0) @binding(0) var<uniform> dims: Dims;
    @group(0) @binding(1) var<storage, read> A: array<f32>;
    @group(0) @binding(2) var<storage, read> B_packed: array<u32>;
    @group(0) @binding(3) var<storage, read> scales: array<f32>;
    @group(0) @binding(4) var<storage, read> zeroPoints: array<u32>;
    @group(0) @binding(5) var<storage, read_write> C: array<f32>;

    var<workgroup> tileA: array<array<f32, TILE_SIZE>, TILE_SIZE>;
    var<workgroup> tileB: array<array<f32, TILE_SIZE>, TILE_SIZE>;

    fn dequantize(k: u32, j: u32, N: u32) -> f32 {
        let flat_idx = k * N + j;
        let packed_idx = flat_idx / 8u;
        let bit_offset = (flat_idx % 8u) * 4u;
        let q = extractBits(B_packed[packed_idx], bit_offset, 4u);

        let block_idx = flat_idx / BLOCK_SIZE;
        let scale = scales[block_idx];
        let zp = zeroPoints[block_idx];

        return scale * (f32(q) - f32(zp));
    }

    @compute @workgroup_size(16, 16)
    fn main(
        @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>,
    ) {
        let row = wid.x * TILE_SIZE + lid.x;
        let col = wid.y * TILE_SIZE + lid.y;
        let localRow = lid.x;
        let localCol = lid.y;

        var sum: f32 = 0.0;
        let numTiles = (dims.K + TILE_SIZE - 1u) / TILE_SIZE;

        for (var t: u32 = 0u; t < numTiles; t++) {
            let aCol = t * TILE_SIZE + localCol;
            let bRow = t * TILE_SIZE + localRow;

            if (row < dims.M && aCol < dims.K) {
                tileA[localRow][localCol] = A[row * dims.K + aCol];
            } else {
                tileA[localRow][localCol] = 0.0;
            }

            if (bRow < dims.K && col < dims.N) {
                tileB[localRow][localCol] = dequantize(bRow, col, dims.N);
            } else {
                tileB[localRow][localCol] = 0.0;
            }

            workgroupBarrier();

            for (var k: u32 = 0u; k < TILE_SIZE; k++) {
                sum += tileA[localRow][k] * tileB[k][localCol];
            }

            workgroupBarrier();
        }

        if (row < dims.M && col < dims.N) {
            C[row * dims.N + col] = sum;
        }
    }
`;

export const gpuTiledMatmulQ4Buf = (
    device: GPUDevice,
    a: GPUBuffer,
    bPacked: GPUBuffer,
    scales: GPUBuffer,
    zeroPoints: GPUBuffer,
    M: number,
    N: number,
    K: number,
    encoder?: GPUCommandEncoder,
): GPUBuffer => {
    const TILE_SIZE = 16;
    const dims = new Uint32Array([M, N, K]);
    const uniformBuffer = createUniformBuffer(device, dims);
    const resultBuffer = createEmptyStorageBuffer(device, M * N * 4);

    const pipeline = createComputePipeline(device, GEMM_Q4_SHADER);
    const bindgroup = createBindGroup(device, pipeline, [
        uniformBuffer,
        a,
        bPacked,
        scales,
        zeroPoints,
        resultBuffer
    ]);

    recordComputePass(
        device, 
        pipeline, 
        bindgroup, 
        Math.ceil(M / TILE_SIZE), 
        Math.ceil(N / TILE_SIZE), 
        1,
        encoder
    );

    return resultBuffer;
}
