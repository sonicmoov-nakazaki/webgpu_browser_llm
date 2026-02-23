import { createEmptyStorageBuffer, createUniformBuffer } from "../gpu/buffer";
import { recordComputePass } from "../gpu/encoder";
import { createBindGroup, createComputePipeline } from "../gpu/pipeline";

export const cpuTranspose = (
    data: Float32Array, rows: number, cols: number,
): Float32Array => {
    const result = new Float32Array(rows * cols);
    for (let i = 0; i < rows; i++) {
        for (let j = 0; j < cols; j++) {
            result[j * rows + i] = data[i * cols + j];
        }
    }
    return result;
};

// --- GPU Slice: 行列から列範囲を抽出 ---
const sliceShader = /* wgsl */`
    struct Params {
        rows: u32,
        src_cols: u32,
        dst_cols: u32,
        col_start: u32,
    }
    @group(0) @binding(0) var<uniform> params: Params;
    @group(0) @binding(1) var<storage, read> input: array<f32>;
    @group(0) @binding(2) var<storage, read_write> output: array<f32>;

    @compute @workgroup_size(256)
    fn main(@builtin(global_invocation_id) gid: vec3u) {
        let idx = gid.x;
        if (idx >= params.rows * params.dst_cols) { return; }
        let row = idx / params.dst_cols;
        let col = idx % params.dst_cols;
        output[idx] = input[row * params.src_cols + params.col_start + col];
    }
`;

export function gpuSlice(
    device: GPUDevice,
    input: GPUBuffer,
    rows: number,
    srcCols: number,
    colStart: number,
    colEnd: number,
    encoder?: GPUCommandEncoder,
): GPUBuffer {
    const dstCols = colEnd - colStart;
    const params = new Uint32Array([rows, srcCols, dstCols, colStart]);
    const uniformBuf = createUniformBuffer(device, params);
    const outputBuf = createEmptyStorageBuffer(device, rows * dstCols * 4);
    const pipeline = createComputePipeline(device, sliceShader);
    const bindGroup = createBindGroup(device, pipeline, [uniformBuf, input, outputBuf]);
    recordComputePass(device, pipeline, bindGroup, Math.ceil(rows * dstCols / 256), 1, 1, encoder);
    return outputBuf;
}

// --- GPU Transpose ---
const transposeShader = /* wgsl */`
    struct Params {
        rows: u32,
        cols: u32,
    }
    @group(0) @binding(0) var<uniform> params: Params;
    @group(0) @binding(1) var<storage, read> input: array<f32>;
    @group(0) @binding(2) var<storage, read_write> output: array<f32>;

    @compute @workgroup_size(256)
    fn main(@builtin(global_invocation_id) gid: vec3u) {
        let idx = gid.x;
        if (idx >= params.rows * params.cols) { return; }
        let row = idx / params.cols;
        let col = idx % params.cols;
        output[col * params.rows + row] = input[idx];
    }
`;

export function gpuTranspose(
    device: GPUDevice,
    input: GPUBuffer,
    rows: number,
    cols: number,
    encoder?: GPUCommandEncoder,
): GPUBuffer {
    const params = new Uint32Array([rows, cols]);
    const uniformBuf = createUniformBuffer(device, params);
    const outputBuf = createEmptyStorageBuffer(device, rows * cols * 4);
    const pipeline = createComputePipeline(device, transposeShader);
    const bindGroup = createBindGroup(device, pipeline, [uniformBuf, input, outputBuf]);
    recordComputePass(device, pipeline, bindGroup, Math.ceil(rows * cols / 256), 1, 1, encoder);
    return outputBuf;
}
