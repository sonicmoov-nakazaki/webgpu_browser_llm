import { createStorageBuffer } from "../gpu/buffer";

interface Q4TensorInfo {
    dtype: 'q4';
    shape: number[];
    data_offsets: [number, number];
    n_blocks: number;
    original_size: number;
}

interface F32TensorInfo {
    dtype: 'f32';
    shape: number[];
    data_offsets: [number, number];
}

type TensorInfoQ4 = Q4TensorInfo | F32TensorInfo;

interface Q4Header {
    [key: string]: TensorInfoQ4;
}

export interface Q4ModelWeights {
    header: Q4Header;
    dataOffset: number;
    buffer: ArrayBuffer;
}

export const loadQ4Weights =
    async (url: string): Promise<Q4ModelWeights> => {
        const response = await fetch(url);
        const buffer = await response.arrayBuffer();

        const headerSize = Number(new DataView(buffer).getBigUint64(0, true));
        console.log("headerSize:", headerSize, "bufferSize:", buffer.byteLength);
        
        const headerBytes = new Uint8Array(buffer, 8, headerSize);
        const headerJson = new TextDecoder().decode(headerBytes);
        const header = JSON.parse(headerJson) as Q4Header;

        return {
            header,
            dataOffset: 8 + headerSize,
            buffer
        };
    };

export const getF32Tensor = (
    weights: Q4ModelWeights,
    name: string
): Float32Array => {
    const info = weights.header[name];
    if (info.dtype !== 'f32') throw new Error(`Tensor ${name} is not f32`);

    const [statr, end] = info.data_offsets;
    const byteOffset = weights.dataOffset + statr;
    const byteLength = end - statr;

    const slice = new Uint8Array(weights.buffer, byteOffset, byteLength);
    const copy = new Uint8Array(byteLength);
    copy.set(slice);
    return new Float32Array(copy.buffer);
};

export interface Q4Tensor {
    scales: Float32Array;
    zeroPoints: Uint32Array;
    packedData: Uint32Array;
    nBlocks: number;
    originalSize: number;
    shape: number[];
}

export const getQ4Tensor = (
    weights: Q4ModelWeights,
    name: string
): Q4Tensor => {
    const info = weights.header[name];
    if (info.dtype !== 'q4') throw new Error(`Tensor ${name} is not q4`);

    const [statr, end] = info.data_offsets;
    const byteOffset = weights.dataOffset + statr;

    const { n_blocks, original_size, } = info;
    const totalBytes = end - statr;
    const raw = new Int8Array(weights.buffer, byteOffset, totalBytes);
    const copy = new Int8Array(totalBytes);
    copy.set(raw);
    const buf = copy.buffer;

    let offset = 0;

    const scales = new Float32Array(buf, offset, n_blocks);
    offset += n_blocks * 4;

    const zeroPoints = new Uint32Array(buf, offset, n_blocks);
    offset += n_blocks * 4;

    const packedLen = (totalBytes - offset) / 4;
    const packedData = new Uint32Array(buf, offset, packedLen);

    return {
        scales,
        zeroPoints,
        packedData,
        nBlocks: n_blocks,
        originalSize: original_size,
        shape: info.shape
    };
}

export interface Q4GpuBuffer {
    scales: GPUBuffer;
    zeroPoints: GPUBuffer;
    packedData: GPUBuffer;
    nBlocks: number;
    originalSize: number;
}

export const createQ4GpuBuffers = (
    device: GPUDevice,
    q4: Q4Tensor
): Q4GpuBuffer => {
    return {
        scales: createStorageBuffer(device, q4.scales),
        zeroPoints: createStorageBuffer(device, q4.zeroPoints),
        packedData: createStorageBuffer(device, q4.packedData),
        nBlocks: q4.nBlocks,
        originalSize: q4.originalSize
    };
}

