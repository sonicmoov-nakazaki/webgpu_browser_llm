export interface GpuKVCache {
    keys: GPUBuffer[];
    values: GPUBuffer[];
    seqLens: number[];
    maxSeqLen: number;
    length: number;
}

export const createGpuKVCache = (
    device: GPUDevice,
    n_layers: number,
    maxSeqLen: number,
    embedDim: number,
): GpuKVCache => {
    const bufSize = maxSeqLen * embedDim * 4;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    return {
        keys: Array.from({ length: n_layers }, () => device.createBuffer({ size: bufSize, usage })),
        values: Array.from({ length: n_layers }, () => device.createBuffer({ size: bufSize, usage })),
        seqLens: Array(n_layers).fill(0),
        maxSeqLen,
        length: 0,
    };
};

export const appendToGpuCache = (
    device: GPUDevice,
    cache: GpuKVCache,
    layer: number,
    newK: GPUBuffer,
    newV: GPUBuffer,
    newSeqLen: number,
    embedDim: number,
    encoder?: GPUCommandEncoder,
): void => {
    const offset = cache.seqLens[layer] * embedDim * 4;
    const size = newSeqLen * embedDim * 4;
    const enc = encoder ?? device.createCommandEncoder();
    enc.copyBufferToBuffer(newK, 0, cache.keys[layer], offset, size);
    enc.copyBufferToBuffer(newV, 0, cache.values[layer], offset, size);
    if (!encoder) {
        device.queue.submit([enc.finish()]);
    }
    cache.seqLens[layer] += newSeqLen;
};

export const destroyGpuKVCache = (cache: GpuKVCache): void => {
    for (const buf of cache.keys) {
        buf.destroy();
    }
    for (const buf of cache.values) {
        buf.destroy();
    }
};
