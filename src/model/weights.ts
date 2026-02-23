export interface TensorInfo {
    dtype: string;
    shape: number[];
    data_offsets: [number, number];
}

export interface SafetensorsHeader {
    [key: string]: TensorInfo | { __metadata__?: Record<string, string> };
}

export interface ModelWeights {
    header: SafetensorsHeader;
    dataOffsets: number;
    buffer: ArrayBuffer;
}

export const loadSafetensors = async (url: string): Promise<ModelWeights> => {
    const response = await fetch(url);
    const buffer = await response.arrayBuffer();

    const headerSize = Number(new DataView(buffer).getBigUint64(0, true));

    const headerBytes = new Uint8Array(buffer, 8, headerSize);
    const headerJson = new TextDecoder().decode(headerBytes);
    const header = JSON.parse(headerJson) as SafetensorsHeader;

    return {
        header,
        dataOffsets: 8 + headerSize,
        buffer,
    };
}

export const getTensor = (
    weights: ModelWeights, 
    name: string
): Float32Array => {
    const info = weights.header[name] as TensorInfo;
    if (!info || !info.data_offsets) {
        throw new Error(`Tensor ${name} not found in weights`);
    }

    const [start, end] = info.data_offsets;
    const byteOffsets = weights.dataOffsets + start;
    const byteLength = end - start;

    const slice = new Uint8Array(weights.buffer, byteOffsets, byteLength);
    const copy = new Uint8Array(byteLength);
    copy.set(slice);
    return new Float32Array(copy.buffer);
}
