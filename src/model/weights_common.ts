export type GemmWeight = {
    type: "f32";
    buf: GPUBuffer;
} | {
    type: "q4";
    packedData: GPUBuffer;
    scales: GPUBuffer;
    zeroPoints: GPUBuffer;
}