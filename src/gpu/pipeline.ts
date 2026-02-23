const pipelineCache = new Map<string, GPUComputePipeline>();

export function createComputePipeline(
    device: GPUDevice,
    shaderCode: string,
    entryPoint: string = "main"
): GPUComputePipeline {
    const key = shaderCode + ":" + entryPoint;
    const cached = pipelineCache.get(key);
    if (cached) return cached;

    const module = device.createShaderModule({ code: shaderCode });
    const pipelineDescriptor: GPUComputePipelineDescriptor = {
        layout: "auto",
        compute: {
            module,
            entryPoint: entryPoint,
        },
    };
    const pipeline = device.createComputePipeline(pipelineDescriptor);
    pipelineCache.set(key, pipeline);
    return pipeline;
}

export function createBindGroup(
    device: GPUDevice,
    pipeline: GPUComputePipeline,
    buffers: GPUBuffer[],
): GPUBindGroup {
    return device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: buffers.map((buffer, index) => ({
            binding: index,
            resource: { buffer },
        })),
    });
}

