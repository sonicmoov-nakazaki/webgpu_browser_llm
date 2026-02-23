/**
 * CommandEncoder バッチ化ヘルパー。
 * encoder が渡されればそこにコマンドを記録し、
 * 渡されなければ内部で作成・submit する（従来互換）。
 */
export function recordComputePass(
    device: GPUDevice,
    pipeline: GPUComputePipeline,
    bindGroup: GPUBindGroup,
    workgroupsX: number,
    workgroupsY: number = 1,
    workgroupsZ: number = 1,
    encoder?: GPUCommandEncoder,
): void {
    const enc = encoder ?? device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(workgroupsX, workgroupsY, workgroupsZ);
    pass.end();
    if (!encoder) {
        device.queue.submit([enc.finish()]);
    }
}
