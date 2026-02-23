export function createStorageBuffer(
	device: GPUDevice,
	data: ArrayBufferView
): GPUBuffer {
	const buffer = device.createBuffer({
		size: data.byteLength,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
		mappedAtCreation: true,
	});
	new Uint8Array(buffer.getMappedRange()).set(
		new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
	);
	buffer.unmap();
	return buffer;
}

export function createEmptyStorageBuffer(
	device: GPUDevice,
	size: number
): GPUBuffer {
	const buffer = device.createBuffer({
		size,
		usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
	});
	return buffer;
}

export async function readBuffer(
	device: GPUDevice,
	source: GPUBuffer,
): Promise<Float32Array> {
	const size = source.size;
	const staging = device.createBuffer({
		size,
		usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
	});

	const encoder = device.createCommandEncoder();
	encoder.copyBufferToBuffer(source, 0, staging, 0, size);
	device.queue.submit([encoder.finish()]);

	await staging.mapAsync(GPUMapMode.READ);
	const result = new Float32Array(staging.getMappedRange()).slice();
	staging.unmap();
	staging.destroy();
	return result;
}

export const createUniformBuffer = (
	device: GPUDevice,
	data: GPUAllowSharedBufferSource,
) => {
	const buffer = device.createBuffer({
		size: data.byteLength,
		usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
	});
	device.queue.writeBuffer(buffer, 0, data);
	return buffer;
}