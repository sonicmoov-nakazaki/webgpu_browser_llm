const WORKGROUP_SIZE: u32 = 256;

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

var<workgroup> sharedData: array<f32, 256>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(
	@builtin(global_invocation_id) gid: vec3u,
	@builtin(local_invocation_id) lid: vec3u,
	@builtin(workgroup_id) wid: vec3u
) {
  let index = gid.x;
  let localId = lid.x;

 	if (index >= arrayLength(&input)) {
		sharedData[localId] = 0.0;
	} else {
		sharedData[localId] = input[index];
	}

  workgroupBarrier();
  
	var stride: u32 = WORKGROUP_SIZE / 2;
	while (stride > 0) {
		if (localId < stride) {
			sharedData[localId] += sharedData[localId + stride];
		}
		workgroupBarrier();
		stride = stride / 2;
	}

	if (localId == 0) {
		output[wid.x] = sharedData[0];
	}
}