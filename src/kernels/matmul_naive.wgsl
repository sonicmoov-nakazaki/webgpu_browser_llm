struct Dimensions {
    M: u32,
    N: u32,
    K: u32,
}

@group(0) @binding(0) var<uniform> dims: Dimensions;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let col = gid.y;

    if (row >= dims.M || col >= dims.N) {
        return;
    }

    var sum: f32 = 0.0;
    for (var k: u32 = 0; k < dims.K; k++) {
        let aIndex = row * dims.K + k;
        let bIndex = k * dims.N + col;
        sum += a[aIndex] * b[bIndex];
    }
    let resultIndex = row * dims.N + col;
    result[resultIndex] = sum;
}