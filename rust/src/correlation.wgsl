struct Params {
    rows: u32,
    cols: u32,
    total: u32,
    _pad: u32,
};

@group(0) @binding(0)
var<storage, read> x: array<f32>;

@group(0) @binding(1)
var<storage, read_write> out_corr: array<f32>;

@group(0) @binding(2)
var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= params.total) {
        return;
    }

    let left = index / params.cols;
    let right = index % params.cols;

    if (left == right) {
        out_corr[index] = 1.0;
        return;
    }

    var sum_x = 0.0;
    var sum_y = 0.0;
    var sum_xx = 0.0;
    var sum_yy = 0.0;
    var sum_xy = 0.0;

    var row = 0u;
    loop {
        if (row >= params.rows) {
            break;
        }
        let a = x[row * params.cols + left];
        let b = x[row * params.cols + right];
        sum_x = sum_x + a;
        sum_y = sum_y + b;
        sum_xx = sum_xx + a * a;
        sum_yy = sum_yy + b * b;
        sum_xy = sum_xy + a * b;
        row = row + 1u;
    }

    let n = f32(params.rows);
    let covariance = sum_xy - (sum_x * sum_y) / n;
    let variance_x = sum_xx - (sum_x * sum_x) / n;
    let variance_y = sum_yy - (sum_y * sum_y) / n;

    if (variance_x <= 1e-20 || variance_y <= 1e-20) {
        out_corr[index] = 0.0;
        return;
    }

    let standard_deviation_y = sqrt(variance_y);
    let scaled_covariance = clamp(
        covariance / sqrt(variance_x),
        -standard_deviation_y,
        standard_deviation_y
    );
    let value = scaled_covariance / standard_deviation_y;
    out_corr[index] = clamp(value, -1.0, 1.0);
}
