use rayon::prelude::*;

const EPS: f64 = f64::EPSILON;

pub fn correlation(data: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    if cols == 0 {
        return Vec::new();
    }
    if rows == 0 {
        let mut out = vec![0.0; cols * cols];
        for i in 0..cols {
            out[i * cols + i] = 1.0;
        }
        return out;
    }

    let means: Vec<f64> = (0..cols)
        .into_par_iter()
        .map(|column| {
            let mut sum = 0.0;
            for row in 0..rows {
                sum += data[row * cols + column];
            }
            sum / rows as f64
        })
        .collect();

    let scales: Vec<f64> = (0..cols)
        .into_par_iter()
        .map(|column| {
            let mean = means[column];
            let mut squared = 0.0;
            for row in 0..rows {
                let delta = data[row * cols + column] - mean;
                squared += delta * delta;
            }
            let scale = (squared / rows as f64).sqrt();
            if scale > EPS { scale } else { 1.0 }
        })
        .collect();

    let mut out = vec![0.0; cols * cols];
    out.par_chunks_mut(cols)
        .enumerate()
        .for_each(|(left, row_out)| {
            for right in 0..cols {
                if left == right {
                    row_out[right] = 1.0;
                    continue;
                }

                let left_mean = means[left];
                let right_mean = means[right];
                let left_scale = scales[left];
                let right_scale = scales[right];
                let mut cross = 0.0;

                for row in 0..rows {
                    let a = (data[row * cols + left] - left_mean) / left_scale;
                    let b = (data[row * cols + right] - right_mean) / right_scale;
                    cross += a * b;
                }

                row_out[right] = (cross / rows as f64).clamp(-1.0, 1.0);
            }
        });

    // Remove tiny asymmetry caused by independent floating-point reductions.
    for left in 0..cols {
        for right in (left + 1)..cols {
            let value = 0.5 * (out[left * cols + right] + out[right * cols + left]);
            out[left * cols + right] = value;
            out[right * cols + left] = value;
        }
        out[left * cols + left] = 1.0;
    }

    out
}
