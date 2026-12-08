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

    // Convert the row-major Python input into standardized contiguous columns
    // exactly once. The previous kernel repeated centering/scaling divisions for
    // every pair and performed strided reads inside the O(n p^2) hot loop.
    let mut standardized = vec![0.0_f64; rows * cols];
    standardized
        .par_chunks_mut(rows)
        .enumerate()
        .for_each(|(column, column_out)| {
            let mut sum = 0.0;
            for row in 0..rows {
                sum += data[row * cols + column];
            }
            let mean = sum / rows as f64;

            let mut squared = 0.0;
            for row in 0..rows {
                let delta = data[row * cols + column] - mean;
                squared += delta * delta;
            }
            let scale = (squared / rows as f64).sqrt();
            let scale = if scale > EPS { scale } else { 1.0 };

            for row in 0..rows {
                column_out[row] = (data[row * cols + column] - mean) / scale;
            }
        });

    let mut out = vec![0.0; cols * cols];
    out.par_chunks_mut(cols)
        .enumerate()
        .for_each(|(left, row_out)| {
            let left_column = &standardized[left * rows..(left + 1) * rows];
            row_out[left] = 1.0;

            for right in (left + 1)..cols {
                let right_column = &standardized[right * rows..(right + 1) * rows];
                let mut cross = 0.0;
                for row in 0..rows {
                    cross += left_column[row] * right_column[row];
                }
                row_out[right] = (cross / rows as f64).clamp(-1.0, 1.0);
            }
        });

    for left in 0..cols {
        for right in (left + 1)..cols {
            out[right * cols + left] = out[left * cols + right];
        }
    }

    out
}
