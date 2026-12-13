                    .abs()
                    .total_cmp(&(left_scores[b] - right_scores[b]).abs())
            });
            if quality == Quality::Balanced {
                let cap = ((all_features.len() as f64).sqrt() * 2.0) as usize;
                ambiguity.truncate(cap.max(8).min(ambiguity.len()));
            }

            let mut improved = true;
            while improved {
                improved = false;
                for &feature in &ambiguity {
                    let in_left = left.contains(&feature);
                    let (candidate_left, candidate_right): (Vec<usize>, Vec<usize>) =
                        if in_left && left.len() > 1 {
                            (
                                left.iter()
                                    .copied()
                                    .filter(|&f| f != feature)
                                    .collect::<Vec<usize>>(),
                                right.iter()
                                    .copied()
                                    .chain(std::iter::once(feature))
                                    .collect::<Vec<usize>>(),
                            )
                        } else if !in_left && right.len() > 1 {
                            (
                                left.iter()
                                    .copied()
                                    .chain(std::iter::once(feature))
                                    .collect::<Vec<usize>>(),
                                right.iter()
                                    .copied()
                                    .filter(|&f| f != feature)
                                    .collect::<Vec<usize>>(),
                            )
                        } else {
                            continue;
                        };
                    let candidate = objective(
                        matrix,
                        width,
                        &candidate_left,
                        &candidate_right,
                        component,
                    )?;
                    if candidate > current + MOVE_TOLERANCE {
                        left = candidate_left;
                        right = candidate_right;
                        current = candidate;
                        improved = true;
                    }
                }
            }
        }

        let mut new_left = left.clone();
        let mut new_right = right.clone();
        new_left.sort_unstable();