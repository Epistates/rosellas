use crate::AlignedToken;

/// Merge overlapping chunks using longest common subsequence
pub fn merge_chunks(
    chunk1: Vec<AlignedToken>,
    chunk2: Vec<AlignedToken>,
    overlap_tokens: usize,
) -> Vec<AlignedToken> {
    if chunk1.is_empty() {
        return chunk2;
    }
    if chunk2.is_empty() {
        return chunk1;
    }

    // Find the best alignment point in the overlap region
    let overlap1 = &chunk1[chunk1.len().saturating_sub(overlap_tokens)..];
    let overlap2 = &chunk2[..overlap_tokens.min(chunk2.len())];

    // Try to find longest contiguous match first
    if let Some(merge_point) = find_contiguous_match(overlap1, overlap2) {
        let split_point = chunk1.len() - overlap1.len() + merge_point;
        let mut result = chunk1[..split_point].to_vec();

        // Find corresponding point in chunk2
        let chunk2_start = find_chunk2_start(overlap1, overlap2, merge_point);
        result.extend_from_slice(&chunk2[chunk2_start..]);

        return result;
    }

    // Fallback: use LCS to find best alignment
    let lcs = longest_common_subsequence(overlap1, overlap2);

    if lcs.is_empty() {
        // No common subsequence: concatenate with small gap
        let mut result = chunk1;
        result.extend(chunk2);
        return result;
    }

    // Use LCS to determine merge point
    let merge_point = chunk1.len() - overlap1.len() + lcs[0].0;
    let chunk2_start = lcs[0].1;

    let mut result = chunk1[..merge_point].to_vec();
    result.extend_from_slice(&chunk2[chunk2_start..]);

    result
}

fn find_contiguous_match(overlap1: &[AlignedToken], overlap2: &[AlignedToken]) -> Option<usize> {
    let min_match = (overlap1.len() / 2).max(3);

    for start in 0..overlap1.len() {
        let remaining = overlap1.len() - start;
        if remaining < min_match {
            break;
        }

        let match_len = find_match_length(&overlap1[start..], overlap2);
        if match_len >= min_match {
            return Some(start);
        }
    }

    None
}

fn find_match_length(seq1: &[AlignedToken], seq2: &[AlignedToken]) -> usize {
    seq1.iter()
        .zip(seq2.iter())
        .take_while(|(a, b)| a.id == b.id)
        .count()
}

fn find_chunk2_start(
    overlap1: &[AlignedToken],
    overlap2: &[AlignedToken],
    merge_point: usize,
) -> usize {
    let pattern = &overlap1[merge_point..];
    if pattern.is_empty() {
        return 0;
    }

    for i in 0..overlap2.len() {
        if find_match_length(&overlap2[i..], pattern) == pattern.len() {
            return i + pattern.len();
        }
    }

    0
}

fn longest_common_subsequence(
    seq1: &[AlignedToken],
    seq2: &[AlignedToken],
) -> Vec<(usize, usize)> {
    let n = seq1.len();
    let m = seq2.len();

    if n == 0 || m == 0 {
        return vec![];
    }

    // DP table
    let mut dp = vec![vec![0usize; m + 1]; n + 1];

    for i in 1..=n {
        for j in 1..=m {
            if seq1[i - 1].id == seq2[j - 1].id {
                dp[i][j] = dp[i - 1][j - 1] + 1;
            } else {
                dp[i][j] = dp[i - 1][j].max(dp[i][j - 1]);
            }
        }
    }

    // Backtrack to find actual LCS
    let mut result = Vec::new();
    let mut i = n;
    let mut j = m;

    while i > 0 && j > 0 {
        if seq1[i - 1].id == seq2[j - 1].id {
            result.push((i - 1, j - 1));
            i -= 1;
            j -= 1;
        } else if dp[i - 1][j] > dp[i][j - 1] {
            i -= 1;
        } else {
            j -= 1;
        }
    }

    result.reverse();
    result
}
