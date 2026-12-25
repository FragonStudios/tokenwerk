pub const START: u64 = 0xcbf29ce484222325;

pub fn add(sum: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(sum, |sum, &byte| {
        (sum ^ byte as u64).wrapping_mul(0x100000001b3)
    })
}

pub fn sample(bytes: &[u8]) -> u64 {
    const PART: usize = 4096;
    const PARTS: usize = 512;
    let part = |at: usize| &bytes[at.min(bytes.len())..bytes.len().min(at + PART)];
    let apart = bytes.len().div_ceil(PARTS).max(PART);
    let first = add(START, &bytes.len().to_le_bytes());
    let sum = (0..bytes.len()).step_by(apart).map(part);
    let sum = sum.fold(first, add);
    add(sum, part(bytes.len().saturating_sub(PART)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sample_sees_the_length_the_start_and_the_end() {
        let all = vec![7u8; 10_000_000];
        let own = sample(&all);
        assert_ne!(sample(&all[1..]), own);
        for at in [0, 9_999_999] {
            let mut other = all.clone();
            other[at] = 8;
            assert_ne!(sample(&other), own, "{at}");
        }
        assert_ne!(sample(&[1, 2]), sample(&[2, 1]));
        assert_eq!(sample(&[]), sample(&[]));
    }
}
