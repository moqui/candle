//! Throughput of the quantized dot products over a matrix far larger than the caches, against a plain read of the same
//! bytes: whether a CPU matvec is bound by memory or by the dot products.
//! `cargo test -p candle-core --release --test vec_dot_bench -- --ignored --nocapture`
use candle_core::quantized::k_quants::{
    BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8K, BlockQ8_0, GgmlType,
};
use rayon::prelude::*;
use std::time::Instant;

const K: usize = 2048;
const BYTES: usize = 256 << 20;

fn bench<T: GgmlType + Sync>(name: &str) {
    let rows = BYTES / (K / T::BLCK_SIZE * std::mem::size_of::<T>());
    let src: Vec<f32> = (0..K * 64)
        .map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0)
        .collect();
    let mut row = vec![T::zeros(); K / T::BLCK_SIZE];
    T::from_float(&src[..K], &mut row);
    let w: Vec<T> = (0..rows).flat_map(|_| row.iter().cloned()).collect();
    let x: Vec<f32> = src[K..2 * K].to_vec();
    let mut xq = vec![T::VecDotType::zeros(); K / T::VecDotType::BLCK_SIZE];
    T::VecDotType::from_float(&x, &mut xq);
    let kb = K / T::BLCK_SIZE;
    let gb = (rows * kb * std::mem::size_of::<T>()) as f64 / 1e9;
    for threads in [1usize, 6, 12] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut out = vec![0f32; rows];
        let run = |out: &mut [f32]| {
            pool.install(|| {
                out.par_chunks_mut(64).enumerate().for_each(|(c, o)| {
                    for (i, v) in o.iter_mut().enumerate() {
                        let r = c * 64 + i;
                        *v = T::vec_dot(K, &w[r * kb..(r + 1) * kb], &xq);
                    }
                })
            })
        };
        run(&mut out);
        let t = Instant::now();
        for _ in 0..5 {
            run(&mut out);
        }
        let s = t.elapsed().as_secs_f64() / 5.0;
        println!("{name:>6} x{threads:>2}: {:6.1} GB/s", gb / s);
    }
}

#[test]
#[ignore = "a benchmark"]
fn vec_dot_throughput() {
    // A plain read of 256 MB, summed, as the memory's ceiling.
    let a: Vec<u64> = (0..BYTES / 8).map(|i| i as u64).collect();
    for threads in [1usize, 6, 12] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let t = Instant::now();
        let mut s = 0u64;
        for _ in 0..5 {
            s = s.wrapping_add(pool.install(|| {
                a.par_chunks(1 << 16)
                    .map(|c| c.iter().fold(0u64, |x, y| x ^ y))
                    .reduce(|| 0, |x, y| x ^ y)
            }));
        }
        println!(
            "  read x{threads:>2}: {:6.1} GB/s ({s})",
            BYTES as f64 * 5.0 / 1e9 / t.elapsed().as_secs_f64()
        );
    }
    bench::<BlockQ4K>("q4k");
    bench::<BlockQ5K>("q5k");
    bench::<BlockQ6K>("q6k");
    bench::<BlockQ8_0>("q8_0");
    let _ = std::any::type_name::<BlockQ8K>();
}
