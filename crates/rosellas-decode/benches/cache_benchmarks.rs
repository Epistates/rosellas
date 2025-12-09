//! Benchmarks for LSTM cache and prediction network performance.
//!
//! Run with: `cargo bench -p rosellas-decode`

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use mlx_rs::Array;
use rosellas_decode::LstmStreamCache;

/// Benchmark cache creation with different configurations.
fn bench_cache_creation(c: &mut Criterion) {
    let mut group = c.benchmark_group("cache_creation");

    for num_layers in [1, 2, 4] {
        for hidden_size in [256, 512, 1024] {
            group.bench_with_input(
                BenchmarkId::new(
                    format!("layers={}", num_layers),
                    format!("hidden={}", hidden_size),
                ),
                &(num_layers, hidden_size),
                |b, &(layers, hidden)| {
                    b.iter(|| LstmStreamCache::with_defaults(layers, hidden));
                },
            );
        }
    }

    group.finish();
}

/// Benchmark state push operations with different sizes.
fn bench_cache_push(c: &mut Criterion) {
    let mut group = c.benchmark_group("cache_push");

    for hidden_size in [320, 640, 1280] {
        let num_layers = 2;

        group.throughput(Throughput::Elements(1));
        group.bench_with_input(
            BenchmarkId::new("push_state", format!("hidden={}", hidden_size)),
            &hidden_size,
            |b, &hidden| {
                let mut cache = LstmStreamCache::with_defaults(num_layers, hidden);
                b.iter(|| {
                    let h = Array::zeros::<f32>(&[num_layers as i32, 1, hidden]).unwrap();
                    let c = Array::zeros::<f32>(&[num_layers as i32, 1, hidden]).unwrap();
                    cache.push_state(black_box((h, c))).unwrap();
                });
            },
        );
    }

    group.finish();
}

/// Benchmark sequential push operations (simulating streaming decode).
fn bench_streaming_simulation(c: &mut Criterion) {
    let mut group = c.benchmark_group("streaming_simulation");

    for num_frames in [100, 500, 1000] {
        let num_layers = 2;
        let hidden_size = 640;

        group.throughput(Throughput::Elements(num_frames as u64));
        group.bench_with_input(
            BenchmarkId::new("frames", num_frames),
            &num_frames,
            |b, &frames| {
                b.iter(|| {
                    let mut cache = LstmStreamCache::with_defaults(num_layers, hidden_size);

                    for _ in 0..frames {
                        let h =
                            Array::zeros::<f32>(&[num_layers as i32, 1, hidden_size]).unwrap();
                        let c =
                            Array::zeros::<f32>(&[num_layers as i32, 1, hidden_size]).unwrap();
                        cache.push_state((h, c)).unwrap();

                        // Simulate getting current state for next forward pass
                        let _ = black_box(cache.current_state());
                    }
                });
            },
        );
    }

    group.finish();
}

/// Benchmark cache reset (important for multi-file transcription).
fn bench_cache_reset(c: &mut Criterion) {
    let mut group = c.benchmark_group("cache_reset");

    let num_layers = 2;
    let hidden_size = 640;

    // Pre-fill cache
    let mut cache = LstmStreamCache::with_defaults(num_layers, hidden_size);
    for _ in 0..500 {
        let h = Array::zeros::<f32>(&[num_layers as i32, 1, hidden_size]).unwrap();
        let c = Array::zeros::<f32>(&[num_layers as i32, 1, hidden_size]).unwrap();
        cache.push_state((h, c)).unwrap();
    }

    group.bench_function("reset_filled_cache", |b| {
        b.iter(|| {
            cache.reset();
            // Re-fill for next iteration
            for _ in 0..10 {
                let h = Array::zeros::<f32>(&[num_layers as i32, 1, hidden_size]).unwrap();
                let c = Array::zeros::<f32>(&[num_layers as i32, 1, hidden_size]).unwrap();
                cache.push_state((h, c)).unwrap();
            }
        });
    });

    group.finish();
}

/// Benchmark geometric growth behavior.
fn bench_geometric_growth(c: &mut Criterion) {
    let mut group = c.benchmark_group("geometric_growth");

    // Small initial capacity to trigger growth
    let initial_capacity = 8;
    let num_layers = 2;
    let hidden_size = 320;

    for target_size in [16, 64, 256] {
        group.throughput(Throughput::Elements(target_size as u64));
        group.bench_with_input(
            BenchmarkId::new("grow_to", target_size),
            &target_size,
            |b, &size| {
                b.iter(|| {
                    let mut cache =
                        LstmStreamCache::new(num_layers, hidden_size, initial_capacity);

                    for _ in 0..size {
                        let h =
                            Array::zeros::<f32>(&[num_layers as i32, 1, hidden_size]).unwrap();
                        let c =
                            Array::zeros::<f32>(&[num_layers as i32, 1, hidden_size]).unwrap();
                        cache.push_state((h, c)).unwrap();
                    }

                    black_box(cache.capacity())
                });
            },
        );
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_cache_creation,
    bench_cache_push,
    bench_streaming_simulation,
    bench_cache_reset,
    bench_geometric_growth,
);

criterion_main!(benches);
