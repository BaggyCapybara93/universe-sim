use std::error::Error;
use std::time::{Duration, Instant};

use universe_sim::gpu::GpuKeplerBackend;
use universe_sim::orbital::propagate_kepler_f32_batch_local;
use universe_sim::units::{Angle, Length, Mass};
use universe_sim::{LocalF32OrbitState, OrbitalElements, SimDuration};

const REPEATS: usize = 5;
type OrbitRequest = (OrbitalElements, Mass, SimDuration);

fn main() -> Result<(), Box<dyn Error>> {
    let initialization_started = Instant::now();
    let backend = GpuKeplerBackend::new()?;
    let initialization_ms = initialization_started.elapsed().as_secs_f64() * 1_000.0;
    println!(
        "batch_size,repeats,gpu_initialization_ms,cpu_median_ms,gpu_median_ms,max_position_rel_error,max_velocity_rel_error"
    );

    for count in [256, 4_096, 16_384, 65_536] {
        let requests = make_orbits(count)?;
        let cpu_warmup = propagate_kepler_f32_batch_local(&requests[..16])?;
        let gpu_warmup = backend.propagate_batch(&requests[..16])?;
        let _ = max_relative_errors(&requests[..16], &cpu_warmup, &gpu_warmup);

        let mut cpu_times = Vec::with_capacity(REPEATS);
        let mut gpu_times = Vec::with_capacity(REPEATS);
        let mut final_cpu = Vec::new();
        let mut final_gpu = Vec::new();
        for _ in 0..REPEATS {
            let started = Instant::now();
            final_cpu = propagate_kepler_f32_batch_local(&requests)?;
            cpu_times.push(started.elapsed());

            let started = Instant::now();
            final_gpu = backend.propagate_batch(&requests)?;
            gpu_times.push(started.elapsed());
        }
        let (position_error, velocity_error) =
            max_relative_errors(&requests, &final_cpu, &final_gpu);
        println!(
            "{count},{REPEATS},{initialization_ms:.3},{:.3},{:.3},{position_error:.6e},{velocity_error:.6e}",
            median_millis(&mut cpu_times),
            median_millis(&mut gpu_times),
        );
    }
    Ok(())
}

fn make_orbits(count: usize) -> Result<Vec<OrbitRequest>, Box<dyn Error>> {
    (0..count)
        .map(|index| {
            let mass_solar = [0.08, 1.0, 8.0, 300.0][index % 4];
            let axis_au = 0.1 + (index % 1_000) as f64 / 1_000.0 * 99.9;
            let eccentricity = (index % 90) as f64 / 100.0;
            let elements = OrbitalElements::new(
                Length::from_astronomical_units(axis_au)?,
                eccentricity,
                Angle::from_degrees((index % 180) as f64)?,
                Angle::from_degrees((index * 7 % 360) as f64)?,
                Angle::from_degrees((index * 13 % 360) as f64)?,
                Angle::from_degrees((index * 19 % 360) as f64)?,
                SimDuration::from_years(12_000)?,
            )?;
            let years = if index % 7 == 0 {
                13_700_000_000
            } else {
                (index as u128 % 1_000_000) * 10_000
            };
            Ok((
                elements,
                Mass::from_solar_masses(mass_solar)?,
                SimDuration::from_years(years)?,
            ))
        })
        .collect()
}

fn max_relative_errors(
    requests: &[OrbitRequest],
    cpu: &[LocalF32OrbitState],
    gpu: &[LocalF32OrbitState],
) -> (f64, f64) {
    requests.iter().zip(cpu).zip(gpu).fold(
        (0.0_f64, 0.0_f64),
        |(position_max, velocity_max), ((request, cpu), gpu)| {
            let axis = request.0.semi_major_axis().astronomical_units();
            let circular_speed = std::f64::consts::TAU * (request.1.solar_masses() / axis).sqrt();
            let position_error = (0..3)
                .map(|axis_index| {
                    (f64::from(cpu.position_au[axis_index])
                        - f64::from(gpu.position_au[axis_index]))
                    .powi(2)
                })
                .sum::<f64>()
                .sqrt()
                / axis;
            let velocity_error = (0..3)
                .map(|axis_index| {
                    (f64::from(cpu.velocity_au_per_year[axis_index])
                        - f64::from(gpu.velocity_au_per_year[axis_index]))
                    .powi(2)
                })
                .sum::<f64>()
                .sqrt()
                / circular_speed;
            (
                position_max.max(position_error),
                velocity_max.max(velocity_error),
            )
        },
    )
}

fn median_millis(times: &mut [Duration]) -> f64 {
    times.sort_unstable();
    times[times.len() / 2].as_secs_f64() * 1_000.0
}
