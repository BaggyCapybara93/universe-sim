//! Optional `wgpu` batch propagation for independent Kepler orbits.
//!
//! The GPU path consumes the same local-frame, phase-reduced `f32` parameters
//! as the CPU prototype. Callers can use
//! [`crate::propagate_kepler_f32_batch_local`] as the CPU fallback when no
//! adapter is available.

use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;

use wgpu::util::DeviceExt;

use crate::orbital::{
    LocalF32OrbitState, OrbitalElements, OrbitalError, prepare_kepler_f32_parameters,
};
use crate::time::SimDuration;
use crate::units::Mass;

/// Propagates a batch of independent orbits on an available `wgpu` adapter.
///
/// Each request is `(orbital elements, primary mass, elapsed simulation time)`.
/// Results contain host-relative position in AU and velocity in AU/year, in the
/// same order as the requests. Adapter absence is returned as an error so the
/// caller can select the CPU `f32` path explicitly.
pub fn propagate_kepler_batch(
    requests: &[(OrbitalElements, Mass, SimDuration)],
) -> Result<Vec<LocalF32OrbitState>, GpuError> {
    if requests.is_empty() {
        return Ok(Vec::new());
    }
    GpuKeplerBackend::new()?.propagate_batch(requests)
}

/// Reusable `wgpu` device and pipeline for repeated orbit batches.
pub struct GpuKeplerBackend {
    _instance: wgpu::Instance,
    adapter_info: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    dispatched_orbits: AtomicU64,
}

impl GpuKeplerBackend {
    /// Creates a backend using the first available low-power adapter.
    pub fn new() -> Result<Self, GpuError> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .map_err(|_| GpuError::AdapterUnavailable)?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .map_err(|error| GpuError::RequestDevice(error.to_string()))?;
        let adapter_info = adapter.get_info();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Batched f32 Kepler propagation"),
            source: wgpu::ShaderSource::Wgsl(include_str!("kepler.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Batched f32 Kepler pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self {
            _instance: instance,
            adapter_info,
            device,
            queue,
            pipeline,
            dispatched_orbits: AtomicU64::new(0),
        })
    }

    /// Returns the selected adapter details for diagnostics and benchmarks.
    pub const fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    /// Returns the number of orbit records successfully submitted to the GPU.
    pub fn dispatched_orbits(&self) -> u64 {
        self.dispatched_orbits.load(Ordering::Relaxed)
    }

    /// Executes an independent-orbit batch on this backend's adapter.
    pub fn propagate_batch(
        &self,
        requests: &[(OrbitalElements, Mass, SimDuration)],
    ) -> Result<Vec<LocalF32OrbitState>, GpuError> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let max_batch_size = max_batch_orbits(&self.device.limits());
        if max_batch_size == 0 {
            return Err(GpuError::BatchTooLarge);
        }
        let mut results = Vec::with_capacity(requests.len());
        for batch in requests.chunks(max_batch_size) {
            results.extend(self.propagate_batch_chunk(batch)?);
            self.dispatched_orbits
                .fetch_add(batch.len() as u64, Ordering::Relaxed);
        }
        Ok(results)
    }

    fn propagate_batch_chunk(
        &self,
        requests: &[(OrbitalElements, Mass, SimDuration)],
    ) -> Result<Vec<LocalF32OrbitState>, GpuError> {
        let parameters: Vec<[f32; 8]> = requests
            .iter()
            .map(|(elements, mass, elapsed)| {
                prepare_kepler_f32_parameters(*elements, *mass, *elapsed)
            })
            .collect::<Result<_, _>>()?;
        let mut input_bytes = Vec::with_capacity(parameters.len() * 32);
        for orbit in &parameters {
            for value in orbit {
                input_bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        let output_size = u64::try_from(parameters.len())
            .ok()
            .and_then(|count| count.checked_mul(32))
            .ok_or(GpuError::BatchTooLarge)?;
        let workgroups =
            u32::try_from(parameters.len().div_ceil(64)).map_err(|_| GpuError::BatchTooLarge)?;
        let input = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Kepler orbit inputs"),
                contents: &input_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Kepler orbit outputs"),
            size: output_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Kepler orbit readback"),
            size: output_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Kepler orbit buffers"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Kepler batch commands"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Kepler batch propagation"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, output_size);
        let submission = self.queue.submit([encoder.finish()]);
        let mapped = staging.slice(..);
        let (sender, receiver) = mpsc::sync_channel(1);
        mapped.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|error| GpuError::Poll(error.to_string()))?;
        receiver
            .recv()
            .map_err(|error| GpuError::Mapping(error.to_string()))?
            .map_err(|error| GpuError::Mapping(error.to_string()))?;

        let bytes = mapped.get_mapped_range();
        let mut results = Vec::with_capacity(parameters.len());
        let (orbits, remainder) = bytes.as_ref().as_chunks::<32>();
        debug_assert!(remainder.is_empty());
        for orbit in orbits {
            let read_vec3 = |offset: usize| {
                std::array::from_fn(|axis| {
                    let start = offset + axis * 4;
                    f32::from_le_bytes(orbit[start..start + 4].try_into().unwrap())
                })
            };
            results.push(LocalF32OrbitState {
                position_au: read_vec3(0),
                velocity_au_per_year: read_vec3(16),
            });
        }
        drop(bytes);
        staging.unmap();
        Ok(results)
    }
}

fn max_batch_orbits(limits: &wgpu::Limits) -> usize {
    let bytes_per_orbit = 32_u64;
    let by_binding = u64::from(limits.max_storage_buffer_binding_size) / bytes_per_orbit;
    let by_buffer = limits.max_buffer_size / bytes_per_orbit;
    let by_workgroups = u64::from(limits.max_compute_workgroups_per_dimension).saturating_mul(64);
    usize::try_from(by_binding.min(by_buffer).min(by_workgroups)).unwrap_or(usize::MAX)
}

#[derive(Debug)]
pub enum GpuError {
    AdapterUnavailable,
    RequestDevice(String),
    Poll(String),
    Mapping(String),
    BatchTooLarge,
    Orbital(OrbitalError),
}

impl fmt::Display for GpuError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AdapterUnavailable => {
                formatter.write_str("no compatible GPU adapter is available")
            }
            Self::RequestDevice(error) => write!(formatter, "could not create GPU device: {error}"),
            Self::Poll(error) => write!(formatter, "GPU execution failed: {error}"),
            Self::Mapping(error) => write!(formatter, "could not read GPU results: {error}"),
            Self::BatchTooLarge => formatter.write_str("orbit batch exceeds GPU buffer limits"),
            Self::Orbital(error) => error.fmt(formatter),
        }
    }
}

impl Error for GpuError {}

impl From<OrbitalError> for GpuError {
    fn from(error: OrbitalError) -> Self {
        Self::Orbital(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orbital::propagate_kepler_f32_local;
    use crate::units::{Angle, Length};

    #[test]
    fn gpu_batches_respect_storage_buffer_and_dispatch_limits() {
        let limits = wgpu::Limits::default();
        let batch_size = max_batch_orbits(&limits);
        assert!(batch_size > 0);
        assert!(batch_size as u64 * 32 <= u64::from(limits.max_storage_buffer_binding_size));
        assert!(batch_size as u64 * 32 <= limits.max_buffer_size);
        assert!(batch_size.div_ceil(64) <= limits.max_compute_workgroups_per_dimension as usize);
    }

    #[test]
    fn wgsl_kernel_parses_and_validates_without_a_gpu_adapter() {
        let module = naga::front::wgsl::parse_str(include_str!("kepler.wgsl"))
            .unwrap_or_else(|error| panic!("WGSL parse error: {error:?}"));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("Kepler WGSL kernel should validate");
    }

    #[test]
    fn gpu_batch_matches_cpu_local_f32_when_an_adapter_is_available() {
        let mass = Mass::from_solar_masses(1.0).unwrap();
        let elements = OrbitalElements::new(
            Length::from_astronomical_units(1.0).unwrap(),
            0.4,
            Angle::from_degrees(15.0).unwrap(),
            Angle::from_degrees(23.0).unwrap(),
            Angle::from_degrees(44.0).unwrap(),
            Angle::from_degrees(70.0).unwrap(),
            SimDuration::ZERO,
        )
        .unwrap();
        let requests = [
            (elements, mass, SimDuration::ZERO),
            (elements, mass, SimDuration::from_years(1_000_000).unwrap()),
        ];
        let gpu_results = match propagate_kepler_batch(&requests) {
            Ok(results) => results,
            Err(GpuError::AdapterUnavailable) => {
                eprintln!("skipping GPU comparison: no adapter is available");
                return;
            }
            Err(error) => panic!("GPU propagation failed: {error}"),
        };
        for (request, gpu_result) in requests.iter().zip(gpu_results) {
            let cpu_result = propagate_kepler_f32_local(request.0, request.1, request.2).unwrap();
            for axis in 0..3 {
                assert!(
                    (gpu_result.position_au[axis] - cpu_result.position_au[axis]).abs() < 2.0e-5
                );
                assert!(
                    (gpu_result.velocity_au_per_year[axis] - cpu_result.velocity_au_per_year[axis])
                        .abs()
                        < 2.0e-5
                );
            }
        }
    }
}
