use std::num::NonZeroU64;
use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};

use crate::ising::{IsingParams, boltzmann_prob_up};

const PROB_LEVELS: usize = 256;
const ENSEMBLES_PER_WORD: usize = 32;
const INIT_WORKGROUP_SIZE: u32 = 256;
const GRID_WORKGROUP_SIZE: u32 = 16;
pub const DEFAULT_GPU_MAX_BATCH: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Uniforms {
    width: u32,
    height: u32,
    batch_frames: u32,
    chunks: u32,
    ensembles: u32,
    parity: u32,
    step_seed: u32,
    frame_offset: u32,
    side_by_side: u32,
    out_width: u32,
    _pad0: u32,
    _pad1: u32,
}

fn build_q_lut(params: &IsingParams) -> Vec<u32> {
    let beta = 1.0 / params.temperature;
    let mut lut = Vec::with_capacity(256 * (5 + 4 + 3));

    for k in [5usize, 4usize, 3usize] {
        let degree = k - 1;
        for pix in 0..256 {
            for n_up in 0..k {
                let p = boltzmann_prob_up(
                    pix,
                    n_up,
                    degree,
                    beta,
                    params.coupling,
                    params.field_strength,
                );
                let q = ((p * PROB_LEVELS as f64).round() as usize).min(PROB_LEVELS);
                lut.push(q as u32);
            }
        }
    }
    lut
}

pub struct GpuIsingEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_name: String,
    width: usize,
    height: usize,
    out_width: usize,
    max_batch: usize,
    chunks: usize,
    uniform_stride: usize,
    params: IsingParams,
    uniform_buf: wgpu::Buffer,
    frames_buf: wgpu::Buffer,
    out_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    init_pipeline: wgpu::ComputePipeline,
    step_pipeline: wgpu::ComputePipeline,
    reduce_pipeline: wgpu::ComputePipeline,
    uniform_staging: Vec<u8>,
    packed_frames_staging: Vec<u8>,
}

impl GpuIsingEngine {
    pub fn try_new(
        width: usize,
        height: usize,
        requested_batch: usize,
        params: &IsingParams,
    ) -> Result<Self, String> {
        let mut inst_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        inst_desc.backends = wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(inst_desc);

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| format!("no GPU adapter available: {e}"))?;

        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err(format!(
                "skipping software rasterizer '{}' in favor of CPU SIMD backend",
                info.name
            ));
        }

        let adapter_limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("badapple-ising-gpu"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter_limits.clone(),
            ..Default::default()
        }))
        .map_err(|e| format!("failed to open GPU device '{}': {e}", info.name))?;

        let chunks = params.ensembles.div_ceil(ENSEMBLES_PER_WORD);
        let pixels = width * height;
        let out_width = if params.side_by_side { width * 2 } else { width };
        let spins_per_frame_bytes = chunks * pixels * std::mem::size_of::<u32>();

        let min_align = (adapter_limits.min_uniform_buffer_offset_alignment as usize).max(1);
        let uniform_stride = std::mem::size_of::<Uniforms>().div_ceil(min_align) * min_align;

        let max_binding = (adapter_limits.max_storage_buffer_binding_size as usize)
            .min(adapter_limits.max_buffer_size as usize);
        let max_fit = (max_binding / spins_per_frame_bytes).max(1);
        let max_batch = requested_batch.min(max_fit).max(1);

        let total_steps = 1 + 2 * params.sweeps + 1;
        let uniform_size = (total_steps * uniform_stride) as u64;
        let frames_size = ((max_batch * pixels).div_ceil(4) * 4) as u64;
        let lut_data = build_q_lut(params);
        let lut_size = (lut_data.len() * 4) as u64;
        let spins_size = (max_batch * spins_per_frame_bytes) as u64;
        let out_size = (max_batch * out_width * height * 4) as u64;

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: uniform_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frames_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frames_packed"),
            size: frames_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lut_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("q_lut"),
            size: lut_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&lut_buf, 0, bytemuck::cast_slice(&lut_data));

        let spins_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spins"),
            size: spins_size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out_pixels"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ising_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: NonZeroU64::new(std::mem::size_of::<Uniforms>() as u64),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ising_bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniform_buf,
                        offset: 0,
                        size: NonZeroU64::new(std::mem::size_of::<Uniforms>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: frames_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: spins_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ising_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ising_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("ising.wgsl").into()),
        });

        let make_pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let init_pipeline = make_pipeline("init_spins");
        let step_pipeline = make_pipeline("checkerboard_step");
        let reduce_pipeline = make_pipeline("reduce_frames");

        Ok(Self {
            device,
            queue,
            adapter_name: format!("{} ({:?})", info.name, info.backend),
            width,
            height,
            out_width,
            max_batch,
            chunks,
            uniform_stride,
            params: *params,
            uniform_buf,
            frames_buf,
            out_buf,
            readback_buf,
            bind_group,
            init_pipeline,
            step_pipeline,
            reduce_pipeline,
            uniform_staging: vec![0u8; total_steps * uniform_stride],
            packed_frames_staging: vec![0u8; frames_size as usize],
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn simulate_batch(
        &mut self,
        frame_offset: usize,
        frames: &[u8],
        out: &mut [u8],
    ) -> Result<(), String> {
        let in_frame_bytes = self.width * self.height;
        let out_frame_bytes = self.out_width * self.height;
        let batch_frames = frames.len() / in_frame_bytes;
        assert_eq!(frames.len(), batch_frames * in_frame_bytes);
        assert_eq!(out.len(), batch_frames * out_frame_bytes);
        assert!(batch_frames > 0 && batch_frames <= self.max_batch);

        let padded_in = frames.len().div_ceil(4) * 4;
        self.packed_frames_staging[..frames.len()].copy_from_slice(frames);
        if padded_in > frames.len() {
            self.packed_frames_staging[frames.len()..padded_in].fill(0);
        }
        self.queue
            .write_buffer(&self.frames_buf, 0, &self.packed_frames_staging[..padded_in]);

        let uniform_stride = self.uniform_stride;
        let base_seed = (self.params.seed as u32) ^ ((self.params.seed >> 32) as u32);
        let mut write_uniform = |slot: usize, parity: u32, step_seed: u32| {
            let u = Uniforms {
                width: self.width as u32,
                height: self.height as u32,
                batch_frames: batch_frames as u32,
                chunks: self.chunks as u32,
                ensembles: self.params.ensembles as u32,
                parity,
                step_seed,
                frame_offset: frame_offset as u32,
                side_by_side: u32::from(self.params.side_by_side),
                out_width: self.out_width as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let off = slot * uniform_stride;
            let bytes = bytemuck::bytes_of(&u);
            self.uniform_staging[off..off + bytes.len()].copy_from_slice(bytes);
        };

        write_uniform(0, 0, base_seed ^ 0xa5a5_5a5a);
        let mut slot = 1usize;
        for sweep in 0..self.params.sweeps {
            for parity in 0..2u32 {
                let s_seed = base_seed
                    ^ ((sweep as u32).wrapping_mul(0x9e37_79b9))
                    ^ (parity.wrapping_mul(0x85eb_ca6b));
                write_uniform(slot, parity, s_seed);
                slot += 1;
            }
        }
        write_uniform(slot, 0, base_seed);
        let used_uniform_bytes = (slot + 1) * uniform_stride;
        self.queue
            .write_buffer(&self.uniform_buf, 0, &self.uniform_staging[..used_uniform_bytes]);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ising_batch_cmd"),
            });

        // Pass 0: initialize spin chunks
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("init_spins"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.init_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[0]);
            pass.dispatch_workgroups(
                (in_frame_bytes as u32).div_ceil(INIT_WORKGROUP_SIZE),
                self.chunks as u32,
                batch_frames as u32,
            );
        }

        // Pass 1..2*sweeps: checkerboard Glauber sweeps
        let half_w_groups = (self.width as u32).div_ceil(2).div_ceil(GRID_WORKGROUP_SIZE);
        let h_groups = (self.height as u32).div_ceil(GRID_WORKGROUP_SIZE);
        let z_groups = (batch_frames * self.chunks) as u32;

        for s in 1..slot {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("checkerboard_step"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.step_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[(s * uniform_stride) as u32]);
            pass.dispatch_workgroups(half_w_groups, h_groups, z_groups);
        }

        // Final Pass: popcount + ensemble average
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("reduce_frames"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.reduce_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[(slot * uniform_stride) as u32]);
            pass.dispatch_workgroups(
                (self.width as u32).div_ceil(GRID_WORKGROUP_SIZE),
                (self.height as u32).div_ceil(GRID_WORKGROUP_SIZE),
                batch_frames as u32,
            );
        }

        let read_bytes = (out.len() * 4) as u64;
        encoder.copy_buffer_to_buffer(&self.out_buf, 0, &self.readback_buf, 0, read_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = self.readback_buf.slice(0..read_bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU poll failed: {e}"))?;
        rx.recv()
            .map_err(|e| format!("GPU map channel failed: {e}"))?
            .map_err(|e| format!("GPU buffer map failed: {e}"))?;

        {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| format!("GPU mapped range failed: {e}"))?;
            let words: &[u32] = bytemuck::cast_slice(&mapped);
            for (dst, &val) in out.iter_mut().zip(words.iter()) {
                *dst = val as u8;
            }
        }
        self.readback_buf.unmap();

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ising::{BoltzmannLut, IsingWorkspace, simulate_frame};

    #[test]
    fn test_gpu_matches_cpu_coupled_ising_if_available() {
        let width = 32;
        let height = 24;
        let params = IsingParams {
            temperature: 2.45,
            coupling: 1.0,
            field_strength: 0.9,
            sweeps: 16,
            ensembles: 1000,
            seed: 42,
            side_by_side: false,
        };

        let mut engine = match GpuIsingEngine::try_new(width, height, 2, &params) {
            Ok(e) => e,
            Err(reason) => {
                eprintln!("Skipping GPU parity test: {reason}");
                return;
            }
        };

        let mut frame = vec![0u8; width * height];
        for y in 0..height {
            for x in 0..width {
                frame[y * width + x] = if (x * x + y * y) < 250 { 240 } else { 15 };
            }
        }

        let mut gpu_out = vec![0u8; width * height];
        engine
            .simulate_batch(0, &frame, &mut gpu_out)
            .expect("GPU batch failed");

        let lut = BoltzmannLut::from_params(&params);
        let mut ws = IsingWorkspace::new(width, height);
        let mut cpu_out = vec![0u8; width * height];
        simulate_frame(0, &frame, &params, &lut, &mut ws, &mut cpu_out);

        let mut max_diff = 0i32;
        let mut mean_abs_diff = 0.0f64;
        for (&g, &c) in gpu_out.iter().zip(cpu_out.iter()) {
            let diff = (g as i32 - c as i32).abs();
            max_diff = max_diff.max(diff);
            mean_abs_diff += diff as f64;
        }
        mean_abs_diff /= (width * height) as f64;
        assert!(
            mean_abs_diff < 3.5 && max_diff < 18,
            "GPU vs CPU mismatch: mean_abs_diff={mean_abs_diff:.2}, max_diff={max_diff}"
        );
    }
}
