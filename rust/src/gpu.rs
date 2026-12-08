use std::borrow::Cow;
use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[derive(Debug)]
pub struct GpuInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    rows: u32,
    cols: u32,
    total: u32,
    _pad: u32,
}

fn instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle())
}

async fn adapter() -> Result<wgpu::Adapter, String> {
    instance()
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|error| format!("No usable GPU adapter: {error}"))
}

pub fn discover_gpu() -> Result<GpuInfo, String> {
    pollster::block_on(async {
        let adapter = adapter().await?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err("Only a CPU graphics adapter was discovered.".to_string());
        }
        Ok(GpuInfo {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
        })
    })
}

pub fn correlation(data: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    if cols == 0 {
        return Ok(Vec::new());
    }
    if rows == 0 {
        let mut out = vec![0.0_f32; cols * cols];
        for i in 0..cols {
            out[i * cols + i] = 1.0;
        }
        return Ok(out);
    }

    pollster::block_on(correlation_async(data, rows, cols))
}

async fn correlation_async(data: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    let instance = instance();
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|error| format!("No usable GPU adapter: {error}"))?;

    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        return Err("GPU execution rejected a CPU graphics adapter.".to_string());
    }

    let rows_u32 = u32::try_from(rows)
        .map_err(|_| "GPU correlation supports at most u32::MAX rows.".to_string())?;
    let cols_u32 = u32::try_from(cols)
        .map_err(|_| "GPU correlation supports at most u32::MAX columns.".to_string())?;
    let input_bytes = u64::try_from(std::mem::size_of_val(data))
        .map_err(|_| "GPU input byte size overflow.".to_string())?;
    let output_len = cols
        .checked_mul(cols)
        .ok_or_else(|| "Correlation matrix size overflow.".to_string())?;
    let output_len_u32 = u32::try_from(output_len)
        .map_err(|_| "GPU correlation output has more than u32::MAX elements.".to_string())?;
    let output_bytes = u64::try_from(
        output_len
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "Correlation matrix byte size overflow.".to_string())?,
    )
    .map_err(|_| "Correlation matrix byte size exceeds u64.".to_string())?;

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("varclus-ace-device"),
            ..Default::default()
        })
        .await
        .map_err(|error| format!("Failed to create GPU device: {error}"))?;

    let limits = device.limits();
    let max_storage = limits.max_storage_buffer_binding_size;
    let max_buffer = limits.max_buffer_size;
    if input_bytes > max_storage
        || output_bytes > max_storage
        || input_bytes > max_buffer
        || output_bytes > max_buffer
    {
        return Err(format!(
            "GPU buffer limit exceeded (input={input_bytes}, output={output_bytes}, max_storage={max_storage}, max_buffer={max_buffer})."
        ));
    }
    let workgroups = output_len_u32.div_ceil(256);
    if workgroups > limits.max_compute_workgroups_per_dimension {
        return Err(format!(
            "GPU workgroup limit exceeded (required={workgroups}, max={}).",
            limits.max_compute_workgroups_per_dimension
        ));
    }

    let input_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("varclus-ace-input"),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("varclus-ace-output"),
        size: output_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("varclus-ace-staging"),
        size: output_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let params = Params {
        rows: rows_u32,
        cols: cols_u32,
        total: output_len_u32,
        _pad: 0,
    };
    let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("varclus-ace-params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("varclus-ace-correlation-shader"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("correlation.wgsl"))),
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("varclus-ace-correlation-pipeline"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let bind_group_layout = pipeline.get_bind_group_layout(0);
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("varclus-ace-correlation-bind-group"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: params_buffer.as_entire_binding(),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("varclus-ace-correlation-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("varclus-ace-correlation-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output_buffer, 0, &staging_buffer, 0, output_bytes);
    queue.submit([encoder.finish()]);

    let slice = staging_buffer.slice(..);
    let (sender, receiver) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|error| format!("GPU poll failed: {error}"))?;

    receiver
        .recv()
        .map_err(|error| format!("GPU readback callback failed: {error}"))?
        .map_err(|error| format!("GPU readback mapping failed: {error}"))?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|error| format!("GPU mapped range failed: {error}"))?;
    let result = bytemuck::cast_slice::<u8, f32>(&mapped).to_vec();
    drop(mapped);
    staging_buffer.unmap();

    Ok(result)
}
