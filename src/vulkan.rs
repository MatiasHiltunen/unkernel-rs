//! Native Tier-3 Vulkan host (`ash`) serving upstream `unkernel`'s `kwvk` protocol
//! (`AF_VSOCK` host CID 2, port `1018`).
//!
//! Unlike the browser `unkernel.dev` stack (`SPIR-V -> naga -> WGSL -> WebGPU`), this backend
//! feeds guest **raw SPIR-V** directly to `vkCreateShaderModule` on the host's native Vulkan
//! driver (`vulkan-1.dll` / `libvulkan.so.1` / MoltenVK):
//! - Zero SPIR-V → WGSL shader translation or WebGPU binding remapping
//! - Native Vulkan 1.0–1.3 pipelines, compute, render passes, dynamic rendering, queries, and
//!   push constants
//! - Persistent host-mapped buffers on UMA/integrated GPUs (`DEVICE_LOCAL | HOST_VISIBLE`) with
//!   automatic staging fallback on discrete GPUs
//! - Direct swapchain presentation into [`DisplayHost`] for the native `wgpu` UI window.

#![cfg(feature = "vulkan")]

use crate::display::{DisplayHost, FOURCC_ABGR8888, FOURCC_XRGB8888};
use crate::vsock::{VsockHost, VsockListener};
use ash::vk;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use wasmtime::{Result, bail, format_err};

/// Default `AF_VSOCK` host port for `kwvk` (`libvulkan_kw.so`).
pub const KWVK_VSOCK_PORT: u32 = 1018;

const VK_MAX_FRAME: usize = 256 << 20;
const MAX_OBJECTS_PER_SESSION: usize = 1 << 20;

/// Host Vulkan adapter metadata exposed to `hello` replies and UI telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VulkanAdapterInfo {
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: String,
    pub driver_version: u32,
    pub device_type: String,
    pub subgroup_size: u32,
    pub dynamic_rendering: bool,
    pub external_memory_host: bool,
}

/// Runtime telemetry counters for the native Vulkan host.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct VulkanStats {
    pub connections: u64,
    pub active_connections: u64,
    pub messages: u64,
    pub submits: u64,
    pub draws: u64,
    pub dispatches: u64,
    pub presents: u64,
    pub shaders: u64,
    pub pipelines: u64,
    pub bytes_written: u64,
    pub bytes_read: u64,
    pub errors: u64,
}

struct AtomicStats {
    connections: AtomicU64,
    active_connections: AtomicU64,
    messages: AtomicU64,
    submits: AtomicU64,
    draws: AtomicU64,
    dispatches: AtomicU64,
    presents: AtomicU64,
    shaders: AtomicU64,
    pipelines: AtomicU64,
    bytes_written: AtomicU64,
    bytes_read: AtomicU64,
    errors: AtomicU64,
}

impl AtomicStats {
    const fn new() -> Self {
        Self {
            connections: AtomicU64::new(0),
            active_connections: AtomicU64::new(0),
            messages: AtomicU64::new(0),
            submits: AtomicU64::new(0),
            draws: AtomicU64::new(0),
            dispatches: AtomicU64::new(0),
            presents: AtomicU64::new(0),
            shaders: AtomicU64::new(0),
            pipelines: AtomicU64::new(0),
            bytes_written: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            errors: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> VulkanStats {
        VulkanStats {
            connections: self.connections.load(Ordering::Relaxed),
            active_connections: self.active_connections.load(Ordering::Relaxed),
            messages: self.messages.load(Ordering::Relaxed),
            submits: self.submits.load(Ordering::Relaxed),
            draws: self.draws.load(Ordering::Relaxed),
            dispatches: self.dispatches.load(Ordering::Relaxed),
            presents: self.presents.load(Ordering::Relaxed),
            shaders: self.shaders.load(Ordering::Relaxed),
            pipelines: self.pipelines.load(Ordering::Relaxed),
            bytes_written: self.bytes_written.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            errors: self.errors.load(Ordering::Relaxed),
        }
    }
}

struct QueueExec {
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    staging_buf: vk::Buffer,
    staging_mem: vk::DeviceMemory,
    staging_size: u64,
    staging_ptr: *mut u8,
}

unsafe impl Send for QueueExec {}

struct VulkanDeviceCaps {
    dev_api: u32,
    separate_depth_stencil_layouts: bool,
    synchronization2: bool,
    host_query_reset: bool,
    shader_float16: bool,
    texture_compression_bc: bool,
    texture_compression_etc2: bool,
    texture_compression_astc: bool,
    dual_src_blend: bool,
    clip_distances: bool,
    wide_lines: bool,
    timestamp_query: bool,
    float32_filterable: bool,
    depth32float_stencil8: bool,
    subgroups: bool,
}

/// Keep the system Vulkan loader (`vulkan-1.dll` / `libvulkan.so.1`) mapped for the process
/// lifetime so concurrent `VulkanDevice` drops never unload/reload the ICD underneath another thread.
static VK_ENTRY: OnceLock<std::result::Result<ash::Entry, String>> = OnceLock::new();
/// Serialize `vkCreateInstance` / `vkCreateDevice` / `vkDestroyDevice` / `vkDestroyInstance`
/// across threads (some Windows Vulkan ICDs corrupt heap state on concurrent instance lifecycle).
static VK_LIFECYCLE_LOCK: Mutex<()> = Mutex::new(());

fn load_vulkan_entry() -> Result<&'static ash::Entry> {
    match VK_ENTRY.get_or_init(|| unsafe { ash::Entry::load() }.map_err(|e| e.to_string())) {
        Ok(entry) => Ok(entry),
        Err(msg) => bail!("failed to load native Vulkan library: {msg}"),
    }
}

/// Shared native `ash` Vulkan device backing one or more guest `kwvk` connections.
pub struct VulkanDevice {
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    dyn_rendering_khr: Option<ash::khr::dynamic_rendering::Device>,
    ext_dyn_state: Option<ash::ext::extended_dynamic_state::Device>,
    ext_dyn_state2: Option<ash::ext::extended_dynamic_state2::Device>,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    props: vk::PhysicalDeviceProperties,
    caps: VulkanDeviceCaps,
    info: VulkanAdapterInfo,
    exec: Mutex<QueueExec>,
}

impl VulkanDevice {
    /// Load the system Vulkan loader (`vulkan-1.dll` / `libvulkan.so.1` / MoltenVK) and
    /// initialize the best available hardware GPU.
    pub fn new() -> Result<Arc<Self>> {
        let _lifecycle = VK_LIFECYCLE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let entry = load_vulkan_entry()?;

        let loader_api = unsafe { entry.try_enumerate_instance_version() }
            .ok()
            .flatten()
            .unwrap_or(vk::API_VERSION_1_0);
        let target_api = loader_api.min(vk::API_VERSION_1_3);

        let app_name = CString::new("unkernel-rs").unwrap();
        let engine_name = CString::new("unkernel-rs-ash").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .engine_name(&engine_name)
            .api_version(target_api);
        let inst_ci = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&inst_ci, None) }
            .map_err(|e| format_err!("vkCreateInstance failed: {e}"))?;

        let physicals = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format_err!("vkEnumeratePhysicalDevices failed: {e}"))?;
        if physicals.is_empty() {
            unsafe { instance.destroy_instance(None) };
            bail!("no Vulkan physical devices found on host");
        }

        // Rank GPUs: Discrete > Integrated > Virtual > CPU, requiring graphics + compute + transfer.
        let mut best: Option<(
            i32,
            vk::PhysicalDevice,
            u32,
            u32,
            vk::PhysicalDeviceProperties,
        )> = None;
        for phys in physicals {
            let props = unsafe { instance.get_physical_device_properties(phys) };
            let qfamilies = unsafe { instance.get_physical_device_queue_family_properties(phys) };
            let Some((qf_idx, qf_props)) = qfamilies.iter().enumerate().find(|(_, q)| {
                q.queue_count > 0
                    && q.queue_flags
                        .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            }) else {
                continue;
            };
            let name = cstr_to_string(&props.device_name);
            let mut score = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 100,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 80,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 50,
                vk::PhysicalDeviceType::CPU => 10,
                _ => 20,
            };
            // Prefer native hardware ICDs over D3D12/Basic Render Driver shims when both exist.
            if name.contains("Microsoft Basic Render Driver") {
                score -= 60;
            } else if name.contains("Microsoft Direct3D12") {
                score -= 10;
            }
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((
                    score,
                    phys,
                    qf_idx as u32,
                    qf_props.timestamp_valid_bits,
                    props,
                ));
            }
        }

        let Some((_, physical, queue_family, timestamp_valid_bits, props)) = best else {
            unsafe { instance.destroy_instance(None) };
            bail!("no Vulkan physical device with graphics+compute queue found");
        };

        let exts =
            unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
        let has_ext = |target: &CStr| {
            exts.iter().any(|e| {
                let raw = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
                raw == target
            })
        };
        let external_memory_host = has_ext(ash::ext::external_memory_host::NAME);
        let has_dyn_ext = has_ext(ash::khr::dynamic_rendering::NAME);
        let has_eds_ext = has_ext(ash::ext::extended_dynamic_state::NAME);
        let has_eds2_ext = has_ext(ash::ext::extended_dynamic_state2::NAME);

        let dev_api = props.api_version.min(target_api);
        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        if dev_api >= vk::API_VERSION_1_1 {
            let mut props2 =
                vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_props);
            unsafe { instance.get_physical_device_properties2(physical, &mut props2) };
        }
        let subgroup_size = if subgroup_props.subgroup_size.is_power_of_two()
            && subgroup_props.subgroup_size <= 128
        {
            subgroup_props.subgroup_size
        } else {
            32
        };

        let avail_features = unsafe { instance.get_physical_device_features(physical) };
        let mut avail_11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut avail_12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut avail_13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut avail_dyn = vk::PhysicalDeviceDynamicRenderingFeatures::default();
        let mut avail_eds = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default();
        let mut avail_eds2 = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default();
        if dev_api >= vk::API_VERSION_1_1 {
            let mut feat2 = vk::PhysicalDeviceFeatures2::default();
            if dev_api >= vk::API_VERSION_1_2 {
                feat2 = feat2.push_next(&mut avail_11).push_next(&mut avail_12);
            }
            if dev_api >= vk::API_VERSION_1_3 {
                feat2 = feat2.push_next(&mut avail_13);
            } else {
                if has_dyn_ext {
                    feat2 = feat2.push_next(&mut avail_dyn);
                }
                if has_eds_ext {
                    feat2 = feat2.push_next(&mut avail_eds);
                }
                if has_eds2_ext {
                    feat2 = feat2.push_next(&mut avail_eds2);
                }
            }
            unsafe { instance.get_physical_device_features2(physical, &mut feat2) };
        }

        let enabled_features = vk::PhysicalDeviceFeatures::default()
            .independent_blend(avail_features.independent_blend != 0)
            .geometry_shader(avail_features.geometry_shader != 0)
            .tessellation_shader(avail_features.tessellation_shader != 0)
            .sample_rate_shading(avail_features.sample_rate_shading != 0)
            .dual_src_blend(avail_features.dual_src_blend != 0)
            .logic_op(avail_features.logic_op != 0)
            .multi_draw_indirect(avail_features.multi_draw_indirect != 0)
            .draw_indirect_first_instance(avail_features.draw_indirect_first_instance != 0)
            .depth_clamp(avail_features.depth_clamp != 0)
            .depth_bias_clamp(avail_features.depth_bias_clamp != 0)
            .fill_mode_non_solid(avail_features.fill_mode_non_solid != 0)
            .depth_bounds(avail_features.depth_bounds != 0)
            .wide_lines(avail_features.wide_lines != 0)
            .alpha_to_one(avail_features.alpha_to_one != 0)
            .sampler_anisotropy(avail_features.sampler_anisotropy != 0)
            .texture_compression_etc2(avail_features.texture_compression_etc2 != 0)
            .texture_compression_astc_ldr(avail_features.texture_compression_astc_ldr != 0)
            .texture_compression_bc(avail_features.texture_compression_bc != 0)
            .occlusion_query_precise(avail_features.occlusion_query_precise != 0)
            .pipeline_statistics_query(avail_features.pipeline_statistics_query != 0)
            .vertex_pipeline_stores_and_atomics(
                avail_features.vertex_pipeline_stores_and_atomics != 0,
            )
            .fragment_stores_and_atomics(avail_features.fragment_stores_and_atomics != 0)
            .shader_image_gather_extended(avail_features.shader_image_gather_extended != 0)
            .shader_storage_image_extended_formats(
                avail_features.shader_storage_image_extended_formats != 0,
            )
            .shader_storage_image_multisample(avail_features.shader_storage_image_multisample != 0)
            .shader_storage_image_read_without_format(
                avail_features.shader_storage_image_read_without_format != 0,
            )
            .shader_storage_image_write_without_format(
                avail_features.shader_storage_image_write_without_format != 0,
            )
            .shader_uniform_buffer_array_dynamic_indexing(
                avail_features.shader_uniform_buffer_array_dynamic_indexing != 0,
            )
            .shader_sampled_image_array_dynamic_indexing(
                avail_features.shader_sampled_image_array_dynamic_indexing != 0,
            )
            .shader_storage_buffer_array_dynamic_indexing(
                avail_features.shader_storage_buffer_array_dynamic_indexing != 0,
            )
            .shader_storage_image_array_dynamic_indexing(
                avail_features.shader_storage_image_array_dynamic_indexing != 0,
            )
            .shader_clip_distance(avail_features.shader_clip_distance != 0)
            .shader_cull_distance(avail_features.shader_cull_distance != 0)
            .shader_float64(avail_features.shader_float64 != 0)
            .shader_int64(avail_features.shader_int64 != 0)
            .shader_int16(avail_features.shader_int16 != 0)
            .image_cube_array(avail_features.image_cube_array != 0)
            .full_draw_index_uint32(avail_features.full_draw_index_uint32 != 0)
            .inherited_queries(avail_features.inherited_queries != 0);

        let mut enabled_11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(avail_11.storage_buffer16_bit_access != 0)
            .uniform_and_storage_buffer16_bit_access(
                avail_11.uniform_and_storage_buffer16_bit_access != 0,
            )
            .multiview(avail_11.multiview != 0)
            .variable_pointers_storage_buffer(avail_11.variable_pointers_storage_buffer != 0)
            .variable_pointers(avail_11.variable_pointers != 0)
            .shader_draw_parameters(avail_11.shader_draw_parameters != 0);

        let mut enabled_12 = vk::PhysicalDeviceVulkan12Features::default()
            .sampler_mirror_clamp_to_edge(avail_12.sampler_mirror_clamp_to_edge != 0)
            .storage_buffer8_bit_access(avail_12.storage_buffer8_bit_access != 0)
            .uniform_and_storage_buffer8_bit_access(
                avail_12.uniform_and_storage_buffer8_bit_access != 0,
            )
            .shader_float16(avail_12.shader_float16 != 0)
            .shader_int8(avail_12.shader_int8 != 0)
            .sampler_filter_minmax(avail_12.sampler_filter_minmax != 0)
            .scalar_block_layout(avail_12.scalar_block_layout != 0)
            .imageless_framebuffer(avail_12.imageless_framebuffer != 0)
            .uniform_buffer_standard_layout(avail_12.uniform_buffer_standard_layout != 0)
            .shader_subgroup_extended_types(avail_12.shader_subgroup_extended_types != 0)
            .separate_depth_stencil_layouts(avail_12.separate_depth_stencil_layouts != 0)
            .host_query_reset(avail_12.host_query_reset != 0)
            .timeline_semaphore(avail_12.timeline_semaphore != 0)
            .subgroup_broadcast_dynamic_id(avail_12.subgroup_broadcast_dynamic_id != 0);

        let mut enabled_13 = vk::PhysicalDeviceVulkan13Features::default()
            .shader_demote_to_helper_invocation(avail_13.shader_demote_to_helper_invocation != 0)
            .synchronization2(avail_13.synchronization2 != 0)
            .dynamic_rendering(avail_13.dynamic_rendering != 0)
            .maintenance4(avail_13.maintenance4 != 0);

        let mut ext_ptrs: Vec<*const std::ffi::c_char> = Vec::new();
        let use_dyn_khr =
            dev_api < vk::API_VERSION_1_3 && has_dyn_ext && avail_dyn.dynamic_rendering != 0;
        let use_eds_ext =
            dev_api < vk::API_VERSION_1_3 && has_eds_ext && avail_eds.extended_dynamic_state != 0;
        let use_eds2_ext = dev_api < vk::API_VERSION_1_3
            && has_eds2_ext
            && avail_eds2.extended_dynamic_state2 != 0;
        if use_dyn_khr {
            ext_ptrs.push(ash::khr::dynamic_rendering::NAME.as_ptr());
        }
        if use_eds_ext {
            ext_ptrs.push(ash::ext::extended_dynamic_state::NAME.as_ptr());
        }
        if use_eds2_ext {
            ext_ptrs.push(ash::ext::extended_dynamic_state2::NAME.as_ptr());
        }

        let mut dyn_feat =
            vk::PhysicalDeviceDynamicRenderingFeatures::default().dynamic_rendering(true);
        let mut eds_feat = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default()
            .extended_dynamic_state(true);
        let mut eds2_feat = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default()
            .extended_dynamic_state2(true);

        let priorities = [1.0f32];
        let q_ci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let mut dev_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&q_ci)
            .enabled_extension_names(&ext_ptrs)
            .enabled_features(&enabled_features);
        if dev_api >= vk::API_VERSION_1_2 {
            dev_ci = dev_ci.push_next(&mut enabled_11).push_next(&mut enabled_12);
        }
        if dev_api >= vk::API_VERSION_1_3 {
            dev_ci = dev_ci.push_next(&mut enabled_13);
        } else {
            if use_dyn_khr {
                dev_ci = dev_ci.push_next(&mut dyn_feat);
            }
            if use_eds_ext {
                dev_ci = dev_ci.push_next(&mut eds_feat);
            }
            if use_eds2_ext {
                dev_ci = dev_ci.push_next(&mut eds2_feat);
            }
        }

        let device = unsafe { instance.create_device(physical, &dev_ci, None) }
            .map_err(|e| format_err!("vkCreateDevice failed: {e}"))?;
        let dyn_rendering_khr =
            use_dyn_khr.then(|| ash::khr::dynamic_rendering::Device::new(&instance, &device));
        let ext_dyn_state =
            use_eds_ext.then(|| ash::ext::extended_dynamic_state::Device::new(&instance, &device));
        let ext_dyn_state2 = use_eds2_ext
            .then(|| ash::ext::extended_dynamic_state2::Device::new(&instance, &device));

        let dynamic_rendering =
            (dev_api >= vk::API_VERSION_1_3 && avail_13.dynamic_rendering != 0) || use_dyn_khr;
        let r32f_fp = unsafe {
            instance.get_physical_device_format_properties(physical, vk::Format::R32_SFLOAT)
        };
        let d32s8_fp = unsafe {
            instance.get_physical_device_format_properties(physical, vk::Format::D32_SFLOAT_S8_UINT)
        };
        let caps = VulkanDeviceCaps {
            dev_api,
            separate_depth_stencil_layouts: dev_api >= vk::API_VERSION_1_2
                && avail_12.separate_depth_stencil_layouts != 0,
            synchronization2: dev_api >= vk::API_VERSION_1_3 && avail_13.synchronization2 != 0,
            host_query_reset: dev_api >= vk::API_VERSION_1_2 && avail_12.host_query_reset != 0,
            shader_float16: dev_api >= vk::API_VERSION_1_2 && avail_12.shader_float16 != 0,
            texture_compression_bc: avail_features.texture_compression_bc != 0,
            texture_compression_etc2: avail_features.texture_compression_etc2 != 0,
            texture_compression_astc: avail_features.texture_compression_astc_ldr != 0,
            dual_src_blend: avail_features.dual_src_blend != 0,
            clip_distances: avail_features.shader_clip_distance != 0,
            wide_lines: avail_features.wide_lines != 0,
            timestamp_query: timestamp_valid_bits > 0 && props.limits.timestamp_period > 0.0,
            float32_filterable: r32f_fp
                .optimal_tiling_features
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR),
            depth32float_stencil8: d32s8_fp
                .optimal_tiling_features
                .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT),
            subgroups: dev_api >= vk::API_VERSION_1_1
                && !subgroup_props.supported_stages.is_empty(),
        };
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical) };

        let pool_ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let cmd_pool = unsafe { device.create_command_pool(&pool_ci, None) }
            .map_err(|e| format_err!("vkCreateCommandPool failed: {e}"))?;
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd_buf = unsafe { device.allocate_command_buffers(&alloc_ci) }
            .map_err(|e| format_err!("vkAllocateCommandBuffers failed: {e}"))?[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| format_err!("vkCreateFence failed: {e}"))?;

        let api_version = format!(
            "{}.{}.{}",
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version),
            vk::api_version_patch(props.api_version)
        );
        let device_type = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
            vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
            vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual",
            vk::PhysicalDeviceType::CPU => "cpu",
            _ => "other",
        }
        .to_string();
        let info = VulkanAdapterInfo {
            device_name: cstr_to_string(&props.device_name),
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            api_version,
            driver_version: props.driver_version,
            device_type,
            subgroup_size,
            dynamic_rendering,
            external_memory_host,
        };

        Ok(Arc::new(Self {
            instance,
            physical,
            device,
            dyn_rendering_khr,
            ext_dyn_state,
            ext_dyn_state2,
            mem_props,
            props,
            caps,
            info,
            exec: Mutex::new(QueueExec {
                queue,
                cmd_pool,
                cmd_buf,
                fence,
                staging_buf: vk::Buffer::null(),
                staging_mem: vk::DeviceMemory::null(),
                staging_size: 0,
                staging_ptr: std::ptr::null_mut(),
            }),
        }))
    }

    pub fn info(&self) -> &VulkanAdapterInfo {
        &self.info
    }

    unsafe fn cmd_begin_rendering(&self, cmd: vk::CommandBuffer, ri: &vk::RenderingInfo<'_>) {
        if let Some(ref ext) = self.dyn_rendering_khr {
            unsafe { ext.cmd_begin_rendering(cmd, ri) };
        } else {
            unsafe { self.device.cmd_begin_rendering(cmd, ri) };
        }
    }

    unsafe fn cmd_end_rendering(&self, cmd: vk::CommandBuffer) {
        if let Some(ref ext) = self.dyn_rendering_khr {
            unsafe { ext.cmd_end_rendering(cmd) };
        } else {
            unsafe { self.device.cmd_end_rendering(cmd) };
        }
    }

    unsafe fn cmd_set_cull_mode(&self, cmd: vk::CommandBuffer, mode: vk::CullModeFlags) {
        if let Some(ref ext) = self.ext_dyn_state {
            unsafe { ext.cmd_set_cull_mode(cmd, mode) };
        } else if self.caps.dev_api >= vk::API_VERSION_1_3 {
            unsafe { self.device.cmd_set_cull_mode(cmd, mode) };
        }
    }

    unsafe fn cmd_set_front_face(&self, cmd: vk::CommandBuffer, face: vk::FrontFace) {
        if let Some(ref ext) = self.ext_dyn_state {
            unsafe { ext.cmd_set_front_face(cmd, face) };
        } else if self.caps.dev_api >= vk::API_VERSION_1_3 {
            unsafe { self.device.cmd_set_front_face(cmd, face) };
        }
    }

    unsafe fn cmd_set_primitive_topology(
        &self,
        cmd: vk::CommandBuffer,
        topology: vk::PrimitiveTopology,
    ) {
        if let Some(ref ext) = self.ext_dyn_state {
            unsafe { ext.cmd_set_primitive_topology(cmd, topology) };
        } else if self.caps.dev_api >= vk::API_VERSION_1_3 {
            unsafe { self.device.cmd_set_primitive_topology(cmd, topology) };
        }
    }

    unsafe fn cmd_set_viewport_with_count(&self, cmd: vk::CommandBuffer, vps: &[vk::Viewport]) {
        if let Some(ref ext) = self.ext_dyn_state {
            unsafe { ext.cmd_set_viewport_with_count(cmd, vps) };
        } else if self.caps.dev_api >= vk::API_VERSION_1_3 {
            unsafe { self.device.cmd_set_viewport_with_count(cmd, vps) };
        } else {
            unsafe { self.device.cmd_set_viewport(cmd, 0, vps) };
        }
    }

    unsafe fn cmd_set_scissor_with_count(&self, cmd: vk::CommandBuffer, scs: &[vk::Rect2D]) {
        if let Some(ref ext) = self.ext_dyn_state {
            unsafe { ext.cmd_set_scissor_with_count(cmd, scs) };
        } else if self.caps.dev_api >= vk::API_VERSION_1_3 {
            unsafe { self.device.cmd_set_scissor_with_count(cmd, scs) };
        } else {
            unsafe { self.device.cmd_set_scissor(cmd, 0, scs) };
        }
    }

    unsafe fn cmd_bind_vertex_buffers2(
        &self,
        cmd: vk::CommandBuffer,
        first: u32,
        bufs: &[vk::Buffer],
        offs: &[vk::DeviceSize],
        sizes: Option<&[vk::DeviceSize]>,
        strides: Option<&[vk::DeviceSize]>,
    ) {
        if let Some(ref ext) = self.ext_dyn_state {
            unsafe { ext.cmd_bind_vertex_buffers2(cmd, first, bufs, offs, sizes, strides) };
        } else if self.caps.dev_api >= vk::API_VERSION_1_3 {
            unsafe {
                self.device
                    .cmd_bind_vertex_buffers2(cmd, first, bufs, offs, sizes, strides)
            };
        } else {
            unsafe { self.device.cmd_bind_vertex_buffers(cmd, first, bufs, offs) };
        }
    }

    unsafe fn cmd_set_depth_test_enable(&self, cmd: vk::CommandBuffer, enable: bool) {
        if let Some(ref ext) = self.ext_dyn_state {
            unsafe { ext.cmd_set_depth_test_enable(cmd, enable) };
        } else if self.caps.dev_api >= vk::API_VERSION_1_3 {
            unsafe { self.device.cmd_set_depth_test_enable(cmd, enable) };
        }
    }

    unsafe fn cmd_set_depth_write_enable(&self, cmd: vk::CommandBuffer, enable: bool) {
        if let Some(ref ext) = self.ext_dyn_state {
            unsafe { ext.cmd_set_depth_write_enable(cmd, enable) };
        } else if self.caps.dev_api >= vk::API_VERSION_1_3 {
            unsafe { self.device.cmd_set_depth_write_enable(cmd, enable) };
        }
    }

    unsafe fn cmd_set_depth_compare_op(&self, cmd: vk::CommandBuffer, op: vk::CompareOp) {
        if let Some(ref ext) = self.ext_dyn_state {
            unsafe { ext.cmd_set_depth_compare_op(cmd, op) };
        } else if self.caps.dev_api >= vk::API_VERSION_1_3 {
            unsafe { self.device.cmd_set_depth_compare_op(cmd, op) };
        }
    }

    unsafe fn cmd_set_depth_bounds_test_enable(&self, cmd: vk::CommandBuffer, enable: bool) {
        if let Some(ref ext) = self.ext_dyn_state {
            unsafe { ext.cmd_set_depth_bounds_test_enable(cmd, enable) };
        } else if self.caps.dev_api >= vk::API_VERSION_1_3 {
            unsafe { self.device.cmd_set_depth_bounds_test_enable(cmd, enable) };
        }
    }

    unsafe fn cmd_set_stencil_test_enable(&self, cmd: vk::CommandBuffer, enable: bool) {
        if let Some(ref ext) = self.ext_dyn_state {
            unsafe { ext.cmd_set_stencil_test_enable(cmd, enable) };
        } else if self.caps.dev_api >= vk::API_VERSION_1_3 {
            unsafe { self.device.cmd_set_stencil_test_enable(cmd, enable) };
        }
    }

    unsafe fn cmd_set_stencil_op(
        &self,
        cmd: vk::CommandBuffer,
        face_mask: vk::StencilFaceFlags,
        fail_op: vk::StencilOp,
        pass_op: vk::StencilOp,
        depth_fail_op: vk::StencilOp,
        compare_op: vk::CompareOp,
    ) {
        if let Some(ref ext) = self.ext_dyn_state {
            unsafe {
                ext.cmd_set_stencil_op(cmd, face_mask, fail_op, pass_op, depth_fail_op, compare_op)
            };
        } else if self.caps.dev_api >= vk::API_VERSION_1_3 {
            unsafe {
                self.device.cmd_set_stencil_op(
                    cmd,
                    face_mask,
                    fail_op,
                    pass_op,
                    depth_fail_op,
                    compare_op,
                )
            };
        }
    }

    unsafe fn cmd_set_depth_bias_enable(&self, cmd: vk::CommandBuffer, enable: bool) {
        if let Some(ref ext) = self.ext_dyn_state2 {
            unsafe { ext.cmd_set_depth_bias_enable(cmd, enable) };
        } else if self.caps.dev_api >= vk::API_VERSION_1_3 {
            unsafe { self.device.cmd_set_depth_bias_enable(cmd, enable) };
        }
    }

    unsafe fn cmd_set_primitive_restart_enable(&self, cmd: vk::CommandBuffer, enable: bool) {
        if let Some(ref ext) = self.ext_dyn_state2 {
            unsafe { ext.cmd_set_primitive_restart_enable(cmd, enable) };
        } else if self.caps.dev_api >= vk::API_VERSION_1_3 {
            unsafe { self.device.cmd_set_primitive_restart_enable(cmd, enable) };
        }
    }

    fn find_memory_type(
        &self,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        let count = self.mem_props.memory_type_count as usize;
        // First pass: required + preferred
        for i in 0..count {
            if (type_bits & (1u32 << i)) != 0 {
                let flags = self.mem_props.memory_types[i].property_flags;
                if flags.contains(required | preferred) {
                    return Some(i as u32);
                }
            }
        }
        // Second pass: required only
        for i in 0..count {
            if (type_bits & (1u32 << i)) != 0 {
                let flags = self.mem_props.memory_types[i].property_flags;
                if flags.contains(required) {
                    return Some(i as u32);
                }
            }
        }
        None
    }

    fn ensure_staging(&self, exec: &mut QueueExec, min_size: u64) -> Result<(vk::Buffer, *mut u8)> {
        let want = min_size.max(65_536).next_power_of_two();
        if exec.staging_size >= min_size && exec.staging_buf != vk::Buffer::null() {
            return Ok((exec.staging_buf, exec.staging_ptr));
        }
        unsafe {
            if exec.staging_buf != vk::Buffer::null() {
                self.device.unmap_memory(exec.staging_mem);
                self.device.destroy_buffer(exec.staging_buf, None);
                self.device.free_memory(exec.staging_mem, None);
                exec.staging_buf = vk::Buffer::null();
                exec.staging_mem = vk::DeviceMemory::null();
                exec.staging_ptr = std::ptr::null_mut();
                exec.staging_size = 0;
            }
            let buf_ci = vk::BufferCreateInfo::default()
                .size(want)
                .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buf = self
                .device
                .create_buffer(&buf_ci, None)
                .map_err(|e| format_err!("create staging buffer: {e}"))?;
            let req = self.device.get_buffer_memory_requirements(buf);
            let mem_type = self
                .find_memory_type(
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::HOST_CACHED,
                )
                .ok_or_else(|| format_err!("no host-visible memory type for staging buffer"))?;
            let alloc_ci = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            let mem = self
                .device
                .allocate_memory(&alloc_ci, None)
                .map_err(|e| format_err!("allocate staging memory: {e}"))?;
            self.device
                .bind_buffer_memory(buf, mem, 0)
                .map_err(|e| format_err!("bind staging buffer: {e}"))?;
            let ptr = self
                .device
                .map_memory(mem, 0, want, vk::MemoryMapFlags::empty())
                .map_err(|e| format_err!("map staging buffer: {e}"))?
                as *mut u8;
            exec.staging_buf = buf;
            exec.staging_mem = mem;
            exec.staging_size = want;
            exec.staging_ptr = ptr;
            Ok((buf, ptr))
        }
    }

    fn run_oneshot<F>(&self, f: F) -> Result<()>
    where
        F: FnOnce(&ash::Device, vk::CommandBuffer, &mut QueueExec) -> Result<()>,
    {
        let mut exec = self.exec.lock().unwrap();
        let cmd = exec.cmd_buf;
        let fence = exec.fence;
        let queue = exec.queue;
        unsafe {
            self.device
                .reset_fences(&[fence])
                .map_err(|e| format_err!("vkResetFences: {e}"))?;
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format_err!("vkResetCommandBuffer: {e}"))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(cmd, &begin)
                .map_err(|e| format_err!("vkBeginCommandBuffer: {e}"))?;
        }
        let rec_res = f(&self.device, cmd, &mut exec);
        unsafe {
            let end_res = self.device.end_command_buffer(cmd);
            rec_res?;
            end_res.map_err(|e| format_err!("vkEndCommandBuffer: {e}"))?;
            let cmds = [cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            self.device
                .queue_submit(queue, &submit, fence)
                .map_err(|e| format_err!("vkQueueSubmit: {e}"))?;
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format_err!("vkWaitForFences: {e}"))?;
        }
        Ok(())
    }

    fn query_hello_formats(
        &self,
    ) -> (
        serde_json::Map<String, Value>,
        serde_json::Map<String, Value>,
    ) {
        // Standard Vulkan formats checked against the real host physical device.
        const FORMATS: &[vk::Format] = &[
            vk::Format::R8_UNORM,
            vk::Format::R8_SNORM,
            vk::Format::R8_UINT,
            vk::Format::R8_SINT,
            vk::Format::R8G8_UNORM,
            vk::Format::R8G8_SNORM,
            vk::Format::R8G8_UINT,
            vk::Format::R8G8_SINT,
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R8G8B8A8_SNORM,
            vk::Format::R8G8B8A8_UINT,
            vk::Format::R8G8B8A8_SINT,
            vk::Format::R8G8B8A8_SRGB,
            vk::Format::B8G8R8A8_UNORM,
            vk::Format::B8G8R8A8_SRGB,
            vk::Format::A8B8G8R8_UNORM_PACK32,
            vk::Format::A8B8G8R8_SNORM_PACK32,
            vk::Format::A8B8G8R8_UINT_PACK32,
            vk::Format::A8B8G8R8_SINT_PACK32,
            vk::Format::A8B8G8R8_SRGB_PACK32,
            vk::Format::A2B10G10R10_UNORM_PACK32,
            vk::Format::A2B10G10R10_UINT_PACK32,
            vk::Format::R16_UNORM,
            vk::Format::R16_SNORM,
            vk::Format::R16_UINT,
            vk::Format::R16_SINT,
            vk::Format::R16_SFLOAT,
            vk::Format::R16G16_UNORM,
            vk::Format::R16G16_SNORM,
            vk::Format::R16G16_UINT,
            vk::Format::R16G16_SINT,
            vk::Format::R16G16_SFLOAT,
            vk::Format::R16G16B16A16_UNORM,
            vk::Format::R16G16B16A16_SNORM,
            vk::Format::R16G16B16A16_UINT,
            vk::Format::R16G16B16A16_SINT,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::R32_UINT,
            vk::Format::R32_SINT,
            vk::Format::R32_SFLOAT,
            vk::Format::R32G32_UINT,
            vk::Format::R32G32_SINT,
            vk::Format::R32G32_SFLOAT,
            vk::Format::R32G32B32_UINT,
            vk::Format::R32G32B32_SINT,
            vk::Format::R32G32B32_SFLOAT,
            vk::Format::R32G32B32A32_UINT,
            vk::Format::R32G32B32A32_SINT,
            vk::Format::R32G32B32A32_SFLOAT,
            vk::Format::B10G11R11_UFLOAT_PACK32,
            vk::Format::E5B9G9R9_UFLOAT_PACK32,
            vk::Format::D16_UNORM,
            vk::Format::D32_SFLOAT,
            vk::Format::S8_UINT,
            vk::Format::D24_UNORM_S8_UINT,
            vk::Format::D32_SFLOAT_S8_UINT,
            vk::Format::BC1_RGBA_UNORM_BLOCK,
            vk::Format::BC1_RGBA_SRGB_BLOCK,
            vk::Format::BC2_UNORM_BLOCK,
            vk::Format::BC2_SRGB_BLOCK,
            vk::Format::BC3_UNORM_BLOCK,
            vk::Format::BC3_SRGB_BLOCK,
            vk::Format::BC4_UNORM_BLOCK,
            vk::Format::BC4_SNORM_BLOCK,
            vk::Format::BC5_UNORM_BLOCK,
            vk::Format::BC5_SNORM_BLOCK,
            vk::Format::BC6H_UFLOAT_BLOCK,
            vk::Format::BC6H_SFLOAT_BLOCK,
            vk::Format::BC7_UNORM_BLOCK,
            vk::Format::BC7_SRGB_BLOCK,
        ];

        let mut img_formats = serde_json::Map::new();
        let mut texel_formats = serde_json::Map::new();
        for &fmt in FORMATS {
            let fp = unsafe {
                self.instance
                    .get_physical_device_format_properties(self.physical, fmt)
            };
            let opt = fp.optimal_tiling_features;
            let buf = fp.buffer_features;
            let mut caps: u32 = 0;
            if opt.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
                caps |= 1;
            }
            if opt.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR) {
                caps |= 2;
            }
            if opt.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
                caps |= 4;
            }
            if opt.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND) {
                caps |= 8;
            }
            if opt.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
                caps |= 16;
            }
            if opt.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
                caps |= 32;
            }
            if buf.contains(vk::FormatFeatureFlags::VERTEX_BUFFER) {
                caps |= 64;
            }
            if caps != 0 {
                img_formats.insert(fmt.as_raw().to_string(), json!(caps));
            }
            let mut tbits: u32 = 0;
            if buf.contains(vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER) {
                tbits |= 1;
            }
            if buf.contains(vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER) {
                tbits |= 2;
            }
            if buf.contains(vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER_ATOMIC) {
                tbits |= 4;
            }
            if tbits != 0 {
                texel_formats.insert(fmt.as_raw().to_string(), json!(tbits));
            }
        }
        (img_formats, texel_formats)
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        let _lifecycle = VK_LIFECYCLE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Ok(exec) = self.exec.lock() {
                if exec.staging_buf != vk::Buffer::null() {
                    self.device.unmap_memory(exec.staging_mem);
                    self.device.destroy_buffer(exec.staging_buf, None);
                    self.device.free_memory(exec.staging_mem, None);
                }
                self.device.destroy_fence(exec.fence, None);
                self.device.destroy_command_pool(exec.cmd_pool, None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

// ---------------------------------------------------------------------------
// Per-connection native Vulkan object registry (`VkSession`)
// ---------------------------------------------------------------------------

struct VkBufferObj {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    #[allow(dead_code)]
    size: u64,
    aligned_size: u64,
    mapped_ptr: Option<*mut u8>,
}

unsafe impl Send for VkBufferObj {}

struct VkImageObj {
    image: vk::Image,
    memory: vk::DeviceMemory,
    format: vk::Format,
    extent: vk::Extent3D,
    mip_levels: u32,
    array_layers: u32,
    aspect: vk::ImageAspectFlags,
    mip_layouts: Vec<vk::ImageLayout>,
}

struct VkImageViewObj {
    view: vk::ImageView,
    image_id: u32,
    format: vk::Format,
    base_mip: u32,
    level_count: u32,
}

struct VkDescriptorSetLayoutObj {
    layout: vk::DescriptorSetLayout,
}

struct VkRenderPassObj {
    render_pass: vk::RenderPass,
    attachment_layouts: Vec<(vk::ImageLayout, vk::ImageLayout)>,
    attachment_formats: Vec<vk::Format>,
}

struct VkFramebufferObj {
    framebuffer: vk::Framebuffer,
    width: u32,
    height: u32,
    /// `(image_id, base_mip, level_count)` for each framebuffer attachment view.
    attachments: Vec<(u32, u32, u32)>,
}

struct VkPipelineObj {
    pipeline: vk::Pipeline,
    bind_point: vk::PipelineBindPoint,
}

struct VkQueryPoolObj {
    pool: vk::QueryPool,
    query_type: vk::QueryType,
    query_count: u32,
}

/// Stateful per-connection native `ash` Vulkan session speaking the `kwvk` JSON+binary wire protocol.
pub struct VulkanSession {
    dev: Arc<VulkanDevice>,
    display: Arc<DisplayHost>,
    stats: Arc<AtomicStats>,
    buffers: HashMap<u32, VkBufferObj>,
    buffer_views: HashMap<u32, vk::BufferView>,
    images: HashMap<u32, VkImageObj>,
    image_views: HashMap<u32, VkImageViewObj>,
    samplers: HashMap<u32, vk::Sampler>,
    shaders: HashMap<u32, vk::ShaderModule>,
    set_layouts: HashMap<u32, VkDescriptorSetLayoutObj>,
    pipeline_layouts: HashMap<u32, vk::PipelineLayout>,
    render_passes: HashMap<u32, VkRenderPassObj>,
    framebuffers: HashMap<u32, VkFramebufferObj>,
    pipelines: HashMap<u32, VkPipelineObj>,
    descriptor_pools: Vec<vk::DescriptorPool>,
    descriptor_sets: HashMap<u32, (vk::DescriptorSet, vk::DescriptorPool, u32)>,
    query_pools: HashMap<u32, VkQueryPoolObj>,
    tombstones: HashMap<u32, String>,
    active_render_pass: Option<(u32, u32)>,
    presented_any: bool,
    lost: Option<String>,
}

impl VulkanSession {
    pub fn new(dev: Arc<VulkanDevice>, display: Arc<DisplayHost>) -> Self {
        Self::with_stats(dev, display, Arc::new(AtomicStats::new()))
    }

    fn with_stats(
        dev: Arc<VulkanDevice>,
        display: Arc<DisplayHost>,
        stats: Arc<AtomicStats>,
    ) -> Self {
        Self {
            dev,
            display,
            stats,
            buffers: HashMap::new(),
            buffer_views: HashMap::new(),
            images: HashMap::new(),
            image_views: HashMap::new(),
            samplers: HashMap::new(),
            shaders: HashMap::new(),
            set_layouts: HashMap::new(),
            pipeline_layouts: HashMap::new(),
            render_passes: HashMap::new(),
            framebuffers: HashMap::new(),
            pipelines: HashMap::new(),
            descriptor_pools: Vec::new(),
            descriptor_sets: HashMap::new(),
            query_pools: HashMap::new(),
            tombstones: HashMap::new(),
            active_render_pass: None,
            presented_any: false,
            lost: None,
        }
    }

    fn is_lost(&self) -> bool {
        self.lost.is_some()
    }

    fn sanitize_layout(&self, raw: i32) -> vk::ImageLayout {
        let layout = vk::ImageLayout::from_raw(raw);
        match layout {
            vk::ImageLayout::PRESENT_SRC_KHR | vk::ImageLayout::SHARED_PRESENT_KHR => {
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL
            }
            vk::ImageLayout::PREINITIALIZED => vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL
            | vk::ImageLayout::STENCIL_ATTACHMENT_OPTIMAL
                if !self.dev.caps.separate_depth_stencil_layouts =>
            {
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            }
            vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL
            | vk::ImageLayout::STENCIL_READ_ONLY_OPTIMAL
                if !self.dev.caps.separate_depth_stencil_layouts =>
            {
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
            }
            vk::ImageLayout::READ_ONLY_OPTIMAL if !self.dev.caps.synchronization2 => {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            }
            vk::ImageLayout::ATTACHMENT_OPTIMAL if !self.dev.caps.synchronization2 => {
                vk::ImageLayout::GENERAL
            }
            other => other,
        }
    }

    fn total_objects(&self) -> usize {
        self.buffers.len()
            + self.buffer_views.len()
            + self.images.len()
            + self.image_views.len()
            + self.samplers.len()
            + self.shaders.len()
            + self.set_layouts.len()
            + self.pipeline_layouts.len()
            + self.render_passes.len()
            + self.framebuffers.len()
            + self.pipelines.len()
            + self.descriptor_sets.len()
            + self.query_pools.len()
    }

    fn check_object_cap(&self) -> Result<()> {
        if self.total_objects() >= MAX_OBJECTS_PER_SESSION {
            bail!("Vulkan object limit ({MAX_OBJECTS_PER_SESSION}) exceeded");
        }
        Ok(())
    }

    /// Process one decoded `kwvk` JSON message + optional binary payload.
    /// Returns `Some((reply_json, reply_binary))` when the request carries `"r": N` (or errors fatally).
    pub fn handle_message(&mut self, msg: &Value, binary: &[u8]) -> Option<(Value, Vec<u8>)> {
        self.stats.messages.fetch_add(1, Ordering::Relaxed);
        let req_id = msg.get("r").and_then(|v| v.as_u64());
        let op = msg.get("op").and_then(|v| v.as_str()).unwrap_or("");

        let res = match op {
            "hello" => self.op_hello(msg),
            "vkCreateBuffer" => self.op_create_buffer(msg).map(|()| (json!({}), Vec::new())),
            "vkCreateBufferView" => self
                .op_create_buffer_view(msg)
                .map(|()| (json!({}), Vec::new())),
            "writeBuffer" => self
                .op_write_buffer(msg, binary)
                .map(|()| (json!({}), Vec::new())),
            "readBuffer" => self.op_read_buffer(msg),
            "vkCreateImage" => self.op_create_image(msg).map(|()| (json!({}), Vec::new())),
            "vkCreateImageView" => self
                .op_create_image_view(msg)
                .map(|()| (json!({}), Vec::new())),
            "vkCreateSampler" => self
                .op_create_sampler(msg)
                .map(|()| (json!({}), Vec::new())),
            "vkCreateShaderModule" => self
                .op_create_shader_module(msg, binary)
                .map(|()| (json!({}), Vec::new())),
            "vkCreateDescriptorSetLayout" => self
                .op_create_descriptor_set_layout(msg)
                .map(|()| (json!({}), Vec::new())),
            "vkCreatePipelineLayout" => self
                .op_create_pipeline_layout(msg)
                .map(|()| (json!({}), Vec::new())),
            "vkCreateRenderPass" | "vkCreateRenderPass2" => self
                .op_create_render_pass(msg)
                .map(|()| (json!({}), Vec::new())),
            "vkCreateFramebuffer" => self
                .op_create_framebuffer(msg)
                .map(|()| (json!({}), Vec::new())),
            "vkCreateGraphicsPipelines" => self
                .op_create_graphics_pipeline(msg)
                .map(|()| (json!({}), Vec::new())),
            "vkCreateComputePipelines" => self
                .op_create_compute_pipeline(msg)
                .map(|()| (json!({}), Vec::new())),
            "vkAllocateDescriptorSets" => self
                .op_allocate_descriptor_sets(msg)
                .map(|()| (json!({}), Vec::new())),
            "vkUpdateDescriptorSets" => self
                .op_update_descriptor_sets(msg)
                .map(|()| (json!({}), Vec::new())),
            "vkCreateQueryPool" => self
                .op_create_query_pool(msg)
                .map(|()| (json!({}), Vec::new())),
            "vkResetQueryPool" => self
                .op_reset_query_pool(msg)
                .map(|()| (json!({}), Vec::new())),
            "getQueryPoolResults" => self.op_get_query_pool_results(msg),
            "vkQueueSubmit" => self.op_queue_submit(msg).map(|()| (json!({}), Vec::new())),
            "present" => self.op_present(msg),
            "sync" => self.op_sync().map(|()| (json!({}), Vec::new())),
            "destroy" => {
                self.op_destroy(msg);
                Ok((json!({}), Vec::new()))
            }
            "exportImages" => Err(format_err!(
                "external Wayland export not enabled on native host"
            )),
            other => Err(format_err!("unsupported kwvk op {other:?}")),
        };

        match res {
            Ok((mut reply, bin)) => {
                if let Some(r) = req_id {
                    if let Some(obj) = reply.as_object_mut() {
                        obj.insert("r".to_string(), json!(r));
                    }
                    Some((reply, bin))
                } else {
                    None
                }
            }
            Err(e) => {
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
                let reason = format!("{e:#}");
                if let Some(r) = req_id {
                    Some((json!({ "r": r, "err": reason }), Vec::new()))
                } else if is_creation_op(op) {
                    // Record tombstone for failed async creations so later use reports a clean error.
                    if let Some(id) = msg.get("id").and_then(|v| v.as_u64()) {
                        self.tombstones
                            .insert(id as u32, format!("failed at creation ({op}: {reason})"));
                    } else if let Some(sets) = msg.get("sets").and_then(|v| v.as_array()) {
                        for s in sets {
                            if let Some(id) = s.get("id").and_then(|v| v.as_u64()) {
                                self.tombstones.insert(
                                    id as u32,
                                    format!("failed at creation ({op}: {reason})"),
                                );
                            }
                        }
                    }
                    None
                } else {
                    // Per kwvk Loud Failures: a failed non-creation request without `r` loses the device.
                    let msg_lost = format!("{op}: {reason}");
                    self.lost = Some(msg_lost.clone());
                    Some((json!({ "r": 0, "lost": msg_lost }), Vec::new()))
                }
            }
        }
    }

    fn op_hello(&self, msg: &Value) -> Result<(Value, Vec<u8>)> {
        let lim = &self.dev.props.limits;
        let caps = &self.dev.caps;
        let (formats, texel_formats) = self.dev.query_hello_formats();
        let req_sg = msg
            .get("subgroupSize")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
        let subgroup_size = if req_sg > 0 && req_sg.is_power_of_two() && req_sg <= 128 {
            req_sg
        } else {
            self.dev.info.subgroup_size
        };

        let max_storage = (lim.max_storage_buffer_range as u64).min(1 << 30);
        let max_buffer = max_storage.max(256 << 20).min(1 << 30);
        let max_texel_elems = (lim.max_texel_buffer_elements as u64).max(65536);

        let limits = json!({
            "maxTextureDimension1D": lim.max_image_dimension1_d,
            "maxTextureDimension2D": lim.max_image_dimension2_d,
            "maxTextureDimension3D": lim.max_image_dimension3_d,
            "maxTextureArrayLayers": lim.max_image_array_layers,
            "maxBindGroups": lim.max_bound_descriptor_sets.min(8),
            "maxBindingsPerBindGroup": 1000,
            "maxDynamicUniformBuffersPerPipelineLayout": lim.max_descriptor_set_uniform_buffers_dynamic,
            "maxDynamicStorageBuffersPerPipelineLayout": lim.max_descriptor_set_storage_buffers_dynamic,
            "maxSampledTexturesPerShaderStage": lim.max_per_stage_descriptor_sampled_images,
            "maxSamplersPerShaderStage": lim.max_per_stage_descriptor_samplers,
            "maxStorageBuffersPerShaderStage": lim.max_per_stage_descriptor_storage_buffers,
            "maxStorageTexturesPerShaderStage": lim.max_per_stage_descriptor_storage_images,
            "maxUniformBuffersPerShaderStage": lim.max_per_stage_descriptor_uniform_buffers,
            "maxUniformBufferBindingSize": lim.max_uniform_buffer_range,
            "maxStorageBufferBindingSize": max_storage,
            "minUniformBufferOffsetAlignment": lim.min_uniform_buffer_offset_alignment.max(16),
            "minStorageBufferOffsetAlignment": lim.min_storage_buffer_offset_alignment.max(16),
            "maxVertexBuffers": lim.max_vertex_input_bindings,
            "maxBufferSize": max_buffer,
            "maxVertexAttributes": lim.max_vertex_input_attributes,
            "maxVertexBufferArrayStride": lim.max_vertex_input_binding_stride,
            "maxInterStageShaderVariables": (lim.max_vertex_output_components / 4).max(16),
            "maxColorAttachments": lim.max_color_attachments,
            "maxColorAttachmentBytesPerSample": 64,
            "maxComputeWorkgroupStorageSize": lim.max_compute_shared_memory_size,
            "maxComputeInvocationsPerWorkgroup": lim.max_compute_work_group_invocations,
            "maxComputeWorkgroupSizeX": lim.max_compute_work_group_size[0],
            "maxComputeWorkgroupSizeY": lim.max_compute_work_group_size[1],
            "maxComputeWorkgroupSizeZ": lim.max_compute_work_group_size[2],
            "maxComputeWorkgroupsPerDimension": lim.max_compute_work_group_count[0],
        });

        let mut features: Vec<&'static str> = vec!["texture-component-swizzle"];
        if caps.float32_filterable {
            features.push("float32-filterable");
        }
        if caps.depth32float_stencil8 {
            features.push("depth32float-stencil8");
        }
        if caps.timestamp_query {
            features.push("timestamp-query");
        }
        if caps.clip_distances {
            features.push("clip-distances");
        }
        if caps.dual_src_blend {
            features.push("dual-source-blending");
        }
        if caps.subgroups {
            features.push("subgroups");
        }
        if caps.shader_float16 {
            features.push("shader-f16");
        }
        if caps.texture_compression_bc {
            features.push("texture-compression-bc");
        }
        if caps.texture_compression_etc2 {
            features.push("texture-compression-etc2");
        }
        if caps.texture_compression_astc {
            features.push("texture-compression-astc");
        }

        let reply = json!({
            "version": 1,
            "adapter": {
                "vendor": format!("0x{:04x}", self.dev.info.vendor_id),
                "architecture": self.dev.info.device_type,
                "device": self.dev.info.device_name,
                "description": format!(
                    "native ash Vulkan {} ({})",
                    self.dev.info.api_version,
                    self.dev.info.device_name
                ),
            },
            "limits": limits,
            "features": features,
            "formats": formats,
            "subgroupSize": subgroup_size,
            "texelBuffers": {
                "formats": texel_formats,
                "maxElements": max_texel_elems,
            }
        });
        Ok((reply, Vec::new()))
    }

    fn op_create_buffer(&mut self, msg: &Value) -> Result<()> {
        self.check_object_cap()?;
        let id = req_u32(msg, "id")?;
        let size = req_u64(msg, "size")?.max(4);
        let usage_raw = opt_u32(msg, "usage").unwrap_or(0);
        let usage = (vk::BufferUsageFlags::from_raw(usage_raw)
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::STORAGE_BUFFER)
            & !vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let aligned_size = (size + 15) & !15;

        let buf_ci = vk::BufferCreateInfo::default()
            .size(aligned_size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.dev.device.create_buffer(&buf_ci, None) }
            .map_err(|e| format_err!("vkCreateBuffer({id}): {e}"))?;
        let req = unsafe { self.dev.device.get_buffer_memory_requirements(buffer) };

        // Prefer HOST_VISIBLE | HOST_COHERENT | DEVICE_LOCAL (zero-copy direct map on UMA/Adreno/iGPU).
        let (mem_type, host_visible) = if let Some(mt) = self.dev.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) {
            (mt, true)
        } else {
            let mt = self
                .dev
                .find_memory_type(
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    vk::MemoryPropertyFlags::empty(),
                )
                .ok_or_else(|| format_err!("no suitable Vulkan memory type for buffer {id}"))?;
            (mt, false)
        };

        let alloc_ci = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = unsafe { self.dev.device.allocate_memory(&alloc_ci, None) }.map_err(|e| {
            unsafe { self.dev.device.destroy_buffer(buffer, None) };
            format_err!("vkAllocateMemory(buffer {id}): {e}")
        })?;
        if let Err(e) = unsafe { self.dev.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.dev.device.destroy_buffer(buffer, None);
                self.dev.device.free_memory(memory, None);
            }
            bail!("vkBindBufferMemory({id}): {e}");
        }
        let mapped_ptr = if host_visible {
            let ptr = unsafe {
                self.dev
                    .device
                    .map_memory(memory, 0, aligned_size, vk::MemoryMapFlags::empty())
            }
            .map_err(|e| format_err!("vkMapMemory({id}): {e}"))? as *mut u8;
            Some(ptr)
        } else {
            None
        };

        self.buffers.insert(
            id,
            VkBufferObj {
                buffer,
                memory,
                size,
                aligned_size,
                mapped_ptr,
            },
        );
        Ok(())
    }

    fn op_create_buffer_view(&mut self, msg: &Value) -> Result<()> {
        self.check_object_cap()?;
        let id = req_u32(msg, "id")?;
        let buf_id = req_u32(msg, "buffer")?;
        let buf = self.get_buffer(buf_id)?;
        let format = vk::Format::from_raw(req_i32(msg, "format")?);
        let offset = opt_u64(msg, "offset").unwrap_or(0);
        let range_val = msg.get("range").and_then(|v| v.as_i64()).unwrap_or(-1);
        let range = if range_val < 0 {
            vk::WHOLE_SIZE
        } else {
            range_val as u64
        };
        let ci = vk::BufferViewCreateInfo::default()
            .buffer(buf.buffer)
            .format(format)
            .offset(offset)
            .range(range);
        let view = unsafe { self.dev.device.create_buffer_view(&ci, None) }
            .map_err(|e| format_err!("vkCreateBufferView({id}): {e}"))?;
        self.buffer_views.insert(id, view);
        Ok(())
    }

    fn op_write_buffer(&mut self, msg: &Value, binary: &[u8]) -> Result<()> {
        let buf_id = req_u32(msg, "buffer")?;
        let offset = opt_u64(msg, "offset").unwrap_or(0);
        let len = binary.len() as u64;
        if len == 0 {
            return Ok(());
        }
        let (vk_buf, mapped_ptr, cap_size) = {
            let b = self.get_buffer(buf_id)?;
            (b.buffer, b.mapped_ptr, b.aligned_size)
        };
        if offset.saturating_add(len) > cap_size {
            bail!("writeBuffer({buf_id}) out of bounds: {offset}+{len} > {cap_size}");
        }
        if let Some(ptr) = mapped_ptr {
            // Fast path: persistent direct memcpy into host-visible Vulkan memory.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    binary.as_ptr(),
                    ptr.add(offset as usize),
                    binary.len(),
                );
            }
        } else {
            let dev = self.dev.clone();
            dev.run_oneshot(|device, cmd, exec| {
                let (staging, sptr) = dev.ensure_staging(exec, len)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(binary.as_ptr(), sptr, binary.len());
                    let region = [vk::BufferCopy::default()
                        .src_offset(0)
                        .dst_offset(offset)
                        .size(len)];
                    device.cmd_copy_buffer(cmd, staging, vk_buf, &region);
                }
                Ok(())
            })?;
        }
        self.stats.bytes_written.fetch_add(len, Ordering::Relaxed);
        Ok(())
    }

    fn op_read_buffer(&mut self, msg: &Value) -> Result<(Value, Vec<u8>)> {
        let buf_id = req_u32(msg, "buffer")?;
        let offset = opt_u64(msg, "offset").unwrap_or(0);
        let size = req_u64(msg, "size")?;
        if size as usize > VK_MAX_FRAME {
            bail!("readBuffer size {size} exceeds limit");
        }
        let (vk_buf, mapped_ptr, buf_size) = {
            let b = self.get_buffer(buf_id)?;
            (b.buffer, b.mapped_ptr, b.aligned_size)
        };
        if offset.saturating_add(size) > buf_size {
            bail!("readBuffer({buf_id}) out of bounds: {offset}+{size} > {buf_size}");
        }
        let mut out = vec![0u8; size as usize];
        if size > 0 {
            if let Some(ptr) = mapped_ptr {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        ptr.add(offset as usize),
                        out.as_mut_ptr(),
                        size as usize,
                    );
                }
            } else {
                let dev = self.dev.clone();
                dev.run_oneshot(|device, cmd, exec| {
                    let (staging, _) = dev.ensure_staging(exec, size)?;
                    let region = [vk::BufferCopy::default()
                        .src_offset(offset)
                        .dst_offset(0)
                        .size(size)];
                    unsafe {
                        device.cmd_copy_buffer(cmd, vk_buf, staging, &region);
                    }
                    Ok(())
                })?;
                let exec = self.dev.exec.lock().unwrap();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        exec.staging_ptr,
                        out.as_mut_ptr(),
                        size as usize,
                    );
                }
            }
        }
        self.stats.bytes_read.fetch_add(size, Ordering::Relaxed);
        Ok((json!({}), out))
    }

    fn op_create_image(&mut self, msg: &Value) -> Result<()> {
        self.check_object_cap()?;
        let id = req_u32(msg, "id")?;
        let image_type = vk::ImageType::from_raw(opt_i32(msg, "imageType").unwrap_or(1));
        let format = vk::Format::from_raw(req_i32(msg, "format")?);
        let ext_obj = msg.get("extent");
        let extent = vk::Extent3D {
            width: ext_obj
                .and_then(|e| opt_u32(e, "width"))
                .unwrap_or(1)
                .max(1),
            height: ext_obj
                .and_then(|e| opt_u32(e, "height"))
                .unwrap_or(1)
                .max(1),
            depth: ext_obj
                .and_then(|e| opt_u32(e, "depth"))
                .unwrap_or(1)
                .max(1),
        };
        let mip_levels = opt_u32(msg, "mipLevels").unwrap_or(1).max(1);
        let array_layers = opt_u32(msg, "arrayLayers").unwrap_or(1).max(1);
        let samples = vk::SampleCountFlags::from_raw(opt_u32(msg, "samples").unwrap_or(1).max(1));
        let base_flags = vk::ImageCreateFlags::from_raw(opt_u32(msg, "flags").unwrap_or(0));
        let base_usage = vk::ImageUsageFlags::from_raw(opt_u32(msg, "usage").unwrap_or(0));
        let usage =
            base_usage | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        // Per kwvk (`VK_KHR_swapchain_mutable_format` / `VK_KHR_image_format_list`): allow
        // UNORM<->SRGB views on single-sampled color images that have an sRGB/UNORM twin.
        let mut flags = base_flags;
        if samples == vk::SampleCountFlags::TYPE_1 && format_has_srgb_twin(format) {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
            if self.dev.caps.dev_api >= vk::API_VERSION_1_1
                && usage.contains(vk::ImageUsageFlags::STORAGE)
            {
                flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
            }
        }

        let make_ci = |f: vk::ImageCreateFlags, u: vk::ImageUsageFlags| {
            vk::ImageCreateInfo::default()
                .flags(f)
                .image_type(image_type)
                .format(format)
                .extent(extent)
                .mip_levels(mip_levels)
                .array_layers(array_layers)
                .samples(samples)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(u)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
        };
        let ci = make_ci(flags, usage);
        let image = match unsafe { self.dev.device.create_image(&ci, None) } {
            Ok(img) => img,
            Err(_) if flags != base_flags => {
                let fallback_ci = make_ci(base_flags, usage);
                unsafe { self.dev.device.create_image(&fallback_ci, None) }
                    .map_err(|e| format_err!("vkCreateImage({id}): {e}"))?
            }
            Err(e) => bail!("vkCreateImage({id}): {e}"),
        };
        let req = unsafe { self.dev.device.get_image_memory_requirements(image) };
        let mem_type = self
            .dev
            .find_memory_type(
                req.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::empty(),
            )
            .ok_or_else(|| format_err!("no device-local memory for image {id}"))?;
        let alloc_ci = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = unsafe { self.dev.device.allocate_memory(&alloc_ci, None) }.map_err(|e| {
            unsafe { self.dev.device.destroy_image(image, None) };
            format_err!("vkAllocateMemory(image {id}): {e}")
        })?;
        if let Err(e) = unsafe { self.dev.device.bind_image_memory(image, memory, 0) } {
            unsafe {
                self.dev.device.destroy_image(image, None);
                self.dev.device.free_memory(memory, None);
            }
            bail!("vkBindImageMemory({id}): {e}");
        }

        self.images.insert(
            id,
            VkImageObj {
                image,
                memory,
                format,
                extent,
                mip_levels,
                array_layers,
                aspect: format_aspect(format),
                mip_layouts: vec![vk::ImageLayout::UNDEFINED; mip_levels as usize],
            },
        );
        Ok(())
    }

    fn op_create_image_view(&mut self, msg: &Value) -> Result<()> {
        self.check_object_cap()?;
        let id = req_u32(msg, "id")?;
        let image_id = req_u32(msg, "image")?;
        let img = self.get_image(image_id)?;
        let vk_img = img.image;
        let default_aspect = img.aspect;
        let view_type = vk::ImageViewType::from_raw(opt_i32(msg, "viewType").unwrap_or(1));
        let format = vk::Format::from_raw(opt_i32(msg, "format").unwrap_or(img.format.as_raw()));
        let components = parse_component_mapping(msg.get("components"));
        let subresource_range = parse_subresource_range(
            msg.get("subresourceRange"),
            default_aspect,
            img.mip_levels,
            img.array_layers,
        );
        let base_mip = subresource_range
            .base_mip_level
            .min(img.mip_levels.saturating_sub(1));
        let level_count = if subresource_range.level_count == vk::REMAINING_MIP_LEVELS {
            img.mip_levels.saturating_sub(base_mip).max(1)
        } else {
            subresource_range
                .level_count
                .min(img.mip_levels.saturating_sub(base_mip))
                .max(1)
        };
        let ci = vk::ImageViewCreateInfo::default()
            .image(vk_img)
            .view_type(view_type)
            .format(format)
            .components(components)
            .subresource_range(subresource_range);
        let view = unsafe { self.dev.device.create_image_view(&ci, None) }
            .map_err(|e| format_err!("vkCreateImageView({id}): {e}"))?;
        self.image_views.insert(
            id,
            VkImageViewObj {
                view,
                image_id,
                format,
                base_mip,
                level_count,
            },
        );
        Ok(())
    }

    fn op_create_sampler(&mut self, msg: &Value) -> Result<()> {
        self.check_object_cap()?;
        let id = req_u32(msg, "id")?;
        let ci = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::from_raw(opt_i32(msg, "magFilter").unwrap_or(1)))
            .min_filter(vk::Filter::from_raw(opt_i32(msg, "minFilter").unwrap_or(1)))
            .mipmap_mode(vk::SamplerMipmapMode::from_raw(
                opt_i32(msg, "mipmapMode").unwrap_or(1),
            ))
            .address_mode_u(vk::SamplerAddressMode::from_raw(
                opt_i32(msg, "addressModeU").unwrap_or(0),
            ))
            .address_mode_v(vk::SamplerAddressMode::from_raw(
                opt_i32(msg, "addressModeV").unwrap_or(0),
            ))
            .address_mode_w(vk::SamplerAddressMode::from_raw(
                opt_i32(msg, "addressModeW").unwrap_or(0),
            ))
            .mip_lod_bias(opt_f32(msg, "mipLodBias").unwrap_or(0.0))
            .anisotropy_enable(opt_bool(msg, "anisotropyEnable"))
            .max_anisotropy(opt_f32(msg, "maxAnisotropy").unwrap_or(1.0))
            .compare_enable(opt_bool(msg, "compareEnable"))
            .compare_op(vk::CompareOp::from_raw(
                opt_i32(msg, "compareOp").unwrap_or(0),
            ))
            .min_lod(opt_f32(msg, "minLod").unwrap_or(0.0))
            .max_lod(opt_f32(msg, "maxLod").unwrap_or(vk::LOD_CLAMP_NONE))
            .border_color(vk::BorderColor::from_raw(
                opt_i32(msg, "borderColor").unwrap_or(0),
            ))
            .unnormalized_coordinates(opt_bool(msg, "unnormalizedCoordinates"));
        let sampler = unsafe { self.dev.device.create_sampler(&ci, None) }
            .map_err(|e| format_err!("vkCreateSampler({id}): {e}"))?;
        self.samplers.insert(id, sampler);
        Ok(())
    }

    fn op_create_shader_module(&mut self, msg: &Value, binary: &[u8]) -> Result<()> {
        self.check_object_cap()?;
        let id = req_u32(msg, "id")?;
        if binary.is_empty() || !binary.len().is_multiple_of(4) {
            bail!("invalid SPIR-V byte length {}", binary.len());
        }
        let words: Vec<u32> = binary
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        let ci = vk::ShaderModuleCreateInfo::default().code(&words);
        let module = unsafe { self.dev.device.create_shader_module(&ci, None) }
            .map_err(|e| format_err!("vkCreateShaderModule({id}): {e}"))?;
        self.shaders.insert(id, module);
        self.stats.shaders.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn op_create_descriptor_set_layout(&mut self, msg: &Value) -> Result<()> {
        self.check_object_cap()?;
        let id = req_u32(msg, "id")?;
        let mut vk_bindings = Vec::new();
        let mut immutable_holders: Vec<Vec<vk::Sampler>> = Vec::new();
        if let Some(arr) = field(msg, "bindings").and_then(|v| v.as_array()) {
            for b in arr {
                let binding = opt_u32(b, "binding").unwrap_or(0);
                let dtype = vk::DescriptorType::from_raw(opt_i32(b, "descriptorType").unwrap_or(0));
                let count = opt_u32(b, "descriptorCount").unwrap_or(1);
                let stage_flags =
                    vk::ShaderStageFlags::from_raw(opt_u32(b, "stageFlags").unwrap_or(0x7fff_ffff));
                let mut imm = Vec::new();
                if let Some(sids) = field(b, "immutableSamplers").and_then(|v| v.as_array()) {
                    for sid in sids {
                        let s = sid.as_u64().unwrap_or(0) as u32;
                        if let Some(&smp) = self.samplers.get(&s) {
                            imm.push(smp);
                        }
                    }
                }
                immutable_holders.push(imm);
                vk_bindings.push((binding, dtype, count, stage_flags));
            }
        }
        let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = vk_bindings
            .iter()
            .enumerate()
            .map(|(idx, &(binding, dtype, count, stage_flags))| {
                let mut d = vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(dtype)
                    .descriptor_count(count)
                    .stage_flags(stage_flags);
                if !immutable_holders[idx].is_empty()
                    && immutable_holders[idx].len() == count as usize
                {
                    d = d.immutable_samplers(&immutable_holders[idx]);
                }
                d
            })
            .collect();
        let ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let layout = unsafe { self.dev.device.create_descriptor_set_layout(&ci, None) }
            .map_err(|e| format_err!("vkCreateDescriptorSetLayout({id}): {e}"))?;
        self.set_layouts
            .insert(id, VkDescriptorSetLayoutObj { layout });
        Ok(())
    }

    fn op_create_pipeline_layout(&mut self, msg: &Value) -> Result<()> {
        self.check_object_cap()?;
        let id = req_u32(msg, "id")?;
        let mut layouts = Vec::new();
        if let Some(arr) = field(msg, "setLayouts").and_then(|v| v.as_array()) {
            for v in arr {
                let lid = v.as_u64().unwrap_or(0) as u32;
                let sl = self
                    .set_layouts
                    .get(&lid)
                    .ok_or_else(|| format_err!("unknown descriptorSetLayout {lid}"))?;
                layouts.push(sl.layout);
            }
        }
        let mut push_ranges = Vec::new();
        if let Some(arr) = field(msg, "pushConstantRanges").and_then(|v| v.as_array()) {
            for r in arr {
                push_ranges.push(vk::PushConstantRange {
                    stage_flags: vk::ShaderStageFlags::from_raw(
                        opt_u32(r, "stageFlags").unwrap_or(0),
                    ),
                    offset: opt_u32(r, "offset").unwrap_or(0),
                    size: opt_u32(r, "size").unwrap_or(0),
                });
            }
        }
        let ci = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&layouts)
            .push_constant_ranges(&push_ranges);
        let layout = unsafe { self.dev.device.create_pipeline_layout(&ci, None) }
            .map_err(|e| format_err!("vkCreatePipelineLayout({id}): {e}"))?;
        self.pipeline_layouts.insert(id, layout);
        Ok(())
    }

    fn op_create_render_pass(&mut self, msg: &Value) -> Result<()> {
        self.check_object_cap()?;
        let id = req_u32(msg, "id")?;
        let mut attachments = Vec::new();
        let mut attachment_layouts = Vec::new();
        let mut attachment_formats = Vec::new();
        if let Some(arr) = field(msg, "attachments").and_then(|v| v.as_array()) {
            for a in arr {
                let fmt = vk::Format::from_raw(opt_i32(a, "format").unwrap_or(0));
                let init_layout = self.sanitize_layout(opt_i32(a, "initialLayout").unwrap_or(0));
                let final_layout = self.sanitize_layout(opt_i32(a, "finalLayout").unwrap_or(2));
                attachment_layouts.push((init_layout, final_layout));
                attachment_formats.push(fmt);
                attachments.push(
                    vk::AttachmentDescription::default()
                        .flags(vk::AttachmentDescriptionFlags::from_raw(
                            opt_u32(a, "flags").unwrap_or(0),
                        ))
                        .format(fmt)
                        .samples(vk::SampleCountFlags::from_raw(
                            opt_u32(a, "samples").unwrap_or(1).max(1),
                        ))
                        .load_op(vk::AttachmentLoadOp::from_raw(
                            opt_i32(a, "loadOp").unwrap_or(0),
                        ))
                        .store_op(vk::AttachmentStoreOp::from_raw(
                            opt_i32(a, "storeOp").unwrap_or(0),
                        ))
                        .stencil_load_op(vk::AttachmentLoadOp::from_raw(
                            opt_i32(a, "stencilLoadOp").unwrap_or(2),
                        ))
                        .stencil_store_op(vk::AttachmentStoreOp::from_raw(
                            opt_i32(a, "stencilStoreOp").unwrap_or(1),
                        ))
                        .initial_layout(init_layout)
                        .final_layout(final_layout),
                );
            }
        }

        struct SubpassData {
            bind_point: vk::PipelineBindPoint,
            inputs: Vec<vk::AttachmentReference>,
            colors: Vec<vk::AttachmentReference>,
            resolves: Vec<vk::AttachmentReference>,
            depth: Option<vk::AttachmentReference>,
            preserves: Vec<u32>,
        }
        let mut sub_data = Vec::new();
        if let Some(arr) = field(msg, "subpasses").and_then(|v| v.as_array()) {
            for sp in arr {
                let parse_ref = |v: &Value| vk::AttachmentReference {
                    attachment: opt_u32(v, "attachment").unwrap_or(vk::ATTACHMENT_UNUSED),
                    layout: self.sanitize_layout(opt_i32(v, "layout").unwrap_or(2)),
                };
                let parse_refs = |name: &str| -> Vec<vk::AttachmentReference> {
                    field(sp, name)
                        .and_then(|v| v.as_array())
                        .map(|list| list.iter().map(parse_ref).collect())
                        .unwrap_or_default()
                };
                let depth = field(sp, "depthStencilAttachment")
                    .filter(|v| v.is_object())
                    .map(parse_ref);
                let preserves = field(sp, "preserveAttachments")
                    .and_then(|v| v.as_array())
                    .map(|list| {
                        list.iter()
                            .filter_map(|x| x.as_u64().map(|u| u as u32))
                            .collect()
                    })
                    .unwrap_or_default();
                sub_data.push(SubpassData {
                    bind_point: vk::PipelineBindPoint::from_raw(
                        opt_i32(sp, "pipelineBindPoint").unwrap_or(0),
                    ),
                    inputs: parse_refs("inputAttachments"),
                    colors: parse_refs("colorAttachments"),
                    resolves: parse_refs("resolveAttachments"),
                    depth,
                    preserves,
                });
            }
        }
        let subpasses: Vec<vk::SubpassDescription<'_>> = sub_data
            .iter()
            .map(|sd| {
                let mut desc = vk::SubpassDescription::default()
                    .pipeline_bind_point(sd.bind_point)
                    .input_attachments(&sd.inputs)
                    .color_attachments(&sd.colors)
                    .preserve_attachments(&sd.preserves);
                if !sd.resolves.is_empty() {
                    desc = desc.resolve_attachments(&sd.resolves);
                }
                if let Some(d) = &sd.depth {
                    desc = desc.depth_stencil_attachment(d);
                }
                desc
            })
            .collect();

        let mut deps = Vec::new();
        if let Some(arr) = field(msg, "dependencies").and_then(|v| v.as_array()) {
            for d in arr {
                deps.push(
                    vk::SubpassDependency::default()
                        .src_subpass(opt_u32(d, "srcSubpass").unwrap_or(vk::SUBPASS_EXTERNAL))
                        .dst_subpass(opt_u32(d, "dstSubpass").unwrap_or(0))
                        .src_stage_mask(vk::PipelineStageFlags::from_raw(
                            opt_u32(d, "srcStageMask").unwrap_or(0),
                        ))
                        .dst_stage_mask(vk::PipelineStageFlags::from_raw(
                            opt_u32(d, "dstStageMask").unwrap_or(0),
                        ))
                        .src_access_mask(vk::AccessFlags::from_raw(
                            opt_u32(d, "srcAccessMask").unwrap_or(0),
                        ))
                        .dst_access_mask(vk::AccessFlags::from_raw(
                            opt_u32(d, "dstAccessMask").unwrap_or(0),
                        ))
                        .dependency_flags(vk::DependencyFlags::from_raw(
                            opt_u32(d, "dependencyFlags").unwrap_or(0),
                        )),
                );
            }
        }

        let ci = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&deps);
        let rp = unsafe { self.dev.device.create_render_pass(&ci, None) }
            .map_err(|e| format_err!("vkCreateRenderPass({id}): {e}"))?;
        self.render_passes.insert(
            id,
            VkRenderPassObj {
                render_pass: rp,
                attachment_layouts,
                attachment_formats,
            },
        );
        Ok(())
    }

    fn op_create_framebuffer(&mut self, msg: &Value) -> Result<()> {
        self.check_object_cap()?;
        let id = req_u32(msg, "id")?;
        let rp_id = req_u32(msg, "renderPass")?;
        let rp = self
            .render_passes
            .get(&rp_id)
            .ok_or_else(|| format_err!("unknown renderPass {rp_id}"))?
            .render_pass;
        let mut views = Vec::new();
        let mut att_meta = Vec::new();
        if let Some(arr) = field(msg, "attachments").and_then(|v| v.as_array()) {
            for v in arr {
                let vid = v.as_u64().unwrap_or(0) as u32;
                let iv = self
                    .image_views
                    .get(&vid)
                    .ok_or_else(|| format_err!("unknown imageView {vid}"))?;
                views.push(iv.view);
                att_meta.push((iv.image_id, iv.base_mip, iv.level_count));
            }
        }
        let width = opt_u32(msg, "width").unwrap_or(1).max(1);
        let height = opt_u32(msg, "height").unwrap_or(1).max(1);
        let layers = opt_u32(msg, "layers").unwrap_or(1).max(1);
        let ci = vk::FramebufferCreateInfo::default()
            .render_pass(rp)
            .attachments(&views)
            .width(width)
            .height(height)
            .layers(layers);
        let fb = unsafe { self.dev.device.create_framebuffer(&ci, None) }
            .map_err(|e| format_err!("vkCreateFramebuffer({id}): {e}"))?;
        self.framebuffers.insert(
            id,
            VkFramebufferObj {
                framebuffer: fb,
                width,
                height,
                attachments: att_meta,
            },
        );
        Ok(())
    }

    fn op_create_compute_pipeline(&mut self, msg: &Value) -> Result<()> {
        self.check_object_cap()?;
        let id = req_u32(msg, "id")?;
        let layout_id = req_u32(msg, "layout")?;
        let layout = *self
            .pipeline_layouts
            .get(&layout_id)
            .ok_or_else(|| format_err!("unknown pipelineLayout {layout_id}"))?;
        let stage_val = msg
            .get("stage")
            .ok_or_else(|| format_err!("missing compute stage"))?;
        let parsed = self.parse_shader_stage(stage_val)?;
        let spec_info = parsed.spec_info();
        let mut stage_ci = vk::PipelineShaderStageCreateInfo::default()
            .stage(parsed.stage)
            .module(parsed.module)
            .name(&parsed.entry);
        if let Some(ref si) = spec_info {
            stage_ci = stage_ci.specialization_info(si);
        }
        let ci = vk::ComputePipelineCreateInfo::default()
            .stage(stage_ci)
            .layout(layout);
        let pipes = unsafe {
            self.dev
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[ci], None)
        }
        .map_err(|(_, e)| format_err!("vkCreateComputePipelines({id}): {e}"))?;
        self.pipelines.insert(
            id,
            VkPipelineObj {
                pipeline: pipes[0],
                bind_point: vk::PipelineBindPoint::COMPUTE,
            },
        );
        self.stats.pipelines.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn op_create_graphics_pipeline(&mut self, msg: &Value) -> Result<()> {
        self.check_object_cap()?;
        let id = req_u32(msg, "id")?;
        let layout_id = req_u32(msg, "layout")?;
        let layout = *self
            .pipeline_layouts
            .get(&layout_id)
            .ok_or_else(|| format_err!("unknown pipelineLayout {layout_id}"))?;
        let rp_id = opt_u32(msg, "renderPass").unwrap_or(0);
        let render_pass = if rp_id == 0 {
            vk::RenderPass::null()
        } else {
            self.render_passes
                .get(&rp_id)
                .ok_or_else(|| format_err!("unknown renderPass {rp_id}"))?
                .render_pass
        };
        let subpass = opt_u32(msg, "subpass").unwrap_or(0);

        let stages_arr = field(msg, "stages")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format_err!("missing graphics pipeline stages"))?;
        let mut parsed_stages = Vec::with_capacity(stages_arr.len());
        for sv in stages_arr {
            parsed_stages.push(self.parse_shader_stage(sv)?);
        }
        let spec_infos: Vec<Option<vk::SpecializationInfo<'_>>> =
            parsed_stages.iter().map(|s| s.spec_info()).collect();
        let stage_cis: Vec<vk::PipelineShaderStageCreateInfo<'_>> = parsed_stages
            .iter()
            .enumerate()
            .map(|(i, ps)| {
                let mut ci = vk::PipelineShaderStageCreateInfo::default()
                    .stage(ps.stage)
                    .module(ps.module)
                    .name(&ps.entry);
                if let Some(ref si) = spec_infos[i] {
                    ci = ci.specialization_info(si);
                }
                ci
            })
            .collect();

        // Vertex input
        let mut v_bindings = Vec::new();
        let mut v_attrs = Vec::new();
        if let Some(vi) = field(msg, "vertexInputState") {
            if let Some(bs) = field(vi, "vertexBindingDescriptions").and_then(|v| v.as_array()) {
                for b in bs {
                    v_bindings.push(vk::VertexInputBindingDescription {
                        binding: opt_u32(b, "binding").unwrap_or(0),
                        stride: opt_u32(b, "stride").unwrap_or(0),
                        input_rate: vk::VertexInputRate::from_raw(
                            opt_i32(b, "inputRate").unwrap_or(0),
                        ),
                    });
                }
            }
            if let Some(attrs) = field(vi, "vertexAttributeDescriptions").and_then(|v| v.as_array())
            {
                for a in attrs {
                    v_attrs.push(vk::VertexInputAttributeDescription {
                        location: opt_u32(a, "location").unwrap_or(0),
                        binding: opt_u32(a, "binding").unwrap_or(0),
                        format: vk::Format::from_raw(opt_i32(a, "format").unwrap_or(0)),
                        offset: opt_u32(a, "offset").unwrap_or(0),
                    });
                }
            }
        }
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&v_bindings)
            .vertex_attribute_descriptions(&v_attrs);

        // Input assembly
        let ia = field(msg, "inputAssemblyState");
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::from_raw(
                ia.and_then(|x| opt_i32(x, "topology")).unwrap_or(3),
            ))
            .primitive_restart_enable(
                ia.map(|x| opt_bool(x, "primitiveRestartEnable"))
                    .unwrap_or(false),
            );

        // Dynamic state (parsed early because VIEWPORT_WITH_COUNT / SCISSOR_WITH_COUNT require 0 counts).
        let mut dyn_states = Vec::new();
        if let Some(arr) = field(msg, "dynamicState")
            .and_then(|x| field(x, "dynamicStates"))
            .and_then(|v| v.as_array())
        {
            for d in arr {
                if let Some(code) = d.as_i64() {
                    dyn_states.push(vk::DynamicState::from_raw(code as i32));
                }
            }
        }
        let has_vp_with_count = dyn_states.contains(&vk::DynamicState::VIEWPORT_WITH_COUNT);
        let has_sc_with_count = dyn_states.contains(&vk::DynamicState::SCISSOR_WITH_COUNT);
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        // Viewport & scissor
        let mut viewports = Vec::new();
        let mut scissors = Vec::new();
        let mut vp_count = if has_vp_with_count { 0 } else { 1 };
        let mut sc_count = if has_sc_with_count { 0 } else { 1 };
        if let Some(vs) = field(msg, "viewportState") {
            if !has_vp_with_count {
                vp_count = opt_u32(vs, "viewportCount").unwrap_or(1);
                if let Some(arr) = field(vs, "viewports").and_then(|v| v.as_array()) {
                    for vp in arr {
                        viewports.push(parse_viewport(vp));
                    }
                }
            }
            if !has_sc_with_count {
                sc_count = opt_u32(vs, "scissorCount").unwrap_or(1);
                if let Some(arr) = field(vs, "scissors").and_then(|v| v.as_array()) {
                    for sc in arr {
                        scissors.push(parse_rect2d(sc));
                    }
                }
            }
        }
        let mut viewport_state = vk::PipelineViewportStateCreateInfo::default();
        if !viewports.is_empty() {
            viewport_state = viewport_state.viewports(&viewports);
        } else {
            viewport_state.viewport_count = vp_count;
        }
        if !scissors.is_empty() {
            viewport_state = viewport_state.scissors(&scissors);
        } else {
            viewport_state.scissor_count = sc_count;
        }

        // Rasterization
        let rs = field(msg, "rasterizationState");
        let rasterizer_discard = rs
            .map(|x| opt_bool(x, "rasterizerDiscardEnable"))
            .unwrap_or(false);
        let raw_line_width = rs.and_then(|x| opt_f32(x, "lineWidth")).unwrap_or(1.0);
        let line_width = if self.dev.caps.wide_lines {
            raw_line_width.max(0.01)
        } else {
            1.0
        };
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(rs.map(|x| opt_bool(x, "depthClampEnable")).unwrap_or(false))
            .rasterizer_discard_enable(rasterizer_discard)
            .polygon_mode(vk::PolygonMode::from_raw(
                rs.and_then(|x| opt_i32(x, "polygonMode")).unwrap_or(0),
            ))
            .cull_mode(vk::CullModeFlags::from_raw(
                rs.and_then(|x| opt_u32(x, "cullMode")).unwrap_or(0),
            ))
            .front_face(vk::FrontFace::from_raw(
                rs.and_then(|x| opt_i32(x, "frontFace")).unwrap_or(0),
            ))
            .depth_bias_enable(rs.map(|x| opt_bool(x, "depthBiasEnable")).unwrap_or(false))
            .depth_bias_constant_factor(
                rs.and_then(|x| opt_f32(x, "depthBiasConstantFactor"))
                    .unwrap_or(0.0),
            )
            .depth_bias_clamp(rs.and_then(|x| opt_f32(x, "depthBiasClamp")).unwrap_or(0.0))
            .depth_bias_slope_factor(
                rs.and_then(|x| opt_f32(x, "depthBiasSlopeFactor"))
                    .unwrap_or(0.0),
            )
            .line_width(line_width);

        // Multisample
        let ms = field(msg, "multisampleState");
        let sample_masks: Vec<u32> = ms
            .and_then(|x| field(x, "sampleMask"))
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as u32))
                    .collect()
            })
            .unwrap_or_default();
        let mut multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::from_raw(
                ms.and_then(|x| opt_u32(x, "rasterizationSamples"))
                    .unwrap_or(1)
                    .max(1),
            ))
            .sample_shading_enable(
                ms.map(|x| opt_bool(x, "sampleShadingEnable"))
                    .unwrap_or(false),
            )
            .min_sample_shading(
                ms.and_then(|x| opt_f32(x, "minSampleShading"))
                    .unwrap_or(1.0),
            )
            .alpha_to_coverage_enable(
                ms.map(|x| opt_bool(x, "alphaToCoverageEnable"))
                    .unwrap_or(false),
            )
            .alpha_to_one_enable(ms.map(|x| opt_bool(x, "alphaToOneEnable")).unwrap_or(false));
        if !sample_masks.is_empty() {
            multisample = multisample.sample_mask(&sample_masks);
        }

        // Depth/stencil
        let ds = field(msg, "depthStencilState");
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(ds.map(|x| opt_bool(x, "depthTestEnable")).unwrap_or(false))
            .depth_write_enable(ds.map(|x| opt_bool(x, "depthWriteEnable")).unwrap_or(false))
            .depth_compare_op(vk::CompareOp::from_raw(
                ds.and_then(|x| opt_i32(x, "depthCompareOp")).unwrap_or(1),
            ))
            .depth_bounds_test_enable(
                ds.map(|x| opt_bool(x, "depthBoundsTestEnable"))
                    .unwrap_or(false),
            )
            .stencil_test_enable(
                ds.map(|x| opt_bool(x, "stencilTestEnable"))
                    .unwrap_or(false),
            )
            .front(parse_stencil_op(ds.and_then(|x| x.get("front"))))
            .back(parse_stencil_op(ds.and_then(|x| x.get("back"))))
            .min_depth_bounds(ds.and_then(|x| opt_f32(x, "minDepthBounds")).unwrap_or(0.0))
            .max_depth_bounds(ds.and_then(|x| opt_f32(x, "maxDepthBounds")).unwrap_or(1.0));

        // Color blend
        let mut cb_atts = Vec::new();
        let cb = field(msg, "colorBlendState");
        if let Some(arr) = cb
            .and_then(|x| field(x, "attachments"))
            .and_then(|v| v.as_array())
        {
            for a in arr {
                cb_atts.push(
                    vk::PipelineColorBlendAttachmentState::default()
                        .blend_enable(opt_bool(a, "blendEnable"))
                        .src_color_blend_factor(vk::BlendFactor::from_raw(
                            opt_i32(a, "srcColorBlendFactor").unwrap_or(1),
                        ))
                        .dst_color_blend_factor(vk::BlendFactor::from_raw(
                            opt_i32(a, "dstColorBlendFactor").unwrap_or(0),
                        ))
                        .color_blend_op(vk::BlendOp::from_raw(
                            opt_i32(a, "colorBlendOp").unwrap_or(0),
                        ))
                        .src_alpha_blend_factor(vk::BlendFactor::from_raw(
                            opt_i32(a, "srcAlphaBlendFactor").unwrap_or(1),
                        ))
                        .dst_alpha_blend_factor(vk::BlendFactor::from_raw(
                            opt_i32(a, "dstAlphaBlendFactor").unwrap_or(0),
                        ))
                        .alpha_blend_op(vk::BlendOp::from_raw(
                            opt_i32(a, "alphaBlendOp").unwrap_or(0),
                        ))
                        .color_write_mask(vk::ColorComponentFlags::from_raw(
                            opt_u32(a, "colorWriteMask").unwrap_or(0xf),
                        )),
                );
            }
        }
        let blend_constants = cb
            .and_then(|x| x.get("blendConstants"))
            .and_then(|v| v.as_array())
            .map(|a| {
                [
                    a.first().and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                    a.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                    a.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                    a.get(3).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                ]
            })
            .unwrap_or([0.0; 4]);
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(cb.map(|x| opt_bool(x, "logicOpEnable")).unwrap_or(false))
            .logic_op(vk::LogicOp::from_raw(
                cb.and_then(|x| opt_i32(x, "logicOp")).unwrap_or(3),
            ))
            .attachments(&cb_atts)
            .blend_constants(blend_constants);

        // Optional dynamic rendering info when renderPass == 0
        let mut dyn_color_fmts = Vec::new();
        let mut dyn_rendering_ci = None;
        if render_pass == vk::RenderPass::null()
            && let Some(rend) = msg.get("rendering")
        {
            if let Some(arr) = field(rend, "colorAttachmentFormats").and_then(|v| v.as_array()) {
                for f in arr {
                    dyn_color_fmts.push(vk::Format::from_raw(f.as_i64().unwrap_or(0) as i32));
                }
            }
            let view_mask = opt_u32(rend, "viewMask").unwrap_or(0);
            let depth_fmt =
                vk::Format::from_raw(opt_i32(rend, "depthAttachmentFormat").unwrap_or(0));
            let stencil_fmt =
                vk::Format::from_raw(opt_i32(rend, "stencilAttachmentFormat").unwrap_or(0));
            dyn_rendering_ci = Some(
                vk::PipelineRenderingCreateInfo::default()
                    .view_mask(view_mask)
                    .color_attachment_formats(&dyn_color_fmts)
                    .depth_attachment_format(depth_fmt)
                    .stencil_attachment_format(stencil_fmt),
            );
        }

        let mut ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stage_cis)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .rasterization_state(&rasterization)
            .dynamic_state(&dynamic_state)
            .layout(layout)
            .render_pass(render_pass)
            .subpass(subpass);
        if !rasterizer_discard || field(msg, "viewportState").is_some() {
            ci = ci.viewport_state(&viewport_state);
        }
        if !rasterizer_discard || ms.is_some() {
            ci = ci.multisample_state(&multisample);
        }
        if !rasterizer_discard || ds.is_some() {
            ci = ci.depth_stencil_state(&depth_stencil);
        }
        if !rasterizer_discard || cb.is_some() {
            ci = ci.color_blend_state(&color_blend);
        }
        if let Some(ref mut drc) = dyn_rendering_ci {
            ci = ci.push_next(drc);
        }

        let pipes = unsafe {
            self.dev
                .device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None)
        }
        .map_err(|(_, e)| format_err!("vkCreateGraphicsPipelines({id}): {e}"))?;
        self.pipelines.insert(
            id,
            VkPipelineObj {
                pipeline: pipes[0],
                bind_point: vk::PipelineBindPoint::GRAPHICS,
            },
        );
        self.stats.pipelines.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn alloc_descriptor_pool(&mut self) -> Result<vk::DescriptorPool> {
        let sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: 1024,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 2048,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 2048,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 512,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                descriptor_count: 512,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                descriptor_count: 512,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 2048,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 2048,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
                descriptor_count: 1024,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
                descriptor_count: 1024,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::INPUT_ATTACHMENT,
                descriptor_count: 256,
            },
        ];
        let ci = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .max_sets(1024)
            .pool_sizes(&sizes);
        let pool = unsafe { self.dev.device.create_descriptor_pool(&ci, None) }
            .map_err(|e| format_err!("vkCreateDescriptorPool: {e}"))?;
        self.descriptor_pools.push(pool);
        Ok(pool)
    }

    fn op_allocate_descriptor_sets(&mut self, msg: &Value) -> Result<()> {
        self.check_object_cap()?;
        let sets = msg
            .get("sets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format_err!("missing sets array"))?;
        if self.descriptor_pools.is_empty() {
            self.alloc_descriptor_pool()?;
        }
        for s in sets {
            let id = req_u32(s, "id")?;
            let layout_id = req_u32(s, "layout")?;
            let layout = self
                .set_layouts
                .get(&layout_id)
                .ok_or_else(|| format_err!("unknown descriptorSetLayout {layout_id}"))?
                .layout;
            let mut used_pool = *self.descriptor_pools.last().unwrap();
            let layouts = [layout];
            let alloc_ci = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(used_pool)
                .set_layouts(&layouts);
            let allocated = match unsafe { self.dev.device.allocate_descriptor_sets(&alloc_ci) } {
                Ok(v) => v[0],
                Err(_) => {
                    let new_pool = self.alloc_descriptor_pool()?;
                    used_pool = new_pool;
                    let retry = vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(new_pool)
                        .set_layouts(&layouts);
                    unsafe { self.dev.device.allocate_descriptor_sets(&retry) }
                        .map_err(|e| format_err!("vkAllocateDescriptorSets({id}): {e}"))?[0]
                }
            };
            self.descriptor_sets
                .insert(id, (allocated, used_pool, layout_id));
        }
        Ok(())
    }

    fn op_update_descriptor_sets(&mut self, msg: &Value) -> Result<()> {
        struct WriteHolder {
            dst_set: vk::DescriptorSet,
            dst_binding: u32,
            dst_array_element: u32,
            dtype: vk::DescriptorType,
            buffers: Vec<vk::DescriptorBufferInfo>,
            images: Vec<vk::DescriptorImageInfo>,
            texel_views: Vec<vk::BufferView>,
        }
        let mut holders = Vec::new();
        if let Some(writes) = field(msg, "descriptorWrites").and_then(|v| v.as_array()) {
            for w in writes {
                let dst_id = req_u32(w, "dstSet")?;
                let &(dst_set, _, _layout_id) = self
                    .descriptor_sets
                    .get(&dst_id)
                    .ok_or_else(|| format_err!("unknown descriptorSet {dst_id}"))?;
                let dst_binding = opt_u32(w, "dstBinding").unwrap_or(0);
                let dst_array_element = opt_u32(w, "dstArrayElement").unwrap_or(0);
                let dtype = vk::DescriptorType::from_raw(opt_i32(w, "descriptorType").unwrap_or(0));

                let mut buffers = Vec::new();
                if let Some(arr) = field(w, "bufferInfo").and_then(|v| v.as_array()) {
                    for bi in arr {
                        let bid = opt_u32(bi, "buffer").unwrap_or(0);
                        let buffer = if bid == 0 {
                            vk::Buffer::null()
                        } else {
                            self.get_buffer(bid)?.buffer
                        };
                        let offset = opt_u64(bi, "offset").unwrap_or(0);
                        let range_raw = bi.get("range").and_then(|v| v.as_i64()).unwrap_or(-1);
                        let range = if range_raw < 0 {
                            vk::WHOLE_SIZE
                        } else {
                            range_raw as u64
                        };
                        buffers.push(vk::DescriptorBufferInfo {
                            buffer,
                            offset,
                            range,
                        });
                    }
                }
                let mut images = Vec::new();
                if let Some(arr) = field(w, "imageInfo").and_then(|v| v.as_array()) {
                    for ii in arr {
                        let sid = opt_u32(ii, "sampler").unwrap_or(0);
                        let vid = opt_u32(ii, "imageView").unwrap_or(0);
                        let sampler = if sid == 0 {
                            vk::Sampler::null()
                        } else {
                            *self
                                .samplers
                                .get(&sid)
                                .ok_or_else(|| format_err!("unknown sampler {sid}"))?
                        };
                        let image_view = if vid == 0 {
                            vk::ImageView::null()
                        } else {
                            self.image_views
                                .get(&vid)
                                .ok_or_else(|| format_err!("unknown imageView {vid}"))?
                                .view
                        };
                        let image_layout =
                            self.sanitize_layout(opt_i32(ii, "imageLayout").unwrap_or(5));
                        images.push(vk::DescriptorImageInfo {
                            sampler,
                            image_view,
                            image_layout,
                        });
                    }
                }
                let mut texel_views = Vec::new();
                if let Some(arr) = field(w, "texelBufferView").and_then(|v| v.as_array()) {
                    for tv in arr {
                        let tvid = tv.as_u64().unwrap_or(0) as u32;
                        let view = if tvid == 0 {
                            vk::BufferView::null()
                        } else {
                            *self
                                .buffer_views
                                .get(&tvid)
                                .ok_or_else(|| format_err!("unknown bufferView {tvid}"))?
                        };
                        texel_views.push(view);
                    }
                }

                // Split writes around null handles (kwvk allows `0` to mean "unwritten", which
                // native Vulkan forbids without VK_EXT_robustness2 nullDescriptor).
                if !buffers.is_empty() {
                    let mut start = 0usize;
                    while start < buffers.len() {
                        if buffers[start].buffer == vk::Buffer::null() {
                            start += 1;
                            continue;
                        }
                        let mut end = start + 1;
                        while end < buffers.len() && buffers[end].buffer != vk::Buffer::null() {
                            end += 1;
                        }
                        holders.push(WriteHolder {
                            dst_set,
                            dst_binding,
                            dst_array_element: dst_array_element + start as u32,
                            dtype,
                            buffers: buffers[start..end].to_vec(),
                            images: Vec::new(),
                            texel_views: Vec::new(),
                        });
                        start = end;
                    }
                } else if !images.is_empty() {
                    let valid_image = |ii: &vk::DescriptorImageInfo| match dtype {
                        vk::DescriptorType::SAMPLER => ii.sampler != vk::Sampler::null(),
                        vk::DescriptorType::SAMPLED_IMAGE
                        | vk::DescriptorType::STORAGE_IMAGE
                        | vk::DescriptorType::INPUT_ATTACHMENT
                        | vk::DescriptorType::COMBINED_IMAGE_SAMPLER => {
                            ii.image_view != vk::ImageView::null()
                        }
                        _ => true,
                    };
                    let mut start = 0usize;
                    while start < images.len() {
                        if !valid_image(&images[start]) {
                            start += 1;
                            continue;
                        }
                        let mut end = start + 1;
                        while end < images.len() && valid_image(&images[end]) {
                            end += 1;
                        }
                        holders.push(WriteHolder {
                            dst_set,
                            dst_binding,
                            dst_array_element: dst_array_element + start as u32,
                            dtype,
                            buffers: Vec::new(),
                            images: images[start..end].to_vec(),
                            texel_views: Vec::new(),
                        });
                        start = end;
                    }
                } else if !texel_views.is_empty() {
                    let mut start = 0usize;
                    while start < texel_views.len() {
                        if texel_views[start] == vk::BufferView::null() {
                            start += 1;
                            continue;
                        }
                        let mut end = start + 1;
                        while end < texel_views.len() && texel_views[end] != vk::BufferView::null()
                        {
                            end += 1;
                        }
                        holders.push(WriteHolder {
                            dst_set,
                            dst_binding,
                            dst_array_element: dst_array_element + start as u32,
                            dtype,
                            buffers: Vec::new(),
                            images: Vec::new(),
                            texel_views: texel_views[start..end].to_vec(),
                        });
                        start = end;
                    }
                }
            }
        }

        let mut copies = Vec::new();
        if let Some(arr) = field(msg, "descriptorCopies").and_then(|v| v.as_array()) {
            for c in arr {
                let src_id = req_u32(c, "srcSet")?;
                let dst_id = req_u32(c, "dstSet")?;
                let &(src_set, _, _) = self
                    .descriptor_sets
                    .get(&src_id)
                    .ok_or_else(|| format_err!("unknown srcSet {src_id}"))?;
                let &(dst_set, _, _) = self
                    .descriptor_sets
                    .get(&dst_id)
                    .ok_or_else(|| format_err!("unknown dstSet {dst_id}"))?;
                copies.push(
                    vk::CopyDescriptorSet::default()
                        .src_set(src_set)
                        .src_binding(opt_u32(c, "srcBinding").unwrap_or(0))
                        .src_array_element(opt_u32(c, "srcArrayElement").unwrap_or(0))
                        .dst_set(dst_set)
                        .dst_binding(opt_u32(c, "dstBinding").unwrap_or(0))
                        .dst_array_element(opt_u32(c, "dstArrayElement").unwrap_or(0))
                        .descriptor_count(opt_u32(c, "descriptorCount").unwrap_or(1)),
                );
            }
        }

        let vk_writes: Vec<vk::WriteDescriptorSet<'_>> = holders
            .iter()
            .filter(|h| !h.buffers.is_empty() || !h.images.is_empty() || !h.texel_views.is_empty())
            .map(|h| {
                let mut w = vk::WriteDescriptorSet::default()
                    .dst_set(h.dst_set)
                    .dst_binding(h.dst_binding)
                    .dst_array_element(h.dst_array_element)
                    .descriptor_type(h.dtype);
                if !h.buffers.is_empty() {
                    w = w.buffer_info(&h.buffers);
                } else if !h.images.is_empty() {
                    w = w.image_info(&h.images);
                } else if !h.texel_views.is_empty() {
                    w = w.texel_buffer_view(&h.texel_views);
                }
                w
            })
            .collect();

        if !vk_writes.is_empty() || !copies.is_empty() {
            unsafe {
                self.dev.device.update_descriptor_sets(&vk_writes, &copies);
            }
        }
        Ok(())
    }

    fn op_create_query_pool(&mut self, msg: &Value) -> Result<()> {
        self.check_object_cap()?;
        let id = req_u32(msg, "id")?;
        let query_type = vk::QueryType::from_raw(opt_i32(msg, "queryType").unwrap_or(0));
        let query_count = opt_u32(msg, "queryCount").unwrap_or(1).clamp(1, 4096);
        let ci = vk::QueryPoolCreateInfo::default()
            .query_type(query_type)
            .query_count(query_count);
        let pool = unsafe { self.dev.device.create_query_pool(&ci, None) }
            .map_err(|e| format_err!("vkCreateQueryPool({id}): {e}"))?;
        self.query_pools.insert(
            id,
            VkQueryPoolObj {
                pool,
                query_type,
                query_count,
            },
        );
        Ok(())
    }

    fn op_reset_query_pool(&mut self, msg: &Value) -> Result<()> {
        let qp_id = req_u32(msg, "queryPool")?;
        let qp = self
            .query_pools
            .get(&qp_id)
            .ok_or_else(|| format_err!("unknown queryPool {qp_id}"))?;
        let first = opt_u32(msg, "firstQuery").unwrap_or(0);
        let count = opt_u32(msg, "queryCount")
            .unwrap_or(qp.query_count)
            .min(qp.query_count.saturating_sub(first));
        if count == 0 {
            return Ok(());
        }
        let pool = qp.pool;
        if self.dev.caps.host_query_reset {
            unsafe { self.dev.device.reset_query_pool(pool, first, count) };
            Ok(())
        } else {
            self.dev.run_oneshot(|device, cmd, _| {
                unsafe { device.cmd_reset_query_pool(cmd, pool, first, count) };
                Ok(())
            })
        }
    }

    fn op_get_query_pool_results(&mut self, msg: &Value) -> Result<(Value, Vec<u8>)> {
        let _ = self.op_sync();
        let qp_id = req_u32(msg, "queryPool")?;
        let qp = self
            .query_pools
            .get(&qp_id)
            .ok_or_else(|| format_err!("unknown queryPool {qp_id}"))?;
        let first = opt_u32(msg, "firstQuery").unwrap_or(0);
        let count = opt_u32(msg, "queryCount")
            .unwrap_or(1)
            .min(qp.query_count.saturating_sub(first));
        let mut raw = vec![0u64; (count as usize) * 2];
        if count > 0 {
            // Queue is already synchronized; omit `WAIT` so unwritten queries return `available=0`
            // immediately instead of hanging forever.
            let _ = unsafe {
                self.dev.device.get_query_pool_results(
                    qp.pool,
                    first,
                    &mut raw,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
                )
            };
        }
        let mut avail = Vec::with_capacity(count as usize);
        let mut bin = Vec::with_capacity((count as usize) * 8);
        let period = self.dev.props.limits.timestamp_period as f64;
        for i in 0..count as usize {
            let is_avail = raw[i * 2 + 1] != 0;
            let mut val = if is_avail { raw[i * 2] } else { 0 };
            if is_avail && qp.query_type == vk::QueryType::TIMESTAMP && period > 0.0 {
                val = ((val as f64) * period) as u64;
            }
            avail.push(if is_avail { 1 } else { 0 });
            bin.extend_from_slice(&val.to_le_bytes());
        }
        Ok((json!({ "available": avail }), bin))
    }

    fn op_queue_submit(&mut self, msg: &Value) -> Result<()> {
        let cmds = msg
            .get("cmds")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format_err!("vkQueueSubmit missing cmds array"))?;
        self.stats.submits.fetch_add(1, Ordering::Relaxed);
        if cmds.is_empty() {
            return Ok(());
        }

        let dev = self.dev.clone();
        let exec = dev.exec.lock().unwrap();
        let cmd = exec.cmd_buf;
        let fence = exec.fence;
        let queue = exec.queue;

        unsafe {
            dev.device
                .reset_fences(&[fence])
                .map_err(|e| format_err!("vkResetFences: {e}"))?;
            dev.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format_err!("vkResetCommandBuffer: {e}"))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            dev.device
                .begin_command_buffer(cmd, &begin)
                .map_err(|e| format_err!("vkBeginCommandBuffer: {e}"))?;
        }

        self.active_render_pass = None;
        let mut rec_err: Option<wasmtime::Error> = None;
        for entry in cmds {
            if let Err(e) = self.record_cmd(&dev.device, cmd, entry) {
                rec_err = Some(e);
                break;
            }
        }
        self.active_render_pass = None;

        unsafe {
            let end_res = dev.device.end_command_buffer(cmd);
            if let Some(e) = rec_err {
                return Err(e);
            }
            end_res.map_err(|e| format_err!("vkEndCommandBuffer: {e}"))?;
            let cbs = [cmd];
            let submits = [vk::SubmitInfo::default().command_buffers(&cbs)];
            dev.device
                .queue_submit(queue, &submits, fence)
                .map_err(|e| format_err!("vkQueueSubmit: {e}"))?;
            dev.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format_err!("vkWaitForFences: {e}"))?;
        }
        drop(exec);
        Ok(())
    }

    fn transition_image(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        image_id: u32,
        new_layout: vk::ImageLayout,
    ) -> Result<()> {
        let mips = self.get_image(image_id)?.mip_levels;
        self.transition_image_mips(device, cmd, image_id, 0, mips, false, new_layout)
    }

    #[allow(clippy::too_many_arguments)]
    fn transition_image_mips(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        image_id: u32,
        base_mip: u32,
        level_count: u32,
        discard_old: bool,
        new_layout: vk::ImageLayout,
    ) -> Result<()> {
        if new_layout == vk::ImageLayout::UNDEFINED || new_layout == vk::ImageLayout::PREINITIALIZED
        {
            return Ok(());
        }
        let img = self
            .images
            .get_mut(&image_id)
            .ok_or_else(|| format_err!("unknown image {image_id}"))?;
        let base = base_mip.min(img.mip_levels.saturating_sub(1));
        let count = if level_count == vk::REMAINING_MIP_LEVELS {
            img.mip_levels.saturating_sub(base)
        } else {
            level_count.min(img.mip_levels.saturating_sub(base))
        };
        if count == 0 {
            return Ok(());
        }
        let start = base as usize;
        let end = (base + count) as usize;
        let mut barriers: Vec<vk::ImageMemoryBarrier<'static>> = Vec::new();
        if discard_old && start == 0 && end == img.mip_layouts.len() {
            barriers.push(
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(new_layout)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(img.image)
                    .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: img.aspect,
                        base_mip_level: 0,
                        level_count: img.mip_levels,
                        base_array_layer: 0,
                        layer_count: img.array_layers,
                    }),
            );
            for slot in &mut img.mip_layouts {
                *slot = new_layout;
            }
        } else {
            let mut m = start;
            while m < end {
                let old = img.mip_layouts[m];
                if old == new_layout {
                    m += 1;
                    continue;
                }
                let mut run_end = m + 1;
                while run_end < end && img.mip_layouts[run_end] == old {
                    run_end += 1;
                }
                barriers.push(
                    vk::ImageMemoryBarrier::default()
                        .old_layout(old)
                        .new_layout(new_layout)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(img.image)
                        .src_access_mask(
                            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                        )
                        .dst_access_mask(
                            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                        )
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: img.aspect,
                            base_mip_level: m as u32,
                            level_count: (run_end - m) as u32,
                            base_array_layer: 0,
                            layer_count: img.array_layers,
                        }),
                );
                for slot in &mut img.mip_layouts[m..run_end] {
                    *slot = new_layout;
                }
                m = run_end;
            }
        }
        if !barriers.is_empty() {
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &barriers,
                );
            }
        }
        Ok(())
    }

    fn record_cmd(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        c: &Value,
    ) -> Result<()> {
        let name = c.get("c").and_then(|v| v.as_str()).unwrap_or("");
        match name {
            "vkCmdBeginRenderPass" | "vkCmdBeginRenderPass2" => {
                let rp_id = req_u32(c, "renderPass")?;
                let fb_id = req_u32(c, "framebuffer")?;
                let (rp_handle, rp_layouts, rp_formats) = {
                    let rp = self
                        .render_passes
                        .get(&rp_id)
                        .ok_or_else(|| format_err!("unknown renderPass {rp_id}"))?;
                    (
                        rp.render_pass,
                        rp.attachment_layouts.clone(),
                        rp.attachment_formats.clone(),
                    )
                };
                let (fb_handle, fb_w, fb_h, fb_atts) = {
                    let fb = self
                        .framebuffers
                        .get(&fb_id)
                        .ok_or_else(|| format_err!("unknown framebuffer {fb_id}"))?;
                    (fb.framebuffer, fb.width, fb.height, fb.attachments.clone())
                };
                for (&(img_id, base_mip, level_count), &(init_layout, _)) in
                    fb_atts.iter().zip(rp_layouts.iter())
                {
                    if init_layout != vk::ImageLayout::UNDEFINED {
                        self.transition_image_mips(
                            device,
                            cmd,
                            img_id,
                            base_mip,
                            level_count,
                            false,
                            init_layout,
                        )?;
                    }
                }
                let render_area = c.get("renderArea").map(parse_rect2d).unwrap_or(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: fb_w,
                        height: fb_h,
                    },
                });
                let clears: Vec<vk::ClearValue> = field(c, "clearValues")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .enumerate()
                            .map(|(i, cv)| {
                                let fmt =
                                    rp_formats.get(i).copied().unwrap_or(vk::Format::UNDEFINED);
                                parse_clear_value_for_format(cv, fmt)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let begin_info = vk::RenderPassBeginInfo::default()
                    .render_pass(rp_handle)
                    .framebuffer(fb_handle)
                    .render_area(render_area)
                    .clear_values(&clears);
                let contents = vk::SubpassContents::from_raw(opt_i32(c, "contents").unwrap_or(0));
                unsafe { device.cmd_begin_render_pass(cmd, &begin_info, contents) };
                self.active_render_pass = Some((rp_id, fb_id));
            }
            "vkCmdNextSubpass" | "vkCmdNextSubpass2" => {
                let contents = vk::SubpassContents::from_raw(opt_i32(c, "contents").unwrap_or(0));
                unsafe { device.cmd_next_subpass(cmd, contents) };
            }
            "vkCmdEndRenderPass" | "vkCmdEndRenderPass2" => {
                unsafe { device.cmd_end_render_pass(cmd) };
                if let Some((rp_id, fb_id)) = self.active_render_pass.take()
                    && let (Some(rp), Some(fb)) = (
                        self.render_passes.get(&rp_id),
                        self.framebuffers.get(&fb_id),
                    )
                {
                    let updates: Vec<(u32, u32, u32, vk::ImageLayout)> = fb
                        .attachments
                        .iter()
                        .zip(rp.attachment_layouts.iter())
                        .map(|(&(img_id, base_mip, level_count), &(_, final_layout))| {
                            (img_id, base_mip, level_count, final_layout)
                        })
                        .collect();
                    for (img_id, base_mip, level_count, final_layout) in updates {
                        if let Some(img) = self.images.get_mut(&img_id) {
                            let start = base_mip as usize;
                            let end = (base_mip + level_count).min(img.mip_levels) as usize;
                            for slot in &mut img.mip_layouts[start..end] {
                                *slot = final_layout;
                            }
                        }
                    }
                }
            }
            "vkCmdBeginRendering" => {
                if !self.dev.info.dynamic_rendering {
                    bail!("host Vulkan driver lacks dynamicRendering");
                }
                let area = c.get("renderArea").map(parse_rect2d).unwrap_or_default();
                let layer_count = opt_u32(c, "layerCount").unwrap_or(1).max(1);
                let view_mask = opt_u32(c, "viewMask").unwrap_or(0);
                let mut color_atts = Vec::new();
                if let Some(arr) = field(c, "colorAttachments").and_then(|v| v.as_array()) {
                    for a in arr {
                        let att_layout = self.sanitize_layout(
                            opt_i32(a, "imageLayout")
                                .unwrap_or(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL.as_raw()),
                        );
                        let res_layout = self.sanitize_layout(
                            opt_i32(a, "resolveImageLayout")
                                .unwrap_or(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL.as_raw()),
                        );
                        let vid = opt_u32(a, "imageView").unwrap_or(0);
                        if vid != 0
                            && let Some(iv) = self.image_views.get(&vid)
                        {
                            let (img_id, bm, lc) = (iv.image_id, iv.base_mip, iv.level_count);
                            self.transition_image_mips(
                                device, cmd, img_id, bm, lc, false, att_layout,
                            )?;
                        }
                        let rvid = opt_u32(a, "resolveImageView").unwrap_or(0);
                        if rvid != 0
                            && let Some(iv) = self.image_views.get(&rvid)
                        {
                            let (img_id, bm, lc) = (iv.image_id, iv.base_mip, iv.level_count);
                            self.transition_image_mips(
                                device, cmd, img_id, bm, lc, false, res_layout,
                            )?;
                        }
                        color_atts.push(self.parse_rendering_attachment(a, false)?);
                    }
                }
                let mut depth_img_id = 0u32;
                let depth_att = if let Some(a) = field(c, "depthAttachment")
                    .filter(|v| opt_u32(v, "imageView").unwrap_or(0) != 0)
                {
                    let att_layout = self.sanitize_layout(
                        opt_i32(a, "imageLayout")
                            .unwrap_or(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL.as_raw()),
                    );
                    let res_layout = self.sanitize_layout(
                        opt_i32(a, "resolveImageLayout")
                            .unwrap_or(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL.as_raw()),
                    );
                    let vid = opt_u32(a, "imageView").unwrap_or(0);
                    if let Some(iv) = self.image_views.get(&vid) {
                        depth_img_id = iv.image_id;
                        let (img_id, bm, lc) = (iv.image_id, iv.base_mip, iv.level_count);
                        self.transition_image_mips(device, cmd, img_id, bm, lc, false, att_layout)?;
                    }
                    let rvid = opt_u32(a, "resolveImageView").unwrap_or(0);
                    if rvid != 0
                        && let Some(iv) = self.image_views.get(&rvid)
                    {
                        let (img_id, bm, lc) = (iv.image_id, iv.base_mip, iv.level_count);
                        self.transition_image_mips(device, cmd, img_id, bm, lc, false, res_layout)?;
                    }
                    Some(self.parse_rendering_attachment(a, true)?)
                } else {
                    None
                };
                let stencil_att = if let Some(a) = field(c, "stencilAttachment")
                    .filter(|v| opt_u32(v, "imageView").unwrap_or(0) != 0)
                {
                    let att_layout = self.sanitize_layout(
                        opt_i32(a, "imageLayout")
                            .unwrap_or(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL.as_raw()),
                    );
                    let vid = opt_u32(a, "imageView").unwrap_or(0);
                    if let Some(iv) = self.image_views.get(&vid)
                        && iv.image_id != depth_img_id
                    {
                        let (img_id, bm, lc) = (iv.image_id, iv.base_mip, iv.level_count);
                        self.transition_image_mips(device, cmd, img_id, bm, lc, false, att_layout)?;
                    }
                    Some(self.parse_rendering_attachment(a, true)?)
                } else {
                    None
                };
                let mut ri = vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(layer_count)
                    .view_mask(view_mask)
                    .color_attachments(&color_atts);
                if let Some(ref d) = depth_att {
                    ri = ri.depth_attachment(d);
                }
                if let Some(ref s) = stencil_att {
                    ri = ri.stencil_attachment(s);
                }
                unsafe { self.dev.cmd_begin_rendering(cmd, &ri) };
            }
            "vkCmdEndRendering" => {
                unsafe { self.dev.cmd_end_rendering(cmd) };
            }
            "vkCmdBindPipeline" => {
                let pid = req_u32(c, "pipeline")?;
                let pipe = self
                    .pipelines
                    .get(&pid)
                    .ok_or_else(|| format_err!("unknown pipeline {pid}"))?;
                let bp = opt_i32(c, "pipelineBindPoint")
                    .map(vk::PipelineBindPoint::from_raw)
                    .unwrap_or(pipe.bind_point);
                unsafe { device.cmd_bind_pipeline(cmd, bp, pipe.pipeline) };
            }
            "vkCmdBindDescriptorSets" => {
                let bp =
                    vk::PipelineBindPoint::from_raw(opt_i32(c, "pipelineBindPoint").unwrap_or(0));
                let layout_id = req_u32(c, "layout")?;
                let layout = *self
                    .pipeline_layouts
                    .get(&layout_id)
                    .ok_or_else(|| format_err!("unknown pipelineLayout {layout_id}"))?;
                let first_set = opt_u32(c, "firstSet").unwrap_or(0);
                let mut sets = Vec::new();
                if let Some(arr) = field(c, "descriptorSets").and_then(|v| v.as_array()) {
                    for v in arr {
                        let sid = v.as_u64().unwrap_or(0) as u32;
                        let &(ds, _, _) = self
                            .descriptor_sets
                            .get(&sid)
                            .ok_or_else(|| format_err!("unknown descriptorSet {sid}"))?;
                        sets.push(ds);
                    }
                }
                let dyn_offs: Vec<u32> = field(c, "dynamicOffsets")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_u64().map(|u| u as u32))
                            .collect()
                    })
                    .unwrap_or_default();
                if !sets.is_empty() {
                    unsafe {
                        device
                            .cmd_bind_descriptor_sets(cmd, bp, layout, first_set, &sets, &dyn_offs);
                    }
                }
            }
            "vkCmdBindVertexBuffers" => {
                let first = opt_u32(c, "firstBinding").unwrap_or(0);
                let mut bufs = Vec::new();
                if let Some(arr) = field(c, "buffers").and_then(|v| v.as_array()) {
                    for v in arr {
                        let bid = v.as_u64().unwrap_or(0) as u32;
                        bufs.push(self.get_buffer(bid)?.buffer);
                    }
                }
                let mut offs: Vec<u64> = field(c, "offsets")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
                    .unwrap_or_default();
                offs.resize(bufs.len(), 0);
                if !bufs.is_empty() {
                    unsafe { device.cmd_bind_vertex_buffers(cmd, first, &bufs, &offs) };
                }
            }
            "vkCmdBindVertexBuffers2" => {
                let first = opt_u32(c, "firstBinding").unwrap_or(0);
                let mut bufs = Vec::new();
                if let Some(arr) = field(c, "buffers").and_then(|v| v.as_array()) {
                    for v in arr {
                        let bid = v.as_u64().unwrap_or(0) as u32;
                        bufs.push(self.get_buffer(bid)?.buffer);
                    }
                }
                let mut offs: Vec<u64> = field(c, "offsets")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
                    .unwrap_or_default();
                offs.resize(bufs.len(), 0);
                let sizes: Option<Vec<u64>> = field(c, "sizes")
                    .and_then(|v| v.as_array())
                    .filter(|a| !a.is_empty())
                    .map(|a| {
                        let mut v: Vec<u64> = a
                            .iter()
                            .map(|x| match x.as_i64() {
                                Some(i) if i < 0 => vk::WHOLE_SIZE,
                                Some(i) => i as u64,
                                None => x.as_u64().unwrap_or(vk::WHOLE_SIZE),
                            })
                            .collect();
                        v.resize(bufs.len(), vk::WHOLE_SIZE);
                        v
                    });
                let strides: Option<Vec<u64>> = field(c, "strides")
                    .and_then(|v| v.as_array())
                    .filter(|a| !a.is_empty())
                    .map(|a| {
                        let mut v: Vec<u64> = a.iter().map(|x| x.as_u64().unwrap_or(0)).collect();
                        v.resize(bufs.len(), 0);
                        v
                    });
                if !bufs.is_empty() {
                    unsafe {
                        self.dev.cmd_bind_vertex_buffers2(
                            cmd,
                            first,
                            &bufs,
                            &offs,
                            sizes.as_deref(),
                            strides.as_deref(),
                        );
                    }
                }
            }
            "vkCmdBindIndexBuffer" => {
                let bid = req_u32(c, "buffer")?;
                let buf = self.get_buffer(bid)?.buffer;
                let offset = opt_u64(c, "offset").unwrap_or(0);
                let idx_type = vk::IndexType::from_raw(opt_i32(c, "indexType").unwrap_or(0));
                unsafe { device.cmd_bind_index_buffer(cmd, buf, offset, idx_type) };
            }
            "vkCmdSetViewport" => {
                let first = opt_u32(c, "firstViewport").unwrap_or(0);
                let vps: Vec<vk::Viewport> = field(c, "viewports")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().map(parse_viewport).collect())
                    .unwrap_or_default();
                if !vps.is_empty() {
                    unsafe { device.cmd_set_viewport(cmd, first, &vps) };
                }
            }
            "vkCmdSetViewportWithCount" => {
                let vps: Vec<vk::Viewport> = field(c, "viewports")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().map(parse_viewport).collect())
                    .unwrap_or_default();
                if !vps.is_empty() {
                    unsafe { self.dev.cmd_set_viewport_with_count(cmd, &vps) };
                }
            }
            "vkCmdSetScissor" => {
                let first = opt_u32(c, "firstScissor").unwrap_or(0);
                let scs: Vec<vk::Rect2D> = field(c, "scissors")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().map(parse_rect2d).collect())
                    .unwrap_or_default();
                if !scs.is_empty() {
                    unsafe { device.cmd_set_scissor(cmd, first, &scs) };
                }
            }
            "vkCmdSetScissorWithCount" => {
                let scs: Vec<vk::Rect2D> = field(c, "scissors")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().map(parse_rect2d).collect())
                    .unwrap_or_default();
                if !scs.is_empty() {
                    unsafe { self.dev.cmd_set_scissor_with_count(cmd, &scs) };
                }
            }
            "vkCmdSetCullMode" => {
                let mode = vk::CullModeFlags::from_raw(opt_u32(c, "cullMode").unwrap_or(0));
                unsafe { self.dev.cmd_set_cull_mode(cmd, mode) };
            }
            "vkCmdSetFrontFace" => {
                let face = vk::FrontFace::from_raw(opt_i32(c, "frontFace").unwrap_or(0));
                unsafe { self.dev.cmd_set_front_face(cmd, face) };
            }
            "vkCmdSetPrimitiveTopology" => {
                let topo =
                    vk::PrimitiveTopology::from_raw(opt_i32(c, "primitiveTopology").unwrap_or(3));
                unsafe { self.dev.cmd_set_primitive_topology(cmd, topo) };
            }
            "vkCmdSetDepthTestEnable" => {
                unsafe {
                    self.dev
                        .cmd_set_depth_test_enable(cmd, opt_bool(c, "depthTestEnable"))
                };
            }
            "vkCmdSetDepthWriteEnable" => {
                unsafe {
                    self.dev
                        .cmd_set_depth_write_enable(cmd, opt_bool(c, "depthWriteEnable"))
                };
            }
            "vkCmdSetDepthCompareOp" => {
                let op = vk::CompareOp::from_raw(opt_i32(c, "depthCompareOp").unwrap_or(1));
                unsafe { self.dev.cmd_set_depth_compare_op(cmd, op) };
            }
            "vkCmdSetDepthBoundsTestEnable" => {
                unsafe {
                    self.dev
                        .cmd_set_depth_bounds_test_enable(cmd, opt_bool(c, "depthBoundsTestEnable"))
                };
            }
            "vkCmdSetDepthBounds" => {
                let min_b = opt_f32(c, "minDepthBounds").unwrap_or(0.0);
                let max_b = opt_f32(c, "maxDepthBounds").unwrap_or(1.0);
                unsafe { device.cmd_set_depth_bounds(cmd, min_b, max_b) };
            }
            "vkCmdSetStencilTestEnable" => {
                unsafe {
                    self.dev
                        .cmd_set_stencil_test_enable(cmd, opt_bool(c, "stencilTestEnable"))
                };
            }
            "vkCmdSetStencilOp" => {
                let face = vk::StencilFaceFlags::from_raw(opt_u32(c, "faceMask").unwrap_or(3));
                let fail = vk::StencilOp::from_raw(opt_i32(c, "failOp").unwrap_or(0));
                let pass = vk::StencilOp::from_raw(opt_i32(c, "passOp").unwrap_or(0));
                let depth_fail = vk::StencilOp::from_raw(opt_i32(c, "depthFailOp").unwrap_or(0));
                let cmp = vk::CompareOp::from_raw(opt_i32(c, "compareOp").unwrap_or(7));
                unsafe {
                    self.dev
                        .cmd_set_stencil_op(cmd, face, fail, pass, depth_fail, cmp)
                };
            }
            "vkCmdSetDepthBiasEnable" => {
                unsafe {
                    self.dev
                        .cmd_set_depth_bias_enable(cmd, opt_bool(c, "depthBiasEnable"))
                };
            }
            "vkCmdSetPrimitiveRestartEnable" => {
                unsafe {
                    self.dev.cmd_set_primitive_restart_enable(
                        cmd,
                        opt_bool(c, "primitiveRestartEnable"),
                    )
                };
            }
            "vkCmdSetLineWidth" => {
                let w = if self.dev.caps.wide_lines {
                    opt_f32(c, "lineWidth").unwrap_or(1.0).max(0.01)
                } else {
                    1.0
                };
                unsafe { device.cmd_set_line_width(cmd, w) };
            }
            "vkCmdSetDepthBias" => unsafe {
                device.cmd_set_depth_bias(
                    cmd,
                    opt_f32(c, "depthBiasConstantFactor").unwrap_or(0.0),
                    opt_f32(c, "depthBiasClamp").unwrap_or(0.0),
                    opt_f32(c, "depthBiasSlopeFactor").unwrap_or(0.0),
                );
            },
            "vkCmdSetBlendConstants" => {
                let arr = field(c, "blendConstants")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        [
                            a.first().and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                            a.get(1).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                            a.get(2).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                            a.get(3).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                        ]
                    })
                    .unwrap_or([0.0; 4]);
                unsafe { device.cmd_set_blend_constants(cmd, &arr) };
            }
            "vkCmdSetStencilReference" => {
                let mask = vk::StencilFaceFlags::from_raw(opt_u32(c, "faceMask").unwrap_or(3));
                let reference = opt_u32(c, "reference").unwrap_or(0);
                unsafe { device.cmd_set_stencil_reference(cmd, mask, reference) };
            }
            "vkCmdSetStencilCompareMask" => {
                let mask = vk::StencilFaceFlags::from_raw(opt_u32(c, "faceMask").unwrap_or(3));
                let cm = opt_u32(c, "compareMask").unwrap_or(0xff);
                unsafe { device.cmd_set_stencil_compare_mask(cmd, mask, cm) };
            }
            "vkCmdSetStencilWriteMask" => {
                let mask = vk::StencilFaceFlags::from_raw(opt_u32(c, "faceMask").unwrap_or(3));
                let wm = opt_u32(c, "writeMask").unwrap_or(0xff);
                unsafe { device.cmd_set_stencil_write_mask(cmd, mask, wm) };
            }
            "vkCmdPushConstants" => {
                let layout_id = req_u32(c, "layout")?;
                let layout = *self
                    .pipeline_layouts
                    .get(&layout_id)
                    .ok_or_else(|| format_err!("unknown pipelineLayout {layout_id}"))?;
                let stage_flags =
                    vk::ShaderStageFlags::from_raw(opt_u32(c, "stageFlags").unwrap_or(0));
                let offset = opt_u32(c, "offset").unwrap_or(0);
                let bytes: Vec<u8> = field(c, "values")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_u64().map(|u| u as u8))
                            .collect()
                    })
                    .unwrap_or_default();
                if !bytes.is_empty() {
                    unsafe { device.cmd_push_constants(cmd, layout, stage_flags, offset, &bytes) };
                }
            }
            "vkCmdDraw" => {
                self.stats.draws.fetch_add(1, Ordering::Relaxed);
                unsafe {
                    device.cmd_draw(
                        cmd,
                        opt_u32(c, "vertexCount").unwrap_or(0),
                        opt_u32(c, "instanceCount").unwrap_or(1),
                        opt_u32(c, "firstVertex").unwrap_or(0),
                        opt_u32(c, "firstInstance").unwrap_or(0),
                    );
                }
            }
            "vkCmdDrawIndexed" => {
                self.stats.draws.fetch_add(1, Ordering::Relaxed);
                unsafe {
                    device.cmd_draw_indexed(
                        cmd,
                        opt_u32(c, "indexCount").unwrap_or(0),
                        opt_u32(c, "instanceCount").unwrap_or(1),
                        opt_u32(c, "firstIndex").unwrap_or(0),
                        opt_i32(c, "vertexOffset").unwrap_or(0),
                        opt_u32(c, "firstInstance").unwrap_or(0),
                    );
                }
            }
            "vkCmdDrawIndirect" => {
                self.stats.draws.fetch_add(1, Ordering::Relaxed);
                let buf = self.get_buffer(req_u32(c, "buffer")?)?.buffer;
                unsafe {
                    device.cmd_draw_indirect(
                        cmd,
                        buf,
                        opt_u64(c, "offset").unwrap_or(0),
                        opt_u32(c, "drawCount").unwrap_or(1),
                        opt_u32(c, "stride").unwrap_or(16),
                    );
                }
            }
            "vkCmdDrawIndexedIndirect" => {
                self.stats.draws.fetch_add(1, Ordering::Relaxed);
                let buf = self.get_buffer(req_u32(c, "buffer")?)?.buffer;
                unsafe {
                    device.cmd_draw_indexed_indirect(
                        cmd,
                        buf,
                        opt_u64(c, "offset").unwrap_or(0),
                        opt_u32(c, "drawCount").unwrap_or(1),
                        opt_u32(c, "stride").unwrap_or(20),
                    );
                }
            }
            "vkCmdDispatch" => {
                self.stats.dispatches.fetch_add(1, Ordering::Relaxed);
                unsafe {
                    device.cmd_dispatch(
                        cmd,
                        opt_u32(c, "groupCountX").unwrap_or(1),
                        opt_u32(c, "groupCountY").unwrap_or(1),
                        opt_u32(c, "groupCountZ").unwrap_or(1),
                    );
                }
            }
            "vkCmdDispatchIndirect" => {
                self.stats.dispatches.fetch_add(1, Ordering::Relaxed);
                let buf = self.get_buffer(req_u32(c, "buffer")?)?.buffer;
                unsafe {
                    device.cmd_dispatch_indirect(cmd, buf, opt_u64(c, "offset").unwrap_or(0));
                }
            }
            "vkCmdCopyBuffer" => {
                let src = self.get_buffer(req_u32(c, "srcBuffer")?)?.buffer;
                let dst = self.get_buffer(req_u32(c, "dstBuffer")?)?.buffer;
                let regions: Vec<vk::BufferCopy> = field(c, "regions")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .map(|r| vk::BufferCopy {
                                src_offset: opt_u64(r, "srcOffset").unwrap_or(0),
                                dst_offset: opt_u64(r, "dstOffset").unwrap_or(0),
                                size: opt_u64(r, "size").unwrap_or(0),
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                if !regions.is_empty() {
                    unsafe { device.cmd_copy_buffer(cmd, src, dst, &regions) };
                }
            }
            "vkCmdFillBuffer" => {
                let dst = self.get_buffer(req_u32(c, "dstBuffer")?)?.buffer;
                let offset = opt_u64(c, "dstOffset").unwrap_or(0);
                let size_raw = c.get("size").and_then(|v| v.as_i64()).unwrap_or(-1);
                let size = if size_raw < 0 {
                    vk::WHOLE_SIZE
                } else {
                    size_raw as u64
                };
                let data = opt_u32(c, "data").unwrap_or(0);
                unsafe { device.cmd_fill_buffer(cmd, dst, offset, size, data) };
            }
            "vkCmdUpdateBuffer" => {
                let dst = self.get_buffer(req_u32(c, "dstBuffer")?)?.buffer;
                let offset = opt_u64(c, "dstOffset").unwrap_or(0);
                let data: Vec<u8> = field(c, "data")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_u64().map(|u| u as u8))
                            .collect()
                    })
                    .unwrap_or_default();
                let mut pos = 0usize;
                while pos < data.len() {
                    let chunk_len = (data.len() - pos).min(65_536) & !3;
                    if chunk_len == 0 {
                        break;
                    }
                    unsafe {
                        device.cmd_update_buffer(
                            cmd,
                            dst,
                            offset + pos as u64,
                            &data[pos..pos + chunk_len],
                        );
                    }
                    pos += chunk_len;
                }
            }
            "vkCmdCopyBufferToImage" => {
                let src = self.get_buffer(req_u32(c, "srcBuffer")?)?.buffer;
                let dst_id = req_u32(c, "dstImage")?;
                let regions: Vec<vk::BufferImageCopy> = field(c, "regions")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().map(parse_buffer_image_copy).collect())
                    .unwrap_or_default();
                for r in &regions {
                    self.transition_image_mips(
                        device,
                        cmd,
                        dst_id,
                        r.image_subresource.mip_level,
                        1,
                        false,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    )?;
                }
                let dst = self.get_image(dst_id)?.image;
                if !regions.is_empty() {
                    unsafe {
                        device.cmd_copy_buffer_to_image(
                            cmd,
                            src,
                            dst,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &regions,
                        );
                    }
                }
            }
            "vkCmdCopyImageToBuffer" => {
                let src_id = req_u32(c, "srcImage")?;
                let dst = self.get_buffer(req_u32(c, "dstBuffer")?)?.buffer;
                let regions: Vec<vk::BufferImageCopy> = field(c, "regions")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().map(parse_buffer_image_copy).collect())
                    .unwrap_or_default();
                for r in &regions {
                    self.transition_image_mips(
                        device,
                        cmd,
                        src_id,
                        r.image_subresource.mip_level,
                        1,
                        false,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    )?;
                }
                let src = self.get_image(src_id)?.image;
                if !regions.is_empty() {
                    unsafe {
                        device.cmd_copy_image_to_buffer(
                            cmd,
                            src,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            dst,
                            &regions,
                        );
                    }
                }
            }
            "vkCmdCopyImage" => {
                let src_id = req_u32(c, "srcImage")?;
                let dst_id = req_u32(c, "dstImage")?;
                let regions: Vec<vk::ImageCopy> = field(c, "regions")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().map(parse_image_copy).collect())
                    .unwrap_or_default();
                if !regions.is_empty() {
                    let overlap = src_id == dst_id
                        && regions
                            .iter()
                            .any(|r| r.src_subresource.mip_level == r.dst_subresource.mip_level);
                    let (src_layout, dst_layout) = if overlap {
                        for r in &regions {
                            self.transition_image_mips(
                                device,
                                cmd,
                                src_id,
                                r.src_subresource.mip_level,
                                1,
                                false,
                                vk::ImageLayout::GENERAL,
                            )?;
                            self.transition_image_mips(
                                device,
                                cmd,
                                dst_id,
                                r.dst_subresource.mip_level,
                                1,
                                false,
                                vk::ImageLayout::GENERAL,
                            )?;
                        }
                        (vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL)
                    } else {
                        for r in &regions {
                            self.transition_image_mips(
                                device,
                                cmd,
                                src_id,
                                r.src_subresource.mip_level,
                                1,
                                false,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            )?;
                            self.transition_image_mips(
                                device,
                                cmd,
                                dst_id,
                                r.dst_subresource.mip_level,
                                1,
                                false,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            )?;
                        }
                        (
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        )
                    };
                    let src = self.get_image(src_id)?.image;
                    let dst = self.get_image(dst_id)?.image;
                    unsafe {
                        device.cmd_copy_image(cmd, src, src_layout, dst, dst_layout, &regions);
                    }
                }
            }
            "vkCmdBlitImage" => {
                let src_id = req_u32(c, "srcImage")?;
                let dst_id = req_u32(c, "dstImage")?;
                let filter = vk::Filter::from_raw(opt_i32(c, "filter").unwrap_or(1));
                let regions: Vec<vk::ImageBlit> = field(c, "regions")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().map(parse_image_blit).collect())
                    .unwrap_or_default();
                if !regions.is_empty() {
                    let overlap = src_id == dst_id
                        && regions
                            .iter()
                            .any(|r| r.src_subresource.mip_level == r.dst_subresource.mip_level);
                    let (src_layout, dst_layout) = if overlap {
                        for r in &regions {
                            self.transition_image_mips(
                                device,
                                cmd,
                                src_id,
                                r.src_subresource.mip_level,
                                1,
                                false,
                                vk::ImageLayout::GENERAL,
                            )?;
                            self.transition_image_mips(
                                device,
                                cmd,
                                dst_id,
                                r.dst_subresource.mip_level,
                                1,
                                false,
                                vk::ImageLayout::GENERAL,
                            )?;
                        }
                        (vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL)
                    } else {
                        for r in &regions {
                            self.transition_image_mips(
                                device,
                                cmd,
                                src_id,
                                r.src_subresource.mip_level,
                                1,
                                false,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            )?;
                            self.transition_image_mips(
                                device,
                                cmd,
                                dst_id,
                                r.dst_subresource.mip_level,
                                1,
                                false,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            )?;
                        }
                        (
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        )
                    };
                    let src = self.get_image(src_id)?.image;
                    let dst = self.get_image(dst_id)?.image;
                    unsafe {
                        device.cmd_blit_image(
                            cmd, src, src_layout, dst, dst_layout, &regions, filter,
                        );
                    }
                }
            }
            "vkCmdResolveImage" => {
                let src_id = req_u32(c, "srcImage")?;
                let dst_id = req_u32(c, "dstImage")?;
                let regions: Vec<vk::ImageResolve> = field(c, "regions")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().map(parse_image_resolve).collect())
                    .unwrap_or_default();
                if !regions.is_empty() {
                    let overlap = src_id == dst_id
                        && regions
                            .iter()
                            .any(|r| r.src_subresource.mip_level == r.dst_subresource.mip_level);
                    let (src_layout, dst_layout) = if overlap {
                        self.transition_image(device, cmd, src_id, vk::ImageLayout::GENERAL)?;
                        (vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL)
                    } else {
                        for r in &regions {
                            self.transition_image_mips(
                                device,
                                cmd,
                                src_id,
                                r.src_subresource.mip_level,
                                1,
                                false,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            )?;
                            self.transition_image_mips(
                                device,
                                cmd,
                                dst_id,
                                r.dst_subresource.mip_level,
                                1,
                                false,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            )?;
                        }
                        (
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        )
                    };
                    let src = self.get_image(src_id)?.image;
                    let dst = self.get_image(dst_id)?.image;
                    unsafe {
                        device.cmd_resolve_image(cmd, src, src_layout, dst, dst_layout, &regions);
                    }
                }
            }
            "vkCmdClearColorImage" => {
                let img_id = req_u32(c, "image")?;
                let (vk_img, fmt, aspect, mips, layers) = {
                    let img = self.get_image(img_id)?;
                    (
                        img.image,
                        img.format,
                        img.aspect,
                        img.mip_levels,
                        img.array_layers,
                    )
                };
                let color = parse_clear_color_for_format(c.get("color"), fmt);
                let ranges: Vec<vk::ImageSubresourceRange> = field(c, "ranges")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .map(|r| parse_subresource_range(Some(r), aspect, mips, layers))
                            .collect()
                    })
                    .unwrap_or_default();
                for r in &ranges {
                    self.transition_image_mips(
                        device,
                        cmd,
                        img_id,
                        r.base_mip_level,
                        r.level_count,
                        false,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    )?;
                }
                if !ranges.is_empty() {
                    unsafe {
                        device.cmd_clear_color_image(
                            cmd,
                            vk_img,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &color,
                            &ranges,
                        );
                    }
                }
            }
            "vkCmdClearDepthStencilImage" => {
                let img_id = req_u32(c, "image")?;
                let (vk_img, aspect, mips, layers) = {
                    let img = self.get_image(img_id)?;
                    (img.image, img.aspect, img.mip_levels, img.array_layers)
                };
                let ds_obj = c.get("depthStencil");
                let ds_val = vk::ClearDepthStencilValue {
                    depth: ds_obj.and_then(|d| opt_f32(d, "depth")).unwrap_or(1.0),
                    stencil: ds_obj.and_then(|d| opt_u32(d, "stencil")).unwrap_or(0),
                };
                let ranges: Vec<vk::ImageSubresourceRange> = field(c, "ranges")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .map(|r| parse_subresource_range(Some(r), aspect, mips, layers))
                            .collect()
                    })
                    .unwrap_or_default();
                for r in &ranges {
                    self.transition_image_mips(
                        device,
                        cmd,
                        img_id,
                        r.base_mip_level,
                        r.level_count,
                        false,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    )?;
                }
                if !ranges.is_empty() {
                    unsafe {
                        device.cmd_clear_depth_stencil_image(
                            cmd,
                            vk_img,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &ds_val,
                            &ranges,
                        );
                    }
                }
            }
            "vkCmdClearAttachments" => {
                let rp_formats = self
                    .active_render_pass
                    .and_then(|(rp_id, _)| self.render_passes.get(&rp_id))
                    .map(|rp| rp.attachment_formats.clone())
                    .unwrap_or_default();
                let atts: Vec<vk::ClearAttachment> = field(c, "attachments")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .map(|a| {
                                let aspect_mask = vk::ImageAspectFlags::from_raw(
                                    opt_u32(a, "aspectMask").unwrap_or(1),
                                );
                                let color_attachment = opt_u32(a, "colorAttachment").unwrap_or(0);
                                let clear_value = if aspect_mask.intersects(
                                    vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                                ) && !aspect_mask
                                    .contains(vk::ImageAspectFlags::COLOR)
                                {
                                    a.get("clearValue")
                                        .map(|cv| {
                                            parse_clear_value_for_format(
                                                cv,
                                                vk::Format::D32_SFLOAT_S8_UINT,
                                            )
                                        })
                                        .unwrap_or_default()
                                } else {
                                    let fmt = rp_formats
                                        .get(color_attachment as usize)
                                        .copied()
                                        .unwrap_or(vk::Format::R8G8B8A8_UNORM);
                                    a.get("clearValue")
                                        .map(|cv| parse_clear_value_for_format(cv, fmt))
                                        .unwrap_or_default()
                                };
                                vk::ClearAttachment {
                                    aspect_mask,
                                    color_attachment,
                                    clear_value,
                                }
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let rects: Vec<vk::ClearRect> = field(c, "rects")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .map(|r| vk::ClearRect {
                                rect: r.get("rect").map(parse_rect2d).unwrap_or_default(),
                                base_array_layer: opt_u32(r, "baseArrayLayer").unwrap_or(0),
                                layer_count: opt_u32(r, "layerCount").unwrap_or(1).max(1),
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                if !atts.is_empty() && !rects.is_empty() {
                    unsafe { device.cmd_clear_attachments(cmd, &atts, &rects) };
                }
            }
            "vkCmdPipelineBarrier" | "vkCmdPipelineBarrier2" => {
                // Honor requested image layout transitions outside render passes using tracked
                // per-mip host layouts so sampled/storage/depth attachments match what shaders expect.
                if self.active_render_pass.is_none() {
                    let barriers_arr = field(c, "imageMemoryBarriers")
                        .and_then(|v| v.as_array())
                        .or_else(|| {
                            field(c, "dependencyInfo")
                                .and_then(|d| field(d, "imageMemoryBarriers"))
                                .and_then(|v| v.as_array())
                        });
                    if let Some(arr) = barriers_arr {
                        for b in arr {
                            let Some(img_id) = opt_u32(b, "image").filter(|&id| id != 0) else {
                                continue;
                            };
                            let Ok(img) = self.get_image(img_id) else {
                                continue;
                            };
                            let (aspect, mips, layers) =
                                (img.aspect, img.mip_levels, img.array_layers);
                            let raw_old = opt_i32(b, "oldLayout").unwrap_or(0);
                            let raw_new = opt_i32(b, "newLayout")
                                .unwrap_or(vk::ImageLayout::GENERAL.as_raw());
                            let new_layout = self.sanitize_layout(raw_new);
                            let range = parse_subresource_range(
                                b.get("subresourceRange"),
                                aspect,
                                mips,
                                layers,
                            );
                            self.transition_image_mips(
                                device,
                                cmd,
                                img_id,
                                range.base_mip_level,
                                range.level_count,
                                raw_old == vk::ImageLayout::UNDEFINED.as_raw(),
                                new_layout,
                            )?;
                        }
                    }
                }
                // Issue a conservative memory barrier so cross-pass GPU hazards stay ordered.
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
                let stages = if self.active_render_pass.is_some() {
                    vk::PipelineStageFlags::ALL_GRAPHICS
                } else {
                    vk::PipelineStageFlags::ALL_COMMANDS
                };
                unsafe {
                    device.cmd_pipeline_barrier(
                        cmd,
                        stages,
                        stages,
                        vk::DependencyFlags::empty(),
                        &barrier,
                        &[],
                        &[],
                    );
                }
            }
            "vkCmdResetQueryPool" => {
                let qp_id = req_u32(c, "queryPool")?;
                let qp = self
                    .query_pools
                    .get(&qp_id)
                    .ok_or_else(|| format_err!("unknown queryPool {qp_id}"))?;
                unsafe {
                    device.cmd_reset_query_pool(
                        cmd,
                        qp.pool,
                        opt_u32(c, "firstQuery").unwrap_or(0),
                        opt_u32(c, "queryCount").unwrap_or(qp.query_count),
                    );
                }
            }
            "vkCmdBeginQuery" => {
                let qp_id = req_u32(c, "queryPool")?;
                let qp = self
                    .query_pools
                    .get(&qp_id)
                    .ok_or_else(|| format_err!("unknown queryPool {qp_id}"))?;
                unsafe {
                    device.cmd_begin_query(
                        cmd,
                        qp.pool,
                        opt_u32(c, "query").unwrap_or(0),
                        vk::QueryControlFlags::from_raw(opt_u32(c, "flags").unwrap_or(0)),
                    );
                }
            }
            "vkCmdEndQuery" => {
                let qp_id = req_u32(c, "queryPool")?;
                let qp = self
                    .query_pools
                    .get(&qp_id)
                    .ok_or_else(|| format_err!("unknown queryPool {qp_id}"))?;
                unsafe {
                    device.cmd_end_query(cmd, qp.pool, opt_u32(c, "query").unwrap_or(0));
                }
            }
            "vkCmdWriteTimestamp" | "vkCmdWriteTimestamp2" => {
                let qp_id = req_u32(c, "queryPool")?;
                let qp = self
                    .query_pools
                    .get(&qp_id)
                    .ok_or_else(|| format_err!("unknown queryPool {qp_id}"))?;
                let stage = vk::PipelineStageFlags::from_raw(
                    opt_u32(c, "pipelineStage")
                        .unwrap_or(vk::PipelineStageFlags::ALL_COMMANDS.as_raw()),
                );
                unsafe {
                    device.cmd_write_timestamp(
                        cmd,
                        stage,
                        qp.pool,
                        opt_u32(c, "query").unwrap_or(0),
                    );
                }
            }
            "vkCmdCopyQueryPoolResults" => {
                let qp_id = req_u32(c, "queryPool")?;
                let qp = self
                    .query_pools
                    .get(&qp_id)
                    .ok_or_else(|| format_err!("unknown queryPool {qp_id}"))?;
                let dst = self.get_buffer(req_u32(c, "dstBuffer")?)?.buffer;
                unsafe {
                    device.cmd_copy_query_pool_results(
                        cmd,
                        qp.pool,
                        opt_u32(c, "firstQuery").unwrap_or(0),
                        opt_u32(c, "queryCount").unwrap_or(1),
                        dst,
                        opt_u64(c, "dstOffset").unwrap_or(0),
                        opt_u64(c, "stride").unwrap_or(8),
                        vk::QueryResultFlags::from_raw(opt_u32(c, "flags").unwrap_or(0)),
                    );
                }
            }
            "vkCmdSetEvent" | "vkCmdResetEvent" | "vkCmdWaitEvents" | "vkCmdSetEvent2"
            | "vkCmdResetEvent2" | "vkCmdWaitEvents2" => {}
            other => {
                bail!("unsupported Vulkan command {other:?}");
            }
        }
        Ok(())
    }

    fn op_present(&mut self, msg: &Value) -> Result<(Value, Vec<u8>)> {
        let img_id = req_u32(msg, "image")?;
        let readback = opt_u32(msg, "readback").unwrap_or(0) != 0;
        let (vk_img, width, height, format, prev_layout, aspect) = {
            let img = self.get_image(img_id)?;
            (
                img.image,
                img.extent.width,
                img.extent.height,
                img.format,
                img.mip_layouts
                    .first()
                    .copied()
                    .unwrap_or(vk::ImageLayout::UNDEFINED),
                img.aspect,
            )
        };
        let bpp = format_texel_bytes(format);
        let stride = width * bpp;
        let total = (stride as u64) * (height as u64);
        // When a Wayland/DRM compositor (`virtio-gpu`) owns the desktop scanout and the guest ICD
        // requests `readback=1` (wl_shm / XCB window compositing), return pixels directly to the
        // guest without overriding the compositor's full-screen scanout.
        let present_to_display = self.display.is_enabled()
            && bpp == 4
            && (!readback || !self.display.has_virtio_scanout());
        let need_pixels = readback || present_to_display;

        let pixels = if need_pixels && total > 0 {
            let dev = self.dev.clone();
            dev.run_oneshot(|device, cmd, exec| {
                let (staging, _) = dev.ensure_staging(exec, total)?;
                let to_src = [vk::ImageMemoryBarrier::default()
                    .old_layout(prev_layout)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(vk_img)
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })];
                let region = [vk::BufferImageCopy::default()
                    .buffer_offset(0)
                    .buffer_row_length(0)
                    .buffer_image_height(0)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })];
                unsafe {
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_src,
                    );
                    device.cmd_copy_image_to_buffer(
                        cmd,
                        vk_img,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        staging,
                        &region,
                    );
                }
                Ok(())
            })?;
            if let Some(img) = self.images.get_mut(&img_id)
                && let Some(slot) = img.mip_layouts.first_mut()
            {
                *slot = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
            }
            let mut buf = vec![0u8; total as usize];
            let exec = self.dev.exec.lock().unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(exec.staging_ptr, buf.as_mut_ptr(), total as usize);
            }
            buf
        } else {
            Vec::new()
        };

        self.stats.presents.fetch_add(1, Ordering::Relaxed);
        if present_to_display && !pixels.is_empty() {
            let fourcc = match format {
                vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => FOURCC_ABGR8888,
                _ => FOURCC_XRGB8888,
            };
            self.presented_any = true;
            if readback {
                self.display
                    .present_vulkan_frame(width, height, fourcc, pixels.clone());
            } else {
                self.display
                    .present_vulkan_frame(width, height, fourcc, pixels);
                return Ok((
                    json!({ "width": width, "height": height, "stride": stride }),
                    Vec::new(),
                ));
            }
        }

        let reply_bin = if readback { pixels } else { Vec::new() };
        Ok((
            json!({ "width": width, "height": height, "stride": stride }),
            reply_bin,
        ))
    }

    fn op_sync(&self) -> Result<()> {
        let exec = self.dev.exec.lock().unwrap();
        unsafe { self.dev.device.queue_wait_idle(exec.queue) }
            .map_err(|e| format_err!("vkQueueWaitIdle: {e}"))
    }

    fn op_destroy(&mut self, msg: &Value) {
        let Some(ids) = msg.get("ids").and_then(|v| v.as_array()) else {
            return;
        };
        let _ = self.op_sync();
        for v in ids {
            let Some(id) = v.as_u64().map(|u| u as u32) else {
                continue;
            };
            self.tombstones.remove(&id);
            unsafe {
                if let Some(p) = self.pipelines.remove(&id) {
                    self.dev.device.destroy_pipeline(p.pipeline, None);
                } else if let Some(fb) = self.framebuffers.remove(&id) {
                    self.dev.device.destroy_framebuffer(fb.framebuffer, None);
                } else if let Some(rp) = self.render_passes.remove(&id) {
                    self.dev.device.destroy_render_pass(rp.render_pass, None);
                } else if let Some(pl) = self.pipeline_layouts.remove(&id) {
                    self.dev.device.destroy_pipeline_layout(pl, None);
                } else if let Some(sl) = self.set_layouts.remove(&id) {
                    self.dev
                        .device
                        .destroy_descriptor_set_layout(sl.layout, None);
                } else if let Some(sm) = self.shaders.remove(&id) {
                    self.dev.device.destroy_shader_module(sm, None);
                } else if let Some(smp) = self.samplers.remove(&id) {
                    self.dev.device.destroy_sampler(smp, None);
                } else if let Some(iv) = self.image_views.remove(&id) {
                    self.dev.device.destroy_image_view(iv.view, None);
                } else if let Some(bv) = self.buffer_views.remove(&id) {
                    self.dev.device.destroy_buffer_view(bv, None);
                } else if let Some(img) = self.images.remove(&id) {
                    self.dev.device.destroy_image(img.image, None);
                    self.dev.device.free_memory(img.memory, None);
                } else if let Some(buf) = self.buffers.remove(&id) {
                    if buf.mapped_ptr.is_some() {
                        self.dev.device.unmap_memory(buf.memory);
                    }
                    self.dev.device.destroy_buffer(buf.buffer, None);
                    self.dev.device.free_memory(buf.memory, None);
                } else if let Some(qp) = self.query_pools.remove(&id) {
                    self.dev.device.destroy_query_pool(qp.pool, None);
                } else if let Some((ds, pool, _)) = self.descriptor_sets.remove(&id) {
                    let _ = self.dev.device.free_descriptor_sets(pool, &[ds]);
                }
            }
        }
    }

    fn get_buffer(&self, id: u32) -> Result<&VkBufferObj> {
        if let Some(reason) = self.tombstones.get(&id) {
            bail!("buffer {id}: {reason}");
        }
        self.buffers
            .get(&id)
            .ok_or_else(|| format_err!("unknown buffer {id}"))
    }

    fn get_image(&self, id: u32) -> Result<&VkImageObj> {
        if let Some(reason) = self.tombstones.get(&id) {
            bail!("image {id}: {reason}");
        }
        self.images
            .get(&id)
            .ok_or_else(|| format_err!("unknown image {id}"))
    }

    fn parse_shader_stage(&self, sv: &Value) -> Result<ParsedStage> {
        let stage = vk::ShaderStageFlags::from_raw(opt_u32(sv, "stage").unwrap_or(0));
        let mod_id = req_u32(sv, "module")?;
        if let Some(reason) = self.tombstones.get(&mod_id) {
            bail!("shaderModule {mod_id}: {reason}");
        }
        let module = *self
            .shaders
            .get(&mod_id)
            .ok_or_else(|| format_err!("unknown shaderModule {mod_id}"))?;
        let name = field(sv, "name").and_then(|v| v.as_str()).unwrap_or("main");
        let entry = CString::new(name).unwrap_or_else(|_| CString::new("main").unwrap());
        let mut map_entries = Vec::new();
        let mut data = Vec::new();
        if let Some(spec) = field(sv, "specializationInfo") {
            if let Some(arr) = field(spec, "mapEntries").and_then(|v| v.as_array()) {
                for me in arr {
                    map_entries.push(vk::SpecializationMapEntry {
                        constant_id: opt_u32(me, "constantID").unwrap_or(0),
                        offset: opt_u32(me, "offset").unwrap_or(0),
                        size: opt_u64(me, "size").unwrap_or(0) as usize,
                    });
                }
            }
            if let Some(arr) = field(spec, "data").and_then(|v| v.as_array()) {
                data.extend(arr.iter().filter_map(|x| x.as_u64().map(|u| u as u8)));
            }
        }
        Ok(ParsedStage {
            stage,
            module,
            entry,
            map_entries,
            data,
        })
    }

    fn parse_rendering_attachment(
        &self,
        a: &Value,
        is_depth_stencil: bool,
    ) -> Result<vk::RenderingAttachmentInfo<'static>> {
        let vid = opt_u32(a, "imageView").unwrap_or(0);
        let (view, view_fmt) = if vid == 0 {
            (vk::ImageView::null(), vk::Format::UNDEFINED)
        } else {
            let iv = self
                .image_views
                .get(&vid)
                .ok_or_else(|| format_err!("unknown imageView {vid}"))?;
            (iv.view, iv.format)
        };
        let rvid = opt_u32(a, "resolveImageView").unwrap_or(0);
        let rview = if rvid == 0 {
            vk::ImageView::null()
        } else {
            self.image_views
                .get(&rvid)
                .ok_or_else(|| format_err!("unknown resolveImageView {rvid}"))?
                .view
        };
        let default_layout = if is_depth_stencil {
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL.as_raw()
        } else {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL.as_raw()
        };
        let clear_fmt = if is_depth_stencil {
            vk::Format::D32_SFLOAT_S8_UINT
        } else {
            view_fmt
        };
        Ok(vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(self.sanitize_layout(opt_i32(a, "imageLayout").unwrap_or(default_layout)))
            .resolve_mode(vk::ResolveModeFlags::from_raw(
                opt_u32(a, "resolveMode").unwrap_or(0),
            ))
            .resolve_image_view(rview)
            .resolve_image_layout(
                self.sanitize_layout(opt_i32(a, "resolveImageLayout").unwrap_or(default_layout)),
            )
            .load_op(vk::AttachmentLoadOp::from_raw(
                opt_i32(a, "loadOp").unwrap_or(0),
            ))
            .store_op(vk::AttachmentStoreOp::from_raw(
                opt_i32(a, "storeOp").unwrap_or(0),
            ))
            .clear_value(
                a.get("clearValue")
                    .map(|cv| parse_clear_value_for_format(cv, clear_fmt))
                    .unwrap_or_default(),
            ))
    }
}

impl Drop for VulkanSession {
    fn drop(&mut self) {
        let _ = self.op_sync();
        if self.presented_any {
            self.display.clear_vulkan_frame();
        }
        unsafe {
            for (_, p) in self.pipelines.drain() {
                self.dev.device.destroy_pipeline(p.pipeline, None);
            }
            for (_, fb) in self.framebuffers.drain() {
                self.dev.device.destroy_framebuffer(fb.framebuffer, None);
            }
            for (_, rp) in self.render_passes.drain() {
                self.dev.device.destroy_render_pass(rp.render_pass, None);
            }
            for (_, pl) in self.pipeline_layouts.drain() {
                self.dev.device.destroy_pipeline_layout(pl, None);
            }
            for pool in self.descriptor_pools.drain(..) {
                self.dev.device.destroy_descriptor_pool(pool, None);
            }
            for (_, sl) in self.set_layouts.drain() {
                self.dev
                    .device
                    .destroy_descriptor_set_layout(sl.layout, None);
            }
            for (_, sm) in self.shaders.drain() {
                self.dev.device.destroy_shader_module(sm, None);
            }
            for (_, smp) in self.samplers.drain() {
                self.dev.device.destroy_sampler(smp, None);
            }
            for (_, iv) in self.image_views.drain() {
                self.dev.device.destroy_image_view(iv.view, None);
            }
            for (_, bv) in self.buffer_views.drain() {
                self.dev.device.destroy_buffer_view(bv, None);
            }
            for (_, img) in self.images.drain() {
                self.dev.device.destroy_image(img.image, None);
                self.dev.device.free_memory(img.memory, None);
            }
            for (_, buf) in self.buffers.drain() {
                if buf.mapped_ptr.is_some() {
                    self.dev.device.unmap_memory(buf.memory);
                }
                self.dev.device.destroy_buffer(buf.buffer, None);
                self.dev.device.free_memory(buf.memory, None);
            }
            for (_, qp) in self.query_pools.drain() {
                self.dev.device.destroy_query_pool(qp.pool, None);
            }
        }
    }
}

struct ParsedStage {
    stage: vk::ShaderStageFlags,
    module: vk::ShaderModule,
    entry: CString,
    map_entries: Vec<vk::SpecializationMapEntry>,
    data: Vec<u8>,
}

impl ParsedStage {
    fn spec_info(&self) -> Option<vk::SpecializationInfo<'_>> {
        if self.map_entries.is_empty() {
            None
        } else {
            Some(
                vk::SpecializationInfo::default()
                    .map_entries(&self.map_entries)
                    .data(&self.data),
            )
        }
    }
}

// ---------------------------------------------------------------------------
// Background `AF_VSOCK:1018` server (`VulkanHost`)
// ---------------------------------------------------------------------------

/// Native `ash` Vulkan host listener bound to `AF_VSOCK` port `1018` (`kwvk`).
pub struct VulkanHost {
    device: Arc<VulkanDevice>,
    display: Arc<DisplayHost>,
    stats: Arc<AtomicStats>,
    stopped: Arc<AtomicBool>,
}

impl VulkanHost {
    /// Initialize the native host Vulkan device and attach the `kwvk` server to `vsock` port `1018`.
    pub fn attach(vsock: &Arc<VsockHost>, display: Arc<DisplayHost>) -> Result<Arc<Self>> {
        let device = VulkanDevice::new()?;
        let stats = Arc::new(AtomicStats::new());
        let stopped = Arc::new(AtomicBool::new(false));
        let listener = VsockListener::bind(vsock, KWVK_VSOCK_PORT);

        let dev_bg = device.clone();
        let disp_bg = display.clone();
        let stats_bg = stats.clone();
        let stop_bg = stopped.clone();
        std::thread::Builder::new()
            .name("unkernel-kwvk-accept".into())
            .spawn(move || {
                while !stop_bg.load(Ordering::Acquire) {
                    let stream = match listener.accept(std::time::Duration::from_millis(250)) {
                        Ok(s) => s,
                        Err(e) if e.kind() == std::io::ErrorKind::TimedOut => continue,
                        Err(_) => break,
                    };
                    let dev_c = dev_bg.clone();
                    let disp_c = disp_bg.clone();
                    let stats_c = stats_bg.clone();
                    let stop_c = stop_bg.clone();
                    stats_c.connections.fetch_add(1, Ordering::Relaxed);
                    stats_c.active_connections.fetch_add(1, Ordering::Relaxed);
                    std::thread::Builder::new()
                        .name("unkernel-kwvk-session".into())
                        .spawn(move || {
                            serve_kwvk_stream(stream, dev_c, disp_c, stats_c.clone(), stop_c);
                            stats_c.active_connections.fetch_sub(1, Ordering::Relaxed);
                        })
                        .ok();
                }
            })
            .map_err(|e| format_err!("spawn kwvk accept thread: {e}"))?;

        Ok(Arc::new(Self {
            device,
            display,
            stats,
            stopped,
        }))
    }

    pub fn adapter_info(&self) -> &VulkanAdapterInfo {
        self.device.info()
    }

    pub fn stats(&self) -> VulkanStats {
        self.stats.snapshot()
    }

    /// Create an interactive native SPIR-V compute plasma demo session backed by this host GPU.
    pub fn create_plasma_demo(&self, width: u32, height: u32) -> Result<VulkanPlasmaDemo> {
        VulkanPlasmaDemo::new(
            self.device.clone(),
            self.display.clone(),
            self.stats.clone(),
            width,
            height,
        )
    }

    pub fn shutdown(&self) {
        self.stopped.store(true, Ordering::Release);
    }
}

/// Validated SPIR-V 1.0 compute shader (`local_size_x = 8, local_size_y = 8`) writing an animated
/// plasma + ring-glow RGBA image into storage buffer `(set=0, binding=0)` using push constants
/// `struct PC { uint w; uint h; float t; }`.
const VULKAN_PLASMA_SPIRV: &[u8] = include_bytes!("vulkan_plasma.spv");

/// Live native SPIR-V compute pipeline exercising the full `kwvk` -> `ash` Vulkan path
/// (`vkCreateShaderModule`, `vkCreateComputePipelines`, `vkCmdDispatch`, `vkCmdCopyBufferToImage`,
/// and `present` into [`DisplayHost`]) with zero WGSL translation.
pub struct VulkanPlasmaDemo {
    session: VulkanSession,
    width: u32,
    height: u32,
    req_seq: u64,
}

impl VulkanPlasmaDemo {
    fn new(
        device: Arc<VulkanDevice>,
        display: Arc<DisplayHost>,
        stats: Arc<AtomicStats>,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let width = width.clamp(64, 2048);
        let height = height.clamp(64, 2048);
        let mut session = VulkanSession::with_stats(device, display, stats);
        let byte_size = (width as u64) * (height as u64) * 4;

        let check_ok = |reply: Option<(Value, Vec<u8>)>, what: &str| -> Result<()> {
            if let Some((v, _)) = reply
                && let Some(err) = v.get("err").and_then(|e| e.as_str())
            {
                bail!("{what}: {err}");
            }
            Ok(())
        };

        // 1. Storage output buffer (id=1) + present image (id=2)
        check_ok(
            session.handle_message(
                &json!({
                    "op": "vkCreateBuffer",
                    "r": 1,
                    "id": 1,
                    "size": byte_size,
                    "usage": 0x20 | 0x01 // STORAGE_BUFFER | TRANSFER_SRC
                }),
                &[],
            ),
            "vkCreateBuffer",
        )?;
        check_ok(
            session.handle_message(
                &json!({
                    "op": "vkCreateImage",
                    "r": 2,
                    "id": 2,
                    "imageType": 1,
                    "format": 37, // VK_FORMAT_R8G8B8A8_UNORM
                    "extent": {"width": width, "height": height, "depth": 1},
                    "mipLevels": 1,
                    "arrayLayers": 1,
                    "samples": 1,
                    "usage": 0x01 | 0x02 // TRANSFER_SRC | TRANSFER_DST
                }),
                &[],
            ),
            "vkCreateImage",
        )?;
        // 2. Raw SPIR-V compute shader module (id=3)
        check_ok(
            session.handle_message(
                &json!({"op": "vkCreateShaderModule", "r": 3, "id": 3}),
                VULKAN_PLASMA_SPIRV,
            ),
            "vkCreateShaderModule",
        )?;
        // 3. Descriptor set layout (id=4): set 0, binding 0 = STORAGE_BUFFER (7), COMPUTE (0x20)
        check_ok(
            session.handle_message(
                &json!({
                    "op": "vkCreateDescriptorSetLayout",
                    "r": 4,
                    "id": 4,
                    "bindings": [{
                        "binding": 0,
                        "descriptorType": 7,
                        "descriptorCount": 1,
                        "stageFlags": 0x20
                    }]
                }),
                &[],
            ),
            "vkCreateDescriptorSetLayout",
        )?;
        // 4. Pipeline layout (id=5) with 12-byte compute push constants (w, h, t)
        check_ok(
            session.handle_message(
                &json!({
                    "op": "vkCreatePipelineLayout",
                    "r": 5,
                    "id": 5,
                    "setLayouts": [4],
                    "pushConstantRanges": [{
                        "stageFlags": 0x20,
                        "offset": 0,
                        "size": 12
                    }]
                }),
                &[],
            ),
            "vkCreatePipelineLayout",
        )?;
        // 5. Compute pipeline (id=6)
        check_ok(
            session.handle_message(
                &json!({
                    "op": "vkCreateComputePipelines",
                    "r": 6,
                    "id": 6,
                    "layout": 5,
                    "stage": {
                        "stage": 0x20,
                        "module": 3,
                        "name": "main"
                    }
                }),
                &[],
            ),
            "vkCreateComputePipelines",
        )?;
        // 6. Descriptor set (id=7) bound to storage buffer id=1
        check_ok(
            session.handle_message(
                &json!({
                    "op": "vkAllocateDescriptorSets",
                    "r": 7,
                    "sets": [{"id": 7, "layout": 4}]
                }),
                &[],
            ),
            "vkAllocateDescriptorSets",
        )?;
        check_ok(
            session.handle_message(
                &json!({
                    "op": "vkUpdateDescriptorSets",
                    "r": 8,
                    "descriptorWrites": [{
                        "dstSet": 7,
                        "dstBinding": 0,
                        "dstArrayElement": 0,
                        "descriptorType": 7,
                        "bufferInfo": [{"buffer": 1, "offset": 0, "range": -1}]
                    }]
                }),
                &[],
            ),
            "vkUpdateDescriptorSets",
        )?;

        Ok(Self {
            session,
            width,
            height,
            req_seq: 100,
        })
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Dispatch the SPIR-V compute shader on the host GPU for `time_sec` and present into [`DisplayHost`].
    pub fn render_frame(&mut self, time_sec: f32) -> Result<()> {
        let mut pc = [0u8; 12];
        pc[0..4].copy_from_slice(&self.width.to_le_bytes());
        pc[4..8].copy_from_slice(&self.height.to_le_bytes());
        pc[8..12].copy_from_slice(&time_sec.to_le_bytes());
        let pc_vals: Vec<u8> = pc.to_vec();
        let gx = self.width.div_ceil(8);
        let gy = self.height.div_ceil(8);

        self.req_seq += 1;
        let sub_r = self.req_seq;
        let sub = self.session.handle_message(
            &json!({
                "op": "vkQueueSubmit",
                "r": sub_r,
                "cmds": [
                    {"c": "vkCmdBindPipeline", "pipelineBindPoint": 1, "pipeline": 6},
                    {"c": "vkCmdBindDescriptorSets", "pipelineBindPoint": 1, "layout": 5, "firstSet": 0, "descriptorSets": [7]},
                    {"c": "vkCmdPushConstants", "layout": 5, "stageFlags": 0x20, "offset": 0, "values": pc_vals},
                    {"c": "vkCmdDispatch", "groupCountX": gx, "groupCountY": gy, "groupCountZ": 1},
                    {"c": "vkCmdPipelineBarrier"},
                    {
                        "c": "vkCmdCopyBufferToImage",
                        "srcBuffer": 1,
                        "dstImage": 2,
                        "regions": [{
                            "bufferOffset": 0,
                            "bufferRowLength": 0,
                            "bufferImageHeight": 0,
                            "imageSubresource": {"aspectMask": 1, "mipLevel": 0, "baseArrayLayer": 0, "layerCount": 1},
                            "imageOffset": {"x": 0, "y": 0, "z": 0},
                            "imageExtent": {"width": self.width, "height": self.height, "depth": 1}
                        }]
                    }
                ]
            }),
            &[],
        );
        if let Some((v, _)) = sub
            && let Some(err) = v.get("err").and_then(|e| e.as_str())
        {
            bail!("vkQueueSubmit(plasma): {err}");
        }

        self.req_seq += 1;
        let pres_r = self.req_seq;
        let pres = self.session.handle_message(
            &json!({"op": "present", "r": pres_r, "image": 2, "readback": 0}),
            &[],
        );
        if let Some((v, _)) = pres
            && let Some(err) = v.get("err").and_then(|e| e.as_str())
        {
            bail!("present(plasma): {err}");
        }
        Ok(())
    }
}

fn serve_kwvk_stream<S: Read + Write>(
    mut stream: S,
    dev: Arc<VulkanDevice>,
    display: Arc<DisplayHost>,
    stats: Arc<AtomicStats>,
    stopped: Arc<AtomicBool>,
) {
    let mut session = VulkanSession::with_stats(dev, display, stats);
    let mut frame_buf = Vec::new();
    while !stopped.load(Ordering::Acquire) {
        let Some((json_val, bin_slice)) = read_kwvk_frame(&mut stream, &mut frame_buf) else {
            break;
        };
        if let Some((reply_json, reply_bin)) = session.handle_message(&json_val, bin_slice) {
            if write_kwvk_frame(&mut stream, &reply_json, &reply_bin).is_err() {
                break;
            }
            if session.is_lost() {
                break;
            }
        }
    }
}

/// Read one `kwvk` wire frame (`u32 total`, `u32 jsonLen`, padded JSON, binary).
pub fn read_kwvk_frame<'a, R: Read>(
    reader: &mut R,
    buf: &'a mut Vec<u8>,
) -> Option<(Value, &'a [u8])> {
    let mut hdr = [0u8; 8];
    reader.read_exact(&mut hdr).ok()?;
    let total = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
    let json_len = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
    if total > VK_MAX_FRAME || json_len > total {
        return None;
    }
    let padded_json = (json_len + 3) & !3;
    if padded_json > total {
        return None;
    }
    buf.resize(total, 0);
    reader.read_exact(buf).ok()?;
    let val: Value = serde_json::from_slice(&buf[..json_len]).ok()?;
    Some((val, &buf[padded_json..total]))
}

/// Write one `kwvk` wire frame (`u32 total`, `u32 jsonLen`, padded JSON, binary).
pub fn write_kwvk_frame<W: Write>(writer: &mut W, json_val: &Value, binary: &[u8]) -> Result<()> {
    let json_bytes = serde_json::to_vec(json_val)?;
    let json_len = json_bytes.len();
    let padded_json = (json_len + 3) & !3;
    let total = padded_json + binary.len();
    let mut hdr = [0u8; 8];
    hdr[0..4].copy_from_slice(&(total as u32).to_le_bytes());
    hdr[4..8].copy_from_slice(&(json_len as u32).to_le_bytes());
    writer.write_all(&hdr)?;
    writer.write_all(&json_bytes)?;
    let pad = padded_json - json_len;
    if pad > 0 {
        writer.write_all(&[0u8; 4][..pad])?;
    }
    if !binary.is_empty() {
        writer.write_all(binary)?;
    }
    writer.flush()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// JSON parsing helpers (with optional Vulkan `p`/`pp` prefix normalization)
// ---------------------------------------------------------------------------

fn field<'a>(obj: &'a Value, name: &str) -> Option<&'a Value> {
    if let Some(v) = obj.get(name) {
        return Some(v);
    }
    let mut chars = name.chars();
    let first = chars.next()?;
    let cap = format!("{}{}", first.to_ascii_uppercase(), chars.as_str());
    if let Some(v) = obj.get(format!("p{cap}")) {
        return Some(v);
    }
    obj.get(format!("pp{cap}"))
}

fn opt_u32(obj: &Value, name: &str) -> Option<u32> {
    field(obj, name).and_then(|v| {
        v.as_u64()
            .map(|u| u as u32)
            .or_else(|| v.as_i64().map(|i| i as u32))
    })
}

fn req_u32(obj: &Value, name: &str) -> Result<u32> {
    opt_u32(obj, name).ok_or_else(|| format_err!("missing u32 field {name:?}"))
}

fn opt_i32(obj: &Value, name: &str) -> Option<i32> {
    field(obj, name).and_then(|v| v.as_i64().map(|i| i as i32))
}

fn req_i32(obj: &Value, name: &str) -> Result<i32> {
    opt_i32(obj, name).ok_or_else(|| format_err!("missing i32 field {name:?}"))
}

fn opt_u64(obj: &Value, name: &str) -> Option<u64> {
    field(obj, name).and_then(|v| v.as_u64().or_else(|| v.as_i64().map(|i| i as u64)))
}

fn req_u64(obj: &Value, name: &str) -> Result<u64> {
    opt_u64(obj, name).ok_or_else(|| format_err!("missing u64 field {name:?}"))
}

fn opt_f32(obj: &Value, name: &str) -> Option<f32> {
    field(obj, name).and_then(|v| v.as_f64().map(|f| f as f32))
}

fn opt_bool(obj: &Value, name: &str) -> bool {
    field(obj, name)
        .map(|v| v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0))
        .unwrap_or(false)
}

fn cstr_to_string(arr: &[std::ffi::c_char]) -> String {
    unsafe { CStr::from_ptr(arr.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn is_creation_op(op: &str) -> bool {
    op.starts_with("vkCreate") || op == "vkAllocateDescriptorSets"
}

fn format_aspect(fmt: vk::Format) -> vk::ImageAspectFlags {
    match fmt {
        vk::Format::D16_UNORM | vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D32_SFLOAT => {
            vk::ImageAspectFlags::DEPTH
        }
        vk::Format::S8_UINT => vk::ImageAspectFlags::STENCIL,
        vk::Format::D16_UNORM_S8_UINT
        | vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        _ => vk::ImageAspectFlags::COLOR,
    }
}

fn format_has_srgb_twin(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::R8G8B8A8_UNORM
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::A8B8G8R8_UNORM_PACK32
            | vk::Format::A8B8G8R8_SRGB_PACK32
            | vk::Format::BC1_RGBA_UNORM_BLOCK
            | vk::Format::BC1_RGBA_SRGB_BLOCK
            | vk::Format::BC2_UNORM_BLOCK
            | vk::Format::BC2_SRGB_BLOCK
            | vk::Format::BC3_UNORM_BLOCK
            | vk::Format::BC3_SRGB_BLOCK
            | vk::Format::BC7_UNORM_BLOCK
            | vk::Format::BC7_SRGB_BLOCK
    )
}

fn format_texel_bytes(fmt: vk::Format) -> u32 {
    match fmt {
        vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R16G16B16A16_SFLOAT => 8,
        vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT
        | vk::Format::R32G32B32A32_SFLOAT => 16,
        _ => 4,
    }
}

fn format_is_depth_stencil(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::D16_UNORM
            | vk::Format::X8_D24_UNORM_PACK32
            | vk::Format::D32_SFLOAT
            | vk::Format::S8_UINT
            | vk::Format::D16_UNORM_S8_UINT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT
    )
}

fn format_is_sint(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::R8_SINT
            | vk::Format::R8G8_SINT
            | vk::Format::R8G8B8_SINT
            | vk::Format::B8G8R8_SINT
            | vk::Format::R8G8B8A8_SINT
            | vk::Format::B8G8R8A8_SINT
            | vk::Format::A8B8G8R8_SINT_PACK32
            | vk::Format::A2R10G10B10_SINT_PACK32
            | vk::Format::A2B10G10R10_SINT_PACK32
            | vk::Format::R16_SINT
            | vk::Format::R16G16_SINT
            | vk::Format::R16G16B16_SINT
            | vk::Format::R16G16B16A16_SINT
            | vk::Format::R32_SINT
            | vk::Format::R32G32_SINT
            | vk::Format::R32G32B32_SINT
            | vk::Format::R32G32B32A32_SINT
    )
}

fn format_is_uint(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::R8_UINT
            | vk::Format::R8G8_UINT
            | vk::Format::R8G8B8_UINT
            | vk::Format::B8G8R8_UINT
            | vk::Format::R8G8B8A8_UINT
            | vk::Format::B8G8R8A8_UINT
            | vk::Format::A8B8G8R8_UINT_PACK32
            | vk::Format::A2R10G10B10_UINT_PACK32
            | vk::Format::A2B10G10R10_UINT_PACK32
            | vk::Format::R16_UINT
            | vk::Format::R16G16_UINT
            | vk::Format::R16G16B16_UINT
            | vk::Format::R16G16B16A16_UINT
            | vk::Format::R32_UINT
            | vk::Format::R32G32_UINT
            | vk::Format::R32G32B32_UINT
            | vk::Format::R32G32B32A32_UINT
    )
}

fn parse_component_mapping(v: Option<&Value>) -> vk::ComponentMapping {
    let Some(o) = v else {
        return vk::ComponentMapping::default();
    };
    vk::ComponentMapping {
        r: vk::ComponentSwizzle::from_raw(opt_i32(o, "r").unwrap_or(0)),
        g: vk::ComponentSwizzle::from_raw(opt_i32(o, "g").unwrap_or(0)),
        b: vk::ComponentSwizzle::from_raw(opt_i32(o, "b").unwrap_or(0)),
        a: vk::ComponentSwizzle::from_raw(opt_i32(o, "a").unwrap_or(0)),
    }
}

fn parse_subresource_range(
    v: Option<&Value>,
    default_aspect: vk::ImageAspectFlags,
    default_mips: u32,
    default_layers: u32,
) -> vk::ImageSubresourceRange {
    let Some(o) = v else {
        return vk::ImageSubresourceRange {
            aspect_mask: default_aspect,
            base_mip_level: 0,
            level_count: default_mips,
            base_array_layer: 0,
            layer_count: default_layers,
        };
    };
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::from_raw(
            opt_u32(o, "aspectMask").unwrap_or(default_aspect.as_raw()),
        ),
        base_mip_level: opt_u32(o, "baseMipLevel").unwrap_or(0),
        level_count: opt_u32(o, "levelCount").unwrap_or(default_mips),
        base_array_layer: opt_u32(o, "baseArrayLayer").unwrap_or(0),
        layer_count: opt_u32(o, "layerCount").unwrap_or(default_layers),
    }
}

fn parse_subresource_layers(v: Option<&Value>) -> vk::ImageSubresourceLayers {
    let Some(o) = v else {
        return vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
    };
    vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::from_raw(opt_u32(o, "aspectMask").unwrap_or(1)),
        mip_level: opt_u32(o, "mipLevel").unwrap_or(0),
        base_array_layer: opt_u32(o, "baseArrayLayer").unwrap_or(0),
        layer_count: opt_u32(o, "layerCount").unwrap_or(1),
    }
}

fn parse_viewport(v: &Value) -> vk::Viewport {
    vk::Viewport {
        x: opt_f32(v, "x").unwrap_or(0.0),
        y: opt_f32(v, "y").unwrap_or(0.0),
        width: opt_f32(v, "width").unwrap_or(1.0),
        height: opt_f32(v, "height").unwrap_or(1.0),
        min_depth: opt_f32(v, "minDepth").unwrap_or(0.0),
        max_depth: opt_f32(v, "maxDepth").unwrap_or(1.0),
    }
}

fn parse_rect2d(v: &Value) -> vk::Rect2D {
    let off = v.get("offset");
    let ext = v.get("extent");
    vk::Rect2D {
        offset: vk::Offset2D {
            x: off.and_then(|o| opt_i32(o, "x")).unwrap_or(0),
            y: off.and_then(|o| opt_i32(o, "y")).unwrap_or(0),
        },
        extent: vk::Extent2D {
            width: ext.and_then(|e| opt_u32(e, "width")).unwrap_or(0),
            height: ext.and_then(|e| opt_u32(e, "height")).unwrap_or(0),
        },
    }
}

fn parse_offset3d(v: Option<&Value>) -> vk::Offset3D {
    let Some(o) = v else {
        return vk::Offset3D::default();
    };
    vk::Offset3D {
        x: opt_i32(o, "x").unwrap_or(0),
        y: opt_i32(o, "y").unwrap_or(0),
        z: opt_i32(o, "z").unwrap_or(0),
    }
}

fn parse_extent3d(v: Option<&Value>) -> vk::Extent3D {
    let Some(o) = v else {
        return vk::Extent3D {
            width: 1,
            height: 1,
            depth: 1,
        };
    };
    vk::Extent3D {
        width: opt_u32(o, "width").unwrap_or(1),
        height: opt_u32(o, "height").unwrap_or(1),
        depth: opt_u32(o, "depth").unwrap_or(1),
    }
}

fn parse_stencil_op(v: Option<&Value>) -> vk::StencilOpState {
    let Some(o) = v else {
        return vk::StencilOpState::default();
    };
    vk::StencilOpState {
        fail_op: vk::StencilOp::from_raw(opt_i32(o, "failOp").unwrap_or(0)),
        pass_op: vk::StencilOp::from_raw(opt_i32(o, "passOp").unwrap_or(0)),
        depth_fail_op: vk::StencilOp::from_raw(opt_i32(o, "depthFailOp").unwrap_or(0)),
        compare_op: vk::CompareOp::from_raw(opt_i32(o, "compareOp").unwrap_or(7)),
        compare_mask: opt_u32(o, "compareMask").unwrap_or(0xff),
        write_mask: opt_u32(o, "writeMask").unwrap_or(0xff),
        reference: opt_u32(o, "reference").unwrap_or(0),
    }
}

fn parse_clear_color_for_format(v: Option<&Value>, fmt: vk::Format) -> vk::ClearColorValue {
    let Some(o) = v else {
        return vk::ClearColorValue { float32: [0.0; 4] };
    };
    let parse_f32 = |arr: &[Value]| vk::ClearColorValue {
        float32: [
            arr.first().and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
            arr.get(1).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
            arr.get(2).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
            arr.get(3).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32,
        ],
    };
    let parse_i32 = |arr: &[Value]| vk::ClearColorValue {
        int32: [
            arr.first().and_then(|x| x.as_i64()).unwrap_or(0) as i32,
            arr.get(1).and_then(|x| x.as_i64()).unwrap_or(0) as i32,
            arr.get(2).and_then(|x| x.as_i64()).unwrap_or(0) as i32,
            arr.get(3).and_then(|x| x.as_i64()).unwrap_or(0) as i32,
        ],
    };
    let parse_u32 = |arr: &[Value]| vk::ClearColorValue {
        uint32: [
            arr.first().and_then(|x| x.as_u64()).unwrap_or(0) as u32,
            arr.get(1).and_then(|x| x.as_u64()).unwrap_or(0) as u32,
            arr.get(2).and_then(|x| x.as_u64()).unwrap_or(0) as u32,
            arr.get(3).and_then(|x| x.as_u64()).unwrap_or(0) as u32,
        ],
    };
    if format_is_sint(fmt) {
        if let Some(arr) = o.get("int32").and_then(|a| a.as_array()) {
            return parse_i32(arr);
        }
        if let Some(arr) = o.get("uint32").and_then(|a| a.as_array()) {
            return parse_u32(arr);
        }
    } else if format_is_uint(fmt) {
        if let Some(arr) = o.get("uint32").and_then(|a| a.as_array()) {
            return parse_u32(arr);
        }
        if let Some(arr) = o.get("int32").and_then(|a| a.as_array()) {
            return parse_i32(arr);
        }
    }
    if let Some(arr) = o.get("float32").and_then(|a| a.as_array()) {
        return parse_f32(arr);
    }
    if let Some(arr) = o.get("uint32").and_then(|a| a.as_array()) {
        return parse_u32(arr);
    }
    if let Some(arr) = o.get("int32").and_then(|a| a.as_array()) {
        return parse_i32(arr);
    }
    vk::ClearColorValue { float32: [0.0; 4] }
}

fn parse_clear_value_for_format(v: &Value, fmt: vk::Format) -> vk::ClearValue {
    // Per kwvk protocol: `libvulkan_kw.so` serializes the full C `VkClearValue` union with BOTH
    // `"color"` and `"depthStencil"` keys present simultaneously, so pick by attachment format!
    let want_ds = format_is_depth_stencil(fmt)
        || (v.get("color").is_none() && v.get("depthStencil").is_some());
    if want_ds && let Some(ds) = v.get("depthStencil") {
        return vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: opt_f32(ds, "depth").unwrap_or(1.0),
                stencil: opt_u32(ds, "stencil").unwrap_or(0),
            },
        };
    }
    vk::ClearValue {
        color: parse_clear_color_for_format(v.get("color"), fmt),
    }
}

fn parse_image_resolve(r: &Value) -> vk::ImageResolve {
    vk::ImageResolve {
        src_subresource: parse_subresource_layers(r.get("srcSubresource")),
        src_offset: parse_offset3d(r.get("srcOffset")),
        dst_subresource: parse_subresource_layers(r.get("dstSubresource")),
        dst_offset: parse_offset3d(r.get("dstOffset")),
        extent: parse_extent3d(r.get("extent")),
    }
}

fn parse_buffer_image_copy(r: &Value) -> vk::BufferImageCopy {
    vk::BufferImageCopy {
        buffer_offset: opt_u64(r, "bufferOffset").unwrap_or(0),
        buffer_row_length: opt_u32(r, "bufferRowLength").unwrap_or(0),
        buffer_image_height: opt_u32(r, "bufferImageHeight").unwrap_or(0),
        image_subresource: parse_subresource_layers(r.get("imageSubresource")),
        image_offset: parse_offset3d(r.get("imageOffset")),
        image_extent: parse_extent3d(r.get("imageExtent")),
    }
}

fn parse_image_copy(r: &Value) -> vk::ImageCopy {
    vk::ImageCopy {
        src_subresource: parse_subresource_layers(r.get("srcSubresource")),
        src_offset: parse_offset3d(r.get("srcOffset")),
        dst_subresource: parse_subresource_layers(r.get("dstSubresource")),
        dst_offset: parse_offset3d(r.get("dstOffset")),
        extent: parse_extent3d(r.get("extent")),
    }
}

fn parse_image_blit(r: &Value) -> vk::ImageBlit {
    let parse_bounds = |name: &str| -> [vk::Offset3D; 2] {
        r.get(name)
            .and_then(|v| v.as_array())
            .map(|a| [parse_offset3d(a.first()), parse_offset3d(a.get(1))])
            .unwrap_or([vk::Offset3D::default(), vk::Offset3D::default()])
    };
    vk::ImageBlit {
        src_subresource: parse_subresource_layers(r.get("srcSubresource")),
        src_offsets: parse_bounds("srcOffsets"),
        dst_subresource: parse_subresource_layers(r.get("dstSubresource")),
        dst_offsets: parse_bounds("dstOffsets"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::display::DisplaySize;

    #[test]
    fn kwvk_wire_framing_roundtrips_json_and_binary() {
        let mut wire = Vec::new();
        let req = json!({"op": "hello", "r": 1, "version": 1});
        let bin = vec![1u8, 2, 3, 4, 5];
        write_kwvk_frame(&mut wire, &req, &bin).unwrap();
        let mut cursor = std::io::Cursor::new(wire);
        let mut scratch = Vec::new();
        let (decoded, out_bin) = read_kwvk_frame(&mut cursor, &mut scratch).unwrap();
        assert_eq!(decoded, req);
        assert_eq!(out_bin, bin.as_slice());
    }

    #[test]
    fn native_ash_vulkan_hello_buffer_and_clear_present_work() {
        // Exercises the real native Vulkan GPU (Adreno / NVIDIA / AMD / Intel) when available.
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let display = DisplayHost::new(true, DisplaySize::default());
        let mut sess = VulkanSession::new(dev.clone(), display.clone());

        // 1. Hello handshake returns real device limits + formats.
        let (hello, _) = sess
            .handle_message(&json!({"op": "hello", "r": 1, "version": 1}), &[])
            .expect("hello reply");
        assert_eq!(hello["r"], 1);
        assert_eq!(hello["version"], 1);
        assert!(hello["formats"].as_object().unwrap().len() > 10);

        // 2. Buffer create + writeBuffer + GPU vkCmdCopyBuffer + readBuffer roundtrip.
        sess.handle_message(
            &json!({"op": "vkCreateBuffer", "id": 10, "size": 256, "usage": 3}),
            &[],
        );
        sess.handle_message(
            &json!({"op": "vkCreateBuffer", "id": 11, "size": 256, "usage": 3}),
            &[],
        );
        let payload: Vec<u8> = (0u8..64).collect();
        sess.handle_message(
            &json!({"op": "writeBuffer", "buffer": 10, "offset": 16}),
            &payload,
        );
        let (sub_reply, _) = sess
            .handle_message(
                &json!({
                    "op": "vkQueueSubmit",
                    "r": 2,
                    "cmds": [{
                        "c": "vkCmdCopyBuffer",
                        "srcBuffer": 10,
                        "dstBuffer": 11,
                        "regions": [{"srcOffset": 16, "dstOffset": 32, "size": 64}]
                    }]
                }),
                &[],
            )
            .expect("submit reply");
        assert!(sub_reply.get("err").is_none(), "submit failed: {sub_reply}");

        let (read_reply, bytes) = sess
            .handle_message(
                &json!({"op": "readBuffer", "r": 3, "buffer": 11, "offset": 32, "size": 64}),
                &[],
            )
            .expect("readBuffer reply");
        assert!(read_reply.get("err").is_none(), "read failed: {read_reply}");
        assert_eq!(bytes, payload);

        // 3. Create 4x4 RGBA8 image -> GPU vkCmdClearColorImage -> present into DisplayHost!
        sess.handle_message(
            &json!({
                "op": "vkCreateImage",
                "id": 20,
                "imageType": 1,
                "format": 37, // VK_FORMAT_R8G8B8A8_UNORM
                "extent": {"width": 4, "height": 4, "depth": 1},
                "mipLevels": 1,
                "arrayLayers": 1,
                "samples": 1,
                "usage": 16 | 1 | 2
            }),
            &[],
        );
        let (clr_reply, _) = sess
            .handle_message(
                &json!({
                    "op": "vkQueueSubmit",
                    "r": 4,
                    "cmds": [{
                        "c": "vkCmdClearColorImage",
                        "image": 20,
                        "color": {"float32": [1.0, 0.0, 0.5, 1.0]},
                        "ranges": [{"aspectMask": 1, "baseMipLevel": 0, "levelCount": 1, "baseArrayLayer": 0, "layerCount": 1}]
                    }]
                }),
                &[],
            )
            .expect("clear reply");
        assert!(clr_reply.get("err").is_none(), "clear failed: {clr_reply}");

        let (pres_reply, pixels) = sess
            .handle_message(
                &json!({"op": "present", "r": 5, "image": 20, "readback": 1}),
                &[],
            )
            .expect("present reply");
        assert!(
            pres_reply.get("err").is_none(),
            "present failed: {pres_reply}"
        );
        assert_eq!(pixels.len(), 4 * 4 * 4);
        assert_eq!(pixels[0], 255); // R
        assert_eq!(pixels[1], 0); // G
        assert!((pixels[2] as i32 - 128).abs() <= 1); // B ~= 0.5
        assert_eq!(pixels[3], 255); // A
        assert_eq!(display.stats().vulkan_presents, 1);

        sess.handle_message(&json!({"op": "destroy", "ids": [10, 11, 20]}), &[]);
    }

    #[test]
    fn native_ash_vulkan_spirv_compute_plasma_renders_animated_frames() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let display = DisplayHost::new(true, DisplaySize::default());
        let stats = Arc::new(AtomicStats::new());
        let mut demo = VulkanPlasmaDemo::new(dev, display.clone(), stats.clone(), 64, 64)
            .expect("create SPIR-V compute plasma pipeline on host GPU");
        demo.render_frame(0.0).expect("render frame t=0");
        let s = stats.snapshot();
        assert_eq!(s.shaders, 1);
        assert_eq!(s.pipelines, 1);
        assert_eq!(s.dispatches, 1);
        assert_eq!(s.presents, 1);

        let mut cfg = wasmtime::Config::new();
        cfg.wasm_threads(true);
        cfg.shared_memory(true);
        let engine = wasmtime::Engine::new(&cfg).unwrap();
        let mem = wasmtime::SharedMemory::new(&engine, wasmtime::MemoryType::shared(1, 1)).unwrap();

        let frame0 = display.capture_frame(&mem).expect("captured frame t=0");
        assert_eq!(frame0.meta.width, 64);
        assert_eq!(frame0.meta.height, 64);
        assert_eq!(frame0.pixels.len(), 64 * 64 * 4);
        // Verify alpha=255 and non-uniform GPU-computed pixel values across the frame.
        assert_eq!(frame0.pixels[3], 255);
        assert_ne!(&frame0.pixels[0..4], &frame0.pixels[32 * 4..32 * 4 + 4]);

        demo.render_frame(1.5).expect("render frame t=1.5");
        let frame1 = display.capture_frame(&mem).expect("captured frame t=1.5");
        assert_ne!(
            frame0.pixels, frame1.pixels,
            "animated compute frames at t=0 and t=1.5 must differ"
        );
    }

    #[test]
    fn native_ash_vulkan_render_pass_union_clear_barriers_mip_blit_and_wsi_coexistence() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let display = DisplayHost::new(true, DisplaySize::default());
        // Simulate an active Wayland/Sway virtio-gpu compositor owning scanout 0.
        display.set_virtio_scanout(Some(crate::display::ExternalScanout {
            kind: crate::display::DisplaySourceKind::VirtioGpu,
            mode: crate::display::DisplayMode {
                width: 4,
                height: 4,
                stride: 16,
                format: FOURCC_XRGB8888,
            },
            offset: 0,
            pixels: Arc::new(Mutex::new(vec![0x42u8; 4 * 4 * 4])),
        }));
        assert!(display.has_virtio_scanout());

        let mut sess = VulkanSession::new(dev, display.clone());

        // 1. Create a 2-mip B8G8R8A8_UNORM color image + sRGB twin view + D32_SFLOAT depth image.
        assert!(
            sess.handle_message(
                &json!({
                    "op": "vkCreateImage",
                    "id": 100,
                    "imageType": 1,
                    "format": vk::Format::B8G8R8A8_UNORM.as_raw(),
                    "extent": {"width": 4, "height": 4, "depth": 1},
                    "mipLevels": 2,
                    "arrayLayers": 1,
                    "samples": 1,
                    "usage": 16 | 4 | 1 | 2 // COLOR_ATTACHMENT | SAMPLED | TRANSFER_SRC | TRANSFER_DST
                }),
                &[],
            )
            .is_none()
        );
        // Verify MUTABLE_FORMAT allows an sRGB view on the UNORM swapchain image.
        assert!(
            sess.handle_message(
                &json!({
                    "op": "vkCreateImageView",
                    "id": 101,
                    "image": 100,
                    "viewType": 1,
                    "format": vk::Format::B8G8R8A8_SRGB.as_raw(),
                    "subresourceRange": {"aspectMask": 1, "baseMipLevel": 0, "levelCount": 1, "baseArrayLayer": 0, "layerCount": 1}
                }),
                &[],
            )
            .is_none()
        );
        assert!(
            sess.handle_message(
                &json!({
                    "op": "vkCreateImageView",
                    "id": 102,
                    "image": 100,
                    "viewType": 1,
                    "format": vk::Format::B8G8R8A8_UNORM.as_raw(),
                    "subresourceRange": {"aspectMask": 1, "baseMipLevel": 0, "levelCount": 1, "baseArrayLayer": 0, "layerCount": 1}
                }),
                &[],
            )
            .is_none()
        );
        assert!(
            sess.handle_message(
                &json!({
                    "op": "vkCreateImage",
                    "id": 103,
                    "imageType": 1,
                    "format": vk::Format::D32_SFLOAT.as_raw(),
                    "extent": {"width": 4, "height": 4, "depth": 1},
                    "mipLevels": 1,
                    "arrayLayers": 1,
                    "samples": 1,
                    "usage": 32 // DEPTH_STENCIL_ATTACHMENT
                }),
                &[],
            )
            .is_none()
        );
        assert!(
            sess.handle_message(
                &json!({
                    "op": "vkCreateImageView",
                    "id": 104,
                    "image": 103,
                    "viewType": 1,
                    "format": vk::Format::D32_SFLOAT.as_raw(),
                    "subresourceRange": {"aspectMask": 2, "baseMipLevel": 0, "levelCount": 1, "baseArrayLayer": 0, "layerCount": 1}
                }),
                &[],
            )
            .is_none()
        );

        // 2. RenderPass with VK_IMAGE_LAYOUT_PRESENT_SRC_KHR (1000001002) as finalLayout.
        assert!(
            sess.handle_message(
                &json!({
                    "op": "vkCreateRenderPass",
                    "id": 110,
                    "attachments": [
                        {
                            "format": vk::Format::B8G8R8A8_UNORM.as_raw(),
                            "samples": 1,
                            "loadOp": 1, // CLEAR
                            "storeOp": 0, // STORE
                            "initialLayout": 0, // UNDEFINED
                            "finalLayout": vk::ImageLayout::PRESENT_SRC_KHR.as_raw()
                        },
                        {
                            "format": vk::Format::D32_SFLOAT.as_raw(),
                            "samples": 1,
                            "loadOp": 1, // CLEAR
                            "storeOp": 1, // DONT_CARE
                            "initialLayout": 0,
                            "finalLayout": vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL.as_raw()
                        }
                    ],
                    "subpasses": [{
                        "pipelineBindPoint": 0,
                        "colorAttachments": [{"attachment": 0, "layout": 2}],
                        "depthStencilAttachment": {"attachment": 1, "layout": 3}
                    }]
                }),
                &[],
            )
            .is_none()
        );
        assert!(
            sess.handle_message(
                &json!({
                    "op": "vkCreateFramebuffer",
                    "id": 111,
                    "renderPass": 110,
                    "attachments": [102, 104],
                    "width": 4,
                    "height": 4,
                    "layers": 1
                }),
                &[],
            )
            .is_none()
        );

        // 3. Submit RenderPass with libvulkan_kw.so's C-union clearValues (BOTH color + depthStencil!),
        //    plus vkCmdClearAttachments on top-left 2x2, pipeline barrier with PRESENT_SRC_KHR,
        //    and a same-image mip 0 -> mip 1 blit!
        let (sub_reply, _) = sess
            .handle_message(
                &json!({
                    "op": "vkQueueSubmit",
                    "r": 10,
                    "cmds": [
                        {
                            "c": "vkCmdBeginRenderPass",
                            "renderPass": 110,
                            "framebuffer": 111,
                            "renderArea": {"offset": {"x": 0, "y": 0}, "extent": {"width": 4, "height": 4}},
                            "clearValues": [
                                {
                                    "color": {"float32": [0.0, 0.5, 1.0, 1.0], "int32": [0, 0, 0, 0], "uint32": [0, 0, 0, 0]},
                                    "depthStencil": {"depth": 0.0, "stencil": 0}
                                },
                                {
                                    "color": {"float32": [1.0, 0.0, 0.0, 0.0]},
                                    "depthStencil": {"depth": 1.0, "stencil": 0}
                                }
                            ]
                        },
                        {
                            "c": "vkCmdClearAttachments",
                            "attachments": [{
                                "aspectMask": 1,
                                "colorAttachment": 0,
                                "clearValue": {
                                    "color": {"float32": [1.0, 0.0, 0.0, 1.0]},
                                    "depthStencil": {"depth": 1.0, "stencil": 0}
                                }
                            }],
                            "rects": [{
                                "rect": {"offset": {"x": 0, "y": 0}, "extent": {"width": 2, "height": 2}},
                                "baseArrayLayer": 0,
                                "layerCount": 1
                            }]
                        },
                        {"c": "vkCmdEndRenderPass"},
                        {
                            "c": "vkCmdPipelineBarrier",
                            "imageMemoryBarriers": [{
                                "image": 100,
                                "oldLayout": vk::ImageLayout::PRESENT_SRC_KHR.as_raw(),
                                "newLayout": vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL.as_raw(),
                                "subresourceRange": {"aspectMask": 1, "baseMipLevel": 0, "levelCount": 1, "baseArrayLayer": 0, "layerCount": 1}
                            }]
                        },
                        {
                            "c": "vkCmdBlitImage",
                            "srcImage": 100,
                            "dstImage": 100,
                            "filter": 1,
                            "regions": [{
                                "srcSubresource": {"aspectMask": 1, "mipLevel": 0, "baseArrayLayer": 0, "layerCount": 1},
                                "srcOffsets": [{"x": 0, "y": 0, "z": 0}, {"x": 4, "y": 4, "z": 1}],
                                "dstSubresource": {"aspectMask": 1, "mipLevel": 1, "baseArrayLayer": 0, "layerCount": 1},
                                "dstOffsets": [{"x": 0, "y": 0, "z": 0}, {"x": 2, "y": 2, "z": 1}]
                            }]
                        }
                    ]
                }),
                &[],
            )
            .expect("submit reply");
        assert!(sub_reply.get("err").is_none(), "submit failed: {sub_reply}");

        // 4. Present with readback=1 while virtio-gpu scanout is active:
        //    must return BGRA pixels cleanly WITHOUT overriding DisplayHost's virtio-gpu scanout!
        let (pres_reply, pixels) = sess
            .handle_message(
                &json!({"op": "present", "r": 11, "image": 100, "readback": 1}),
                &[],
            )
            .expect("present reply");
        assert!(
            pres_reply.get("err").is_none(),
            "present failed: {pres_reply}"
        );
        assert_eq!(pixels.len(), 4 * 4 * 4);
        // Top-left (0,0) cleared to red -> BGRA = [0, 0, 255, 255]
        assert_eq!(&pixels[0..4], &[0, 0, 255, 255]);
        // Bottom-right (3,3) cleared to (0.0, 0.5, 1.0, 1.0) -> BGRA = [255, ~128, 0, 255]
        let br = (3 * 4 + 3) * 4;
        assert_eq!(pixels[br], 255); // B (verifies union bug did not zero B!)
        assert!((pixels[br + 1] as i32 - 128).abs() <= 1); // G
        assert_eq!(pixels[br + 2], 0); // R
        assert_eq!(pixels[br + 3], 255); // A (verifies union bug did not zero A!)
        assert_eq!(
            display.stats().vulkan_presents,
            0,
            "readback present must not clobber active virtio-gpu Wayland scanout"
        );

        sess.handle_message(
            &json!({"op": "destroy", "ids": [111, 110, 104, 103, 102, 101, 100]}),
            &[],
        );
    }

    #[test]
    fn native_ash_vulkan_extended_dynamic_state_queries_null_desc_and_lost_device() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let display = DisplayHost::new(false, DisplaySize::default());
        let mut sess = VulkanSession::new(dev.clone(), display);

        // 1. 4-byte-widened writeBuffer/readBuffer on a 5-byte buffer (ICD diff alignment).
        sess.handle_message(
            &json!({"op": "vkCreateBuffer", "id": 200, "size": 5, "usage": 16 | 128}),
            &[],
        );
        let widened = [1u8, 2, 3, 4, 5, 0, 0, 0];
        assert!(
            sess.handle_message(
                &json!({"op": "writeBuffer", "buffer": 200, "offset": 0}),
                &widened,
            )
            .is_none()
        );
        let (rr, rb) = sess
            .handle_message(
                &json!({"op": "readBuffer", "r": 1, "buffer": 200, "offset": 0, "size": 8}),
                &[],
            )
            .expect("readBuffer");
        assert!(rr.get("err").is_none(), "readBuffer failed: {rr}");
        assert_eq!(rb, widened);

        // 2. Descriptor set write skipping null buffer (0) alongside a live buffer + free on destroy.
        sess.handle_message(
            &json!({
                "op": "vkCreateDescriptorSetLayout",
                "id": 201,
                "bindings": [{"binding": 0, "descriptorType": 7, "descriptorCount": 2, "stageFlags": 0x20}]
            }),
            &[],
        );
        sess.handle_message(
            &json!({"op": "vkAllocateDescriptorSets", "sets": [{"id": 202, "layout": 201}]}),
            &[],
        );
        assert!(
            sess.handle_message(
                &json!({
                    "op": "vkUpdateDescriptorSets",
                    "descriptorWrites": [{
                        "dstSet": 202,
                        "dstBinding": 0,
                        "dstArrayElement": 0,
                        "descriptorType": 7,
                        "bufferInfo": [
                            {"buffer": 0, "offset": 0, "range": -1},
                            {"buffer": 200, "offset": 0, "range": -1}
                        ]
                    }]
                }),
                &[],
            )
            .is_none()
        );

        // 3. Query pool: unwritten query 1 must return available=0 immediately without hanging.
        if dev.caps.timestamp_query {
            sess.handle_message(
                &json!({"op": "vkCreateQueryPool", "id": 210, "queryType": 2, "queryCount": 2}),
                &[],
            );
            sess.handle_message(
                &json!({"op": "vkResetQueryPool", "queryPool": 210, "firstQuery": 0, "queryCount": 2}),
                &[],
            );
            let (ts_sub, _) = sess
                .handle_message(
                    &json!({
                        "op": "vkQueueSubmit",
                        "r": 2,
                        "cmds": [{"c": "vkCmdWriteTimestamp", "pipelineStage": 0x10000, "queryPool": 210, "query": 0}]
                    }),
                    &[],
                )
                .expect("ts submit");
            assert!(ts_sub.get("err").is_none(), "ts submit failed: {ts_sub}");
            let (qres, qbin) = sess
                .handle_message(
                    &json!({"op": "getQueryPoolResults", "r": 3, "queryPool": 210, "firstQuery": 0, "queryCount": 2}),
                    &[],
                )
                .expect("query results");
            assert!(qres.get("err").is_none(), "query failed: {qres}");
            assert_eq!(qres["available"], json!([1, 0]));
            assert_eq!(qbin.len(), 16);
        }

        // 4. Dynamic rendering + depth/stencil clear + extended dynamic state + bindVertexBuffers2 + resolveImage.
        if dev.info.dynamic_rendering {
            sess.handle_message(
                &json!({
                    "op": "vkCreateImage",
                    "id": 220,
                    "imageType": 1,
                    "format": vk::Format::R8G8B8A8_UNORM.as_raw(),
                    "extent": {"width": 4, "height": 4, "depth": 1},
                    "mipLevels": 1,
                    "arrayLayers": 1,
                    "samples": 4,
                    "usage": 16 | 1 | 2
                }),
                &[],
            );
            sess.handle_message(
                &json!({
                    "op": "vkCreateImage",
                    "id": 221,
                    "imageType": 1,
                    "format": vk::Format::R8G8B8A8_UNORM.as_raw(),
                    "extent": {"width": 4, "height": 4, "depth": 1},
                    "mipLevels": 1,
                    "arrayLayers": 1,
                    "samples": 1,
                    "usage": 16 | 1 | 2
                }),
                &[],
            );
            sess.handle_message(
                &json!({
                    "op": "vkCreateImageView",
                    "id": 222,
                    "image": 221,
                    "viewType": 1,
                    "format": vk::Format::R8G8B8A8_UNORM.as_raw()
                }),
                &[],
            );
            sess.handle_message(
                &json!({
                    "op": "vkCreateImage",
                    "id": 223,
                    "imageType": 1,
                    "format": vk::Format::D32_SFLOAT.as_raw(),
                    "extent": {"width": 4, "height": 4, "depth": 1},
                    "mipLevels": 1,
                    "arrayLayers": 1,
                    "samples": 1,
                    "usage": 32 | 2
                }),
                &[],
            );
            sess.handle_message(
                &json!({
                    "op": "vkCreateImageView",
                    "id": 224,
                    "image": 223,
                    "viewType": 1,
                    "format": vk::Format::D32_SFLOAT.as_raw()
                }),
                &[],
            );

            let (dyn_sub, _) = sess
                .handle_message(
                    &json!({
                        "op": "vkQueueSubmit",
                        "r": 4,
                        "cmds": [
                            {
                                "c": "vkCmdClearDepthStencilImage",
                                "image": 223,
                                "depthStencil": {"depth": 0.5, "stencil": 0},
                                "ranges": [{"aspectMask": 2, "baseMipLevel": 0, "levelCount": 1, "baseArrayLayer": 0, "layerCount": 1}]
                            },
                            {
                                "c": "vkCmdClearColorImage",
                                "image": 220,
                                "color": {"float32": [0.25, 0.75, 0.5, 1.0]},
                                "ranges": [{"aspectMask": 1, "baseMipLevel": 0, "levelCount": 1, "baseArrayLayer": 0, "layerCount": 1}]
                            },
                            {
                                "c": "vkCmdResolveImage",
                                "srcImage": 220,
                                "dstImage": 221,
                                "regions": [{
                                    "srcSubresource": {"aspectMask": 1, "mipLevel": 0, "baseArrayLayer": 0, "layerCount": 1},
                                    "srcOffset": {"x": 0, "y": 0, "z": 0},
                                    "dstSubresource": {"aspectMask": 1, "mipLevel": 0, "baseArrayLayer": 0, "layerCount": 1},
                                    "dstOffset": {"x": 0, "y": 0, "z": 0},
                                    "extent": {"width": 4, "height": 4, "depth": 1}
                                }]
                            },
                            {
                                "c": "vkCmdBeginRendering",
                                "renderArea": {"offset": {"x": 0, "y": 0}, "extent": {"width": 4, "height": 4}},
                                "layerCount": 1,
                                "colorAttachments": [{
                                    "imageView": 222,
                                    "imageLayout": 2,
                                    "loadOp": 0,
                                    "storeOp": 0
                                }],
                                "depthAttachment": {
                                    "imageView": 224,
                                    "imageLayout": 3,
                                    "loadOp": 0,
                                    "storeOp": 0
                                }
                            },
                            {"c": "vkCmdSetCullMode", "cullMode": 2},
                            {"c": "vkCmdSetFrontFace", "frontFace": 1},
                            {"c": "vkCmdSetPrimitiveTopology", "primitiveTopology": 3},
                            {"c": "vkCmdSetViewportWithCount", "viewports": [{"x": 0.0, "y": 0.0, "width": 4.0, "height": 4.0, "minDepth": 0.0, "maxDepth": 1.0}]},
                            {"c": "vkCmdSetScissorWithCount", "scissors": [{"offset": {"x": 0, "y": 0}, "extent": {"width": 4, "height": 4}}]},
                            {"c": "vkCmdSetDepthTestEnable", "depthTestEnable": 1},
                            {"c": "vkCmdSetDepthWriteEnable", "depthWriteEnable": 1},
                            {"c": "vkCmdSetDepthCompareOp", "depthCompareOp": 3},
                            {"c": "vkCmdSetStencilTestEnable", "stencilTestEnable": 0},
                            {"c": "vkCmdSetStencilOp", "faceMask": 3, "failOp": 0, "passOp": 0, "depthFailOp": 0, "compareOp": 7},
                            {"c": "vkCmdSetDepthBiasEnable", "depthBiasEnable": 0},
                            {"c": "vkCmdBindVertexBuffers2", "firstBinding": 0, "buffers": [200], "offsets": [0], "sizes": [-1], "strides": [4]},
                            {"c": "vkCmdEndRendering"}
                        ]
                    }),
                    &[],
                )
                .expect("dynamic rendering submit");
            assert!(dyn_sub.get("err").is_none(), "dyn submit failed: {dyn_sub}");
        }

        // 5. Failed non-creation no-r op triggers kwvk loud-failure lost-device reply.
        let (lost_reply, _) = sess
            .handle_message(
                &json!({"op": "writeBuffer", "buffer": 9999, "offset": 0}),
                &[1, 2, 3, 4],
            )
            .expect("lost-device reply");
        assert_eq!(lost_reply["r"], 0);
        assert!(
            lost_reply["lost"]
                .as_str()
                .is_some_and(|s| s.contains("9999"))
        );
        assert!(sess.is_lost());

        sess.handle_message(
            &json!({"op": "destroy", "ids": [224, 223, 222, 221, 220, 210, 202, 201, 200]}),
            &[],
        );
    }
}
