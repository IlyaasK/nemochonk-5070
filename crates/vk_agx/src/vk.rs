//! Bare-metal Vulkan 1.4 (`ash`) compute runtime tuned for Apple M1 Pro (G13S / Borealis).
//!
//! Key architectural choices:
//! - **100% Unified Memory**: allocates `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` buffers
//!   persistently mapped to host virtual memory — zero staging buffers, zero copies.
//! - **Zero-Copy Host Import**: supports `VK_EXT_external_memory_host` to bind `mmap`ped weight
//!   shards directly into GPU BDA address space without doubling RAM usage.
//! - **Buffer Device Address (BDA) + Push Constants**: zero descriptor sets in hot loops.
//!   Every shader receives 64-bit GPU pointers directly via `vkCmdPushConstants` (<= 128 B).
//! - **Single-Command-Buffer Submission**: an entire forward pass (all 52–64 layers) is recorded
//!   into one command buffer with `synchronization2` compute barriers and submitted once per token.

use ash::vk;
use std::ffi::{CStr, CString};
use std::ptr;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct CoopMatShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a_type: vk::ComponentTypeKHR,
    pub b_type: vk::ComponentTypeKHR,
    pub c_type: vk::ComponentTypeKHR,
    pub r_type: vk::ComponentTypeKHR,
    pub scope: vk::ScopeKHR,
}

#[derive(Debug, Clone)]
pub struct DeviceCaps {
    pub device_name: String,
    pub driver_name: String,
    pub api_version: u32,
    pub subgroup_size: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_push_constants_size: u32,
    pub max_workgroup_invocations: u32,
    pub device_local_heap_bytes: u64,
    pub unified_mem_type_index: u32,
    pub has_coopmat: bool,
    pub has_bfloat16: bool,
    pub has_float8: bool,
    pub has_external_memory_host: bool,
    pub min_imported_host_pointer_alignment: u64,
    pub coopmat_shapes: Vec<CoopMatShape>,
    pub timestamp_period_ns: f32,
}

pub struct VkContext {
    _entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue_family_index: u32,
    pub queue: vk::Queue,
    pub cmd_pool: vk::CommandPool,
    pub pipeline_layout: vk::PipelineLayout,
    pub caps: DeviceCaps,
}

impl VkContext {
    pub fn new() -> Result<Arc<Self>, String> {
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("vk load failed: {e}"))?;

        let app_name = CString::new("vk_agx").unwrap();
        let engine_name = CString::new("omarchy-mac-infer").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(&engine_name)
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_3);

        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| format!("vkCreateInstance failed: {e:?}"))?;

        let pdevs = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("enumerate_physical_devices failed: {e:?}"))?;
        if pdevs.is_empty() {
            return Err("No Vulkan physical devices found".into());
        }

        // Prefer integrated/Apple/Honeykrisp GPU or first discrete/integrated device
        let physical_device = pdevs
            .iter()
            .copied()
            .find(|&pd| {
                let props = unsafe { instance.get_physical_device_properties(pd) };
                let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                    .to_string_lossy()
                    .to_lowercase();
                name.contains("apple") || name.contains("g13") || name.contains("m1") || name.contains("m2") || name.contains("m3")
            })
            .unwrap_or(pdevs[0]);

        let mut driver_props = vk::PhysicalDeviceDriverProperties::default();
        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut host_mem_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut driver_props)
            .push_next(&mut subgroup_props)
            .push_next(&mut host_mem_props);
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };

        let props = props2.properties;
        let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let driver_name = unsafe { CStr::from_ptr(driver_props.driver_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        // Enumerate extensions
        let avail_exts = unsafe { instance.enumerate_device_extension_properties(physical_device) }
            .map_err(|e| format!("enumerate_device_extension_properties: {e:?}"))?;
        let has_ext = |name: &str| -> bool {
            avail_exts.iter().any(|e| {
                unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }
                    .to_str()
                    .map(|s| s == name)
                    .unwrap_or(false)
            })
        };

        let has_coopmat = has_ext("VK_KHR_cooperative_matrix");
        let has_bfloat16 = has_ext("VK_KHR_shader_bfloat16");
        let has_float8 = has_ext("VK_EXT_shader_float8");
        let has_external_memory_host = has_ext("VK_EXT_external_memory_host");

        // Query cooperative matrix properties if supported
        let mut coopmat_shapes = Vec::new();
        if has_coopmat {
            let cm_instance = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
            if let Ok(list) =
                unsafe { cm_instance.get_physical_device_cooperative_matrix_properties(physical_device) }
            {
                for cm in list {
                    coopmat_shapes.push(CoopMatShape {
                        m: cm.m_size,
                        n: cm.n_size,
                        k: cm.k_size,
                        a_type: cm.a_type,
                        b_type: cm.b_type,
                        c_type: cm.c_type,
                        r_type: cm.result_type,
                        scope: cm.scope,
                    });
                }
            }
        }

        // Memory properties: find DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let mut device_local_heap_bytes = 0u64;
        for heap in mem_props.memory_heaps.iter().take(mem_props.memory_heap_count as usize) {
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                && heap.size > device_local_heap_bytes
            {
                device_local_heap_bytes = heap.size;
            }
        }
        let wanted = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        let unified_mem_type_index = (0..mem_props.memory_type_count)
            .find(|&i| {
                mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(wanted)
            })
            .or_else(|| {
                let fallback =
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
                (0..mem_props.memory_type_count).find(|&i| {
                    mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(fallback)
                })
            })
            .ok_or_else(|| "No HOST_VISIBLE | HOST_COHERENT Vulkan memory type found".to_string())?;

        // Find compute queue family
        let qfams = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let queue_family_index = qfams
            .iter()
            .enumerate()
            .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .map(|(i, _)| i as u32)
            .ok_or_else(|| "No compute queue family".to_string())?;

        // Build enabled extensions list
        let mut ext_cstrings: Vec<CString> = Vec::new();
        if has_coopmat {
            ext_cstrings.push(CString::new("VK_KHR_cooperative_matrix").unwrap());
        }
        if has_external_memory_host {
            ext_cstrings.push(CString::new("VK_EXT_external_memory_host").unwrap());
        }
        // Note: VK_KHR_shader_bfloat16 / VK_EXT_shader_float8 can be enabled if needed once shaders use them
        let ext_ptrs: Vec<*const std::ffi::c_char> = ext_cstrings.iter().map(|c| c.as_ptr()).collect();

        // Query supported Vulkan 1.1 / 1.2 / 1.3 features
        let mut avail_11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut avail_12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut avail_13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut avail_cm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut avail_f2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut avail_11)
            .push_next(&mut avail_12)
            .push_next(&mut avail_13);
        if has_coopmat {
            avail_f2 = avail_f2.push_next(&mut avail_cm);
        }
        unsafe { instance.get_physical_device_features2(physical_device, &mut avail_f2) };
        let avail_core = avail_f2.features;
        let _ = avail_f2;

        let mut feat_11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(avail_11.storage_buffer16_bit_access != 0)
            .uniform_and_storage_buffer16_bit_access(
                avail_11.uniform_and_storage_buffer16_bit_access != 0,
            );
        let mut feat_12 = vk::PhysicalDeviceVulkan12Features::default()
            .storage_buffer8_bit_access(avail_12.storage_buffer8_bit_access != 0)
            .uniform_and_storage_buffer8_bit_access(
                avail_12.uniform_and_storage_buffer8_bit_access != 0,
            )
            .shader_float16(avail_12.shader_float16 != 0)
            .shader_int8(avail_12.shader_int8 != 0)
            .buffer_device_address(avail_12.buffer_device_address != 0)
            .scalar_block_layout(avail_12.scalar_block_layout != 0)
            .vulkan_memory_model(avail_12.vulkan_memory_model != 0)
            .vulkan_memory_model_device_scope(avail_12.vulkan_memory_model_device_scope != 0);
        let mut feat_13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(avail_13.synchronization2 != 0)
            .maintenance4(avail_13.maintenance4 != 0);
        let mut feat_cm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
            .cooperative_matrix(has_coopmat && avail_cm.cooperative_matrix != 0);

        let core_features = vk::PhysicalDeviceFeatures::default()
            .shader_int64(avail_core.shader_int64 != 0)
            .shader_int16(avail_core.shader_int16 != 0);

        let queue_prio = [1.0f32];
        let queue_ci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&queue_prio)];

        let mut dev_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_ci)
            .enabled_extension_names(&ext_ptrs)
            .enabled_features(&core_features)
            .push_next(&mut feat_11)
            .push_next(&mut feat_12)
            .push_next(&mut feat_13);
        if has_coopmat && avail_cm.cooperative_matrix != 0 {
            dev_ci = dev_ci.push_next(&mut feat_cm);
        }

        let device = unsafe { instance.create_device(physical_device, &dev_ci, None) }
            .map_err(|e| format!("vkCreateDevice failed: {e:?}"))?;
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let pool_ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let cmd_pool = unsafe { device.create_command_pool(&pool_ci, None) }
            .map_err(|e| format!("create_command_pool: {e:?}"))?;

        // Shared push-constant-only pipeline layout (128 bytes, ZERO descriptor sets!)
        let pc_size = props.limits.max_push_constants_size.min(128);
        let pc_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(pc_size)];
        let pl_ci = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc_range);
        let pipeline_layout = unsafe { device.create_pipeline_layout(&pl_ci, None) }
            .map_err(|e| format!("create_pipeline_layout: {e:?}"))?;

        let caps = DeviceCaps {
            device_name,
            driver_name,
            api_version: props.api_version,
            subgroup_size: subgroup_props.subgroup_size,
            max_compute_shared_memory_size: props.limits.max_compute_shared_memory_size,
            max_push_constants_size: props.limits.max_push_constants_size,
            max_workgroup_invocations: props.limits.max_compute_work_group_invocations,
            device_local_heap_bytes,
            unified_mem_type_index,
            has_coopmat: has_coopmat && avail_cm.cooperative_matrix != 0,
            has_bfloat16,
            has_float8,
            has_external_memory_host,
            min_imported_host_pointer_alignment: host_mem_props.min_imported_host_pointer_alignment,
            coopmat_shapes,
            timestamp_period_ns: props.limits.timestamp_period,
        };

        Ok(Arc::new(VkContext {
            _entry: entry,
            instance,
            physical_device,
            device,
            queue_family_index,
            queue,
            cmd_pool,
            pipeline_layout,
            caps,
        }))
    }

    /// Allocate a persistently-mapped unified memory buffer with a 64-bit BDA GPU pointer.
    pub fn alloc_buffer(self: &Arc<Self>, size: usize) -> Result<UnifiedBuffer, String> {
        let alloc_size = size.max(256) as u64;
        let buf_ci = vk::BufferCreateInfo::default()
            .size(alloc_size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let buffer = unsafe { self.device.create_buffer(&buf_ci, None) }
            .map_err(|e| format!("create_buffer({alloc_size}): {e:?}"))?;

        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let mem_props = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical_device)
        };
        let wanted_cached = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let wanted = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mem_type = (0..mem_props.memory_type_count)
            .find(|&i| {
                (req.memory_type_bits & (1 << i)) != 0
                    && mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(wanted_cached)
            })
            .or_else(|| {
                (0..mem_props.memory_type_count).find(|&i| {
                    (req.memory_type_bits & (1 << i)) != 0
                        && mem_props.memory_types[i as usize]
                            .property_flags
                            .contains(wanted)
                })
            })
            .or_else(|| {
                let fallback =
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
                (0..mem_props.memory_type_count).find(|&i| {
                    (req.memory_type_bits & (1 << i)) != 0
                        && mem_props.memory_types[i as usize]
                            .property_flags
                            .contains(fallback)
                })
            })
            .ok_or_else(|| "No suitable memory type for buffer".to_string())?;

        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type)
            .push_next(&mut flags_info);

        let memory = unsafe { self.device.allocate_memory(&alloc_info, None) }.map_err(|e| {
            unsafe { self.device.destroy_buffer(buffer, None) };
            format!("allocate_memory({} MiB) failed: {e:?} (try HK_SYSMEM=24G on Borealis)", req.size >> 20)
        })?;

        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|e| format!("bind_buffer_memory: {e:?}"))?;

        let mapped = unsafe { self.device.map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty()) }
            .map_err(|e| format!("map_memory: {e:?}"))? as *mut u8;

        let addr_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let device_addr = unsafe { self.device.get_buffer_device_address(&addr_info) };

        Ok(UnifiedBuffer {
            ctx: Arc::clone(self),
            buffer,
            memory,
            mapped,
            size: alloc_size as usize,
            device_addr,
        })
    }

    /// Build a compute pipeline from SPIR-V bytes and optional 32-bit specialization constants.
    pub fn create_pipeline(
        self: &Arc<Self>,
        spv_bytes: &[u8],
        spec_u32: &[(u32, u32)],
    ) -> Result<ComputePipeline, String> {
        if !spv_bytes.len().is_multiple_of(4) {
            return Err("SPIR-V length not multiple of 4".into());
        }
        let words: Vec<u32> = spv_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();

        let mod_ci = vk::ShaderModuleCreateInfo::default().code(&words);
        let module = unsafe { self.device.create_shader_module(&mod_ci, None) }
            .map_err(|e| format!("create_shader_module: {e:?}"))?;

        let entry_name = CString::new("main").unwrap();
        let mut map_entries = Vec::with_capacity(spec_u32.len());
        let mut spec_data = Vec::with_capacity(spec_u32.len() * 4);
        for (idx, &(const_id, val)) in spec_u32.iter().enumerate() {
            map_entries.push(vk::SpecializationMapEntry {
                constant_id: const_id,
                offset: (idx * 4) as u32,
                size: 4,
            });
            spec_data.extend_from_slice(&val.to_le_bytes());
        }
        let spec_info = vk::SpecializationInfo::default()
            .map_entries(&map_entries)
            .data(&spec_data);

        let mut stage_ci = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry_name);
        if !spec_u32.is_empty() {
            stage_ci = stage_ci.specialization_info(&spec_info);
        }

        let pipe_ci = [vk::ComputePipelineCreateInfo::default()
            .stage(stage_ci)
            .layout(self.pipeline_layout)];
        let pipelines = unsafe {
            self.device
                .create_compute_pipelines(vk::PipelineCache::null(), &pipe_ci, None)
        }
        .map_err(|(_, e)| {
            unsafe { self.device.destroy_shader_module(module, None) };
            format!("create_compute_pipelines: {e:?}")
        })?;

        unsafe { self.device.destroy_shader_module(module, None) };
        Ok(ComputePipeline {
            ctx: Arc::clone(self),
            pipeline: pipelines[0],
        })
    }

    pub fn new_cmd_runner(self: &Arc<Self>) -> Result<CmdRunner, String> {
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { self.device.allocate_command_buffers(&alloc_ci) }
            .map_err(|e| format!("allocate_command_buffers: {e:?}"))?[0];
        let fence = unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .map_err(|e| format!("create_fence: {e:?}"))?;
        let qp_ci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2);
        let query_pool = unsafe { self.device.create_query_pool(&qp_ci, None) }.ok();

        Ok(CmdRunner {
            ctx: Arc::clone(self),
            cmd,
            fence,
            query_pool,
        })
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_pipeline_layout(self.pipeline_layout, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

pub struct UnifiedBuffer {
    ctx: Arc<VkContext>,
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    mapped: *mut u8,
    pub size: usize,
    pub device_addr: u64,
}

unsafe impl Send for UnifiedBuffer {}
unsafe impl Sync for UnifiedBuffer {}

impl UnifiedBuffer {
    #[inline]
    pub fn addr(&self) -> u64 {
        self.device_addr
    }

    #[inline]
    pub fn addr_at(&self, byte_offset: usize) -> u64 {
        self.device_addr + byte_offset as u64
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.mapped, self.size) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.mapped, self.size) }
    }

    #[inline]
    pub fn as_f32_slice(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.mapped as *const f32, self.size / 4) }
    }

    #[inline]
    pub fn as_f32_mut_slice(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.mapped as *mut f32, self.size / 4) }
    }

    #[inline]
    pub fn as_u16_slice(&self) -> &[u16] {
        unsafe { std::slice::from_raw_parts(self.mapped as *const u16, self.size / 2) }
    }

    #[inline]
    pub fn as_u16_mut_slice(&mut self) -> &mut [u16] {
        unsafe { std::slice::from_raw_parts_mut(self.mapped as *mut u16, self.size / 2) }
    }

    pub fn zero(&mut self) {
        unsafe { ptr::write_bytes(self.mapped, 0, self.size) };
    }
}

impl Drop for UnifiedBuffer {
    fn drop(&mut self) {
        unsafe {
            self.ctx.device.unmap_memory(self.memory);
            self.ctx.device.destroy_buffer(self.buffer, None);
            self.ctx.device.free_memory(self.memory, None);
        }
    }
}

pub struct ComputePipeline {
    ctx: Arc<VkContext>,
    pub pipeline: vk::Pipeline,
}

impl Drop for ComputePipeline {
    fn drop(&mut self) {
        unsafe {
            self.ctx.device.destroy_pipeline(self.pipeline, None);
        }
    }
}

/// Reusable single-command-buffer batch recorder for zero-overhead per-token execution.
pub struct CmdRunner {
    ctx: Arc<VkContext>,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    query_pool: Option<vk::QueryPool>,
}

impl CmdRunner {
    pub fn begin(&self) -> Result<(), String> {
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {e:?}"))?;
            let begin_ci = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.ctx
                .device
                .begin_command_buffer(self.cmd, &begin_ci)
                .map_err(|e| format!("begin_command_buffer: {e:?}"))?;
            if let Some(qp) = self.query_pool {
                self.ctx.device.cmd_reset_query_pool(self.cmd, qp, 0, 2);
                self.ctx.device.cmd_write_timestamp(
                    self.cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    qp,
                    0,
                );
            }
        }
        Ok(())
    }

    #[inline]
    pub fn dispatch<T: bytemuck::Pod>(
        &self,
        pipe: &ComputePipeline,
        push: &T,
        gx: u32,
        gy: u32,
        gz: u32,
    ) {
        unsafe {
            self.ctx.device.cmd_bind_pipeline(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipe.pipeline,
            );
            self.ctx.device.cmd_push_constants(
                self.cmd,
                self.ctx.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(push),
            );
            self.ctx.device.cmd_dispatch(self.cmd, gx, gy, gz);
        }
    }

    /// Compute-to-compute global memory barrier (safe for pure BDA without descriptors on Borealis).
    #[inline]
    pub fn barrier(&self) {
        let mem_barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        let dep = vk::DependencyInfo::default().memory_barriers(&mem_barrier);
        unsafe {
            self.ctx.device.cmd_pipeline_barrier2(self.cmd, &dep);
        }
    }

    /// End recording and submit asynchronously (pair with `wait_fence()` to overlap CPU/AMX work!).
    pub fn submit_async(&self) -> Result<std::time::Instant, String> {
        unsafe {
            if let Some(qp) = self.query_pool {
                self.ctx.device.cmd_write_timestamp(
                    self.cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    qp,
                    1,
                );
            }
            self.ctx
                .device
                .end_command_buffer(self.cmd)
                .map_err(|e| format!("end_command_buffer: {e:?}"))?;
            self.ctx
                .device
                .reset_fences(&[self.fence])
                .map_err(|e| format!("reset_fences: {e:?}"))?;

            let cmds = [self.cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            let t0 = std::time::Instant::now();
            self.ctx
                .device
                .queue_submit(self.ctx.queue, &submit, self.fence)
                .map_err(|e| format!("queue_submit: {e:?}"))?;
            Ok(t0)
        }
    }

    /// Wait for the in-flight `submit_async()` command buffer and return `(wall_secs, gpu_secs_opt)`.
    pub fn wait_fence(&self, t0: std::time::Instant) -> Result<(f64, Option<f64>), String> {
        unsafe {
            self.ctx
                .device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| format!("wait_for_fences: {e:?}"))?;
            let wall = t0.elapsed().as_secs_f64();

            let gpu = if let Some(qp) = self.query_pool {
                let mut ts = [0u64; 2];
                if self
                    .ctx
                    .device
                    .get_query_pool_results(qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64)
                    .is_ok()
                    && ts[1] > ts[0]
                {
                    Some(((ts[1] - ts[0]) as f64) * (self.ctx.caps.timestamp_period_ns as f64) * 1e-9)
                } else {
                    None
                }
            } else {
                None
            };
            Ok((wall, gpu))
        }
    }

    /// End recording, submit once, wait on fence, and return `(wall_secs, gpu_secs_opt)`.
    pub fn submit_and_wait(&self) -> Result<(f64, Option<f64>), String> {
        let t0 = self.submit_async()?;
        self.wait_fence(t0)
    }
}

impl Drop for CmdRunner {
    fn drop(&mut self) {
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            if let Some(qp) = self.query_pool {
                self.ctx.device.destroy_query_pool(qp, None);
            }
            self.ctx.device.destroy_fence(self.fence, None);
            self.ctx.device.free_command_buffers(self.ctx.cmd_pool, &[self.cmd]);
        }
    }
}
