//! Native bindings for the WebGPU spec — closes #571.
//!
//! [WebGPU][webgpu] is the modern, low-level GPU API the W3C
//! standardised for the web. This crate exposes a spec-faithful subset
//! to the [Perry TypeScript-to-native compiler][perry] so shaders +
//! pipelines authored against the browser API run unmodified under
//! Perry. Backed by [`wgpu`][wgpu] — the canonical native
//! implementation of the spec.
//!
//! [webgpu]: https://www.w3.org/TR/webgpu/
//! [perry]:  https://github.com/PerryTS/perry
//! [wgpu]:   https://github.com/gfx-rs/wgpu
//!
//! # Status
//!
//! - **v0.1.0** — adapter / device / queue, buffer, shader module,
//!   bind-group-layout, pipeline-layout, bind-group, compute pipeline,
//!   command encoder, compute pass encoder, command buffer, queue
//!   submit / write_buffer / on_submitted_work_done, buffer
//!   map_async / get_mapped_range / unmap. Enough to run a hello-world
//!   compute shader end-to-end and read the result back.
//!
//! Followups (own issue):
//!
//! - **v0.2.0** — render pipeline + render pass + textures + samplers
//!   + queue.writeTexture (the second hello-triangle acceptance test).
//! - **v0.3.0** — error scopes (`pushErrorScope` / `popErrorScope`),
//!   `GPUQuerySet`, surface presentation (`GPUSurface`).
//! - **v0.4.0** — `createRenderPipelineAsync` /
//!   `createComputePipelineAsync` (the sync-call variants ship in
//!   v0.1.0; the async variants are scaffolded but not load-bearing).
//! - **v0.5.0** — on-screen surface (`GPUSurface` / `GPUCanvasContext`):
//!   `requestSurface` / `surfaceFromNativeView` / `configure` /
//!   `getCurrentTexture` / `present`, embedded into a perry-ui window
//!   via its `embedNativeView` seam. macOS verified; other platforms
//!   adopt a host-created view (see the "On-screen surface" section
//!   in the README). Closes the issue's "on-screen canvas" carve-out.
//!
//! # Why a JSON-string descriptor channel
//!
//! WebGPU descriptor objects (`GPUBufferDescriptor`,
//! `GPUBindGroupLayoutDescriptor`, `GPUComputePipelineDescriptor`, …)
//! are deeply nested with many optional fields. Rather than exploding
//! each descriptor into a wide function-arg list, the TS side calls
//! `JSON.stringify(descriptor)` and we [`serde_json`]-deserialize on
//! the Rust side. This keeps the FFI surface small (one descriptor
//! JSON string + a few handles per call) and the TS surface obvious:
//! the object literal is the argument exactly as written in the spec.
//!
//! Handles inside descriptors (e.g. `bindGroupLayout` references in a
//! `GPUPipelineLayoutDescriptor`) round-trip as JS numbers — the
//! Perry-side wrapper just passes the handle through `JSON.stringify`
//! and we look the typed pointer up via [`with_handle`] on the way in.

use perry_ffi::{
    drop_handle, register_handle, spawn_blocking, take_handle, with_handle,
    BufferHeader, Handle, JsPromise, JsValue, Promise, StringHeader,
};

use parking_lot::Mutex;
use serde::Deserialize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
// bgpu, imported under the name `wgpu` (Cargo.toml): its API follows wgpu 29.
use wgpu::{
    Adapter, BindGroup, BindGroupLayout, Buffer, CommandBuffer, CommandEncoder, ComputePipeline,
    Device, Instance, MapMode, PipelineLayout, Queue, ShaderModule,
};

// ─── Helpers ────────────────────────────────────────────────────────

fn instance() -> &'static Instance {
    static INSTANCE: OnceLock<Instance> = OnceLock::new();
    INSTANCE.get_or_init(|| Instance::new(wgpu::InstanceDescriptor::new_without_display_handle()))
}

unsafe fn read_str(ptr: *const StringHeader) -> Option<String> {
    let handle = perry_ffi::JsString::from_raw(ptr as *mut StringHeader);
    perry_ffi::read_string(handle).map(String::from)
}

fn alloc_str_value(s: &str) -> JsValue {
    JsValue::from_string_ptr(perry_ffi::alloc_string(s).as_raw())
}

/// A copy of `bytes` as a JS `Uint8Array`. perry-ffi's bytes values carry
/// their own tag: re-boxing the cell's pointer as an object (as this did
/// before) gives JS a plain object with no elements.
fn alloc_buffer_value(bytes: &[u8]) -> JsValue {
    perry_ffi::bytes::from_slice(perry_ffi::bytes::Brand::Uint8Array, bytes)
}

/// Reject a promise with `prefix: <serde_json::Error>` and bail.
/// v0.1 sync-create paths return `0` on JSON errors instead — wgpu
/// surfaces the resulting "invalid handle" via the device error scope,
/// which is the spec-correct path. Kept around for v0.2 async paths.
#[allow(dead_code)]
fn reject_json_err(promise: JsPromise, prefix: &str, e: serde_json::Error) {
    promise.reject_string(&format!("{}: bad descriptor JSON: {}", prefix, e));
}

// ─── Wrapper structs for the handle registry ────────────────────────
//
// Each WebGPU object type lives in its own wrapper so the registry's
// `with_handle::<T, _, _>(handle, …)` downcast is unambiguous. The
// inner type is the corresponding wgpu native object, which owns its
// own GPU resources and drops them when the wrapper drops.

pub struct WGPUAdapter(pub Adapter);
/// The device, and the error scopes pushed on it. bgpu's
/// `push_error_scope` returns a guard that is popped by value, where
/// WebGPU pushes and pops by two separate calls; the guards wait here
/// between the two. bgpu's scopes are per device and per thread: push
/// and pop run on the JS thread, and the async pipeline calls carry them
/// to their worker (`carry_error_scopes`).
pub struct WGPUDevice(pub Device, pub Mutex<Vec<wgpu::ErrorScope>>, pub std::sync::Arc<Lost>);

/// `device.lost`: why the device was lost, once it is, and the promises
/// waiting to hear it.
#[derive(Default)]
pub struct Lost(Mutex<LostState>);

/// One lock for both, so a `deviceLost` call cannot check before the loss
/// and wait after it: `tell` runs on whichever thread polls the device.
#[derive(Default)]
struct LostState {
    info: Option<String>,
    waiting: Vec<JsPromise>,
}

impl Lost {
    /// The device is lost: settle every waiting promise, and keep the
    /// answer for later ones.
    fn tell(&self, reason: wgpu::DeviceLostReason, message: String) {
        let reason = match reason {
            wgpu::DeviceLostReason::Destroyed => "destroyed",
            _ => "unknown",
        };
        let json = format!(
            "{{\"reason\":\"{reason}\",\"message\":{}}}",
            serde_json::to_string(&message).unwrap_or_else(|_| "\"\"".into())
        );
        let waiting = {
            let mut state = self.0.lock();
            state.info = Some(json.clone());
            std::mem::take(&mut state.waiting)
        };
        for promise in waiting {
            let json = json.clone();
            promise.resolve_with(move || alloc_str_value(&json));
        }
    }
}
/// The queue carries its parent device's handle so
/// `queueOnSubmittedWorkDone` can poll the right device — the spec
/// semantics ("resolve when all submitted work has finished") need a
/// poll loop on the device, and the bare `wgpu::Queue` doesn't carry
/// a back-pointer to its device.
pub struct WGPUQueue {
    pub queue: Queue,
    pub device_handle: Handle,
    pub pace: std::sync::Arc<Pace>,
}

/// Submissions that may be unfinished before `submit` waits for the oldest.
/// Each holds at least a 1 MB staging block if it carries a `writeBuffer`, so
/// a program that outruns the GPU would otherwise grow without bound.
const MAX_IN_FLIGHT: u64 = 8;
/// A wait in `submit` ends after this even if nothing finished: a hung GPU
/// must not hang the program.
const MAX_SUBMIT_WAIT: std::time::Duration = std::time::Duration::from_secs(5);
/// How long nothing is submitted before the collector looks for finished work.
const COLLECT_AFTER: std::time::Duration = std::time::Duration::from_millis(50);

/// Counts a queue's submissions and frees the finished ones. bgpu frees what a
/// submission held only in a later submit or poll, so without the collector
/// thread the last ones would stay for as long as the program idles.
///
/// Both waits look with `PollType::Poll` instead of blocking on a submission:
/// another thread's poll may recycle the fence a blocking wait is on (Vulkan).
pub struct Pace {
    device: Device,
    sent: AtomicU64,
    done: std::sync::Arc<AtomicU64>,
    collector: std::sync::OnceLock<Option<std::sync::mpsc::SyncSender<()>>>,
}

impl Pace {
    fn new(device: Device) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            device,
            sent: AtomicU64::new(0),
            done: Default::default(),
            collector: Default::default(),
        })
    }

    fn in_flight(&self) -> u64 {
        let done = self.done.load(Ordering::Acquire);
        self.sent.load(Ordering::Acquire).saturating_sub(done)
    }

    fn look(&self) {
        // The collector thread has no pool of its own.
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        objc2::rc::autoreleasepool(|_| {
            let _ = self.device.poll(wgpu::PollType::Poll);
        });
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        let _ = self.device.poll(wgpu::PollType::Poll);
    }

    /// Right after a submit to `queue`, outside any `with_handle`.
    fn submitted(self: &std::sync::Arc<Self>, queue: &Queue) {
        self.sent.fetch_add(1, Ordering::AcqRel);
        let done = self.done.clone();
        queue.on_submitted_work_done(move || {
            done.fetch_add(1, Ordering::AcqRel);
        });

        let start = std::time::Instant::now();
        while self.in_flight() > MAX_IN_FLIGHT {
            self.look();
            if self.in_flight() <= MAX_IN_FLIGHT || start.elapsed() > MAX_SUBMIT_WAIT {
                break;
            }
            std::thread::sleep(std::time::Duration::from_micros(100));
        }

        if let Some(wake) = self.collector.get_or_init(|| self.start_collector()) {
            // Full: it is awake or about to be.
            let _ = wake.try_send(());
        }
    }

    /// Asleep until something is submitted. It holds the pace weakly, and ends
    /// when the queue is gone.
    fn start_collector(self: &std::sync::Arc<Self>) -> Option<std::sync::mpsc::SyncSender<()>> {
        let (wake, woken) = std::sync::mpsc::sync_channel::<()>(1);
        let pace = std::sync::Arc::downgrade(self);
        let run = move || {
            while woken.recv().is_ok() {
                let mut seen = None;
                loop {
                    std::thread::sleep(COLLECT_AFTER);
                    let Some(pace) = pace.upgrade() else { return };
                    let sent = pace.sent.load(Ordering::Acquire);
                    // Still submitting: each submit frees what is finished.
                    if seen.replace(sent) != Some(sent) {
                        continue;
                    }
                    guarded((), || pace.look());
                    if pace.in_flight() == 0 {
                        break;
                    }
                }
            }
        };
        let thread = std::thread::Builder::new().name("webgpu-collect".into());
        thread.spawn(run).ok().map(|_| wake)
    }
}
/// The buffer, and the handle of the device that made it, which
/// `mapAsync` polls: bgpu calls a mapping back from a device poll.
pub struct WGPUBuffer(pub Buffer, pub Handle);
pub struct WGPUShaderModule(pub ShaderModule);
pub struct WGPUBindGroupLayout(pub BindGroupLayout);
pub struct WGPUPipelineLayout(pub PipelineLayout);
pub struct WGPUBindGroup(pub BindGroup);
pub struct WGPUComputePipeline(pub ComputePipeline);
pub struct WGPURenderPipeline(pub wgpu::RenderPipeline);
/// The encoder, and its device, which reports the errors of calls on it.
/// WebGPU locks the encoder while a pass is open: the pass then owns it
/// (bgpu's owned passes, `into_render_pass` / `into_compute_pass`) and
/// gives it back at `end`.
pub struct WGPUCommandEncoder(pub Mutex<EncoderSlot>, pub Device);

pub enum EncoderSlot {
    /// Takes commands.
    Open(CommandEncoder),
    /// A pass owns the encoder. `misused`: a call came while it was
    /// locked, so the encoder is invalid when the pass gives it back.
    Locked { misused: bool },
    /// Invalid (WebGPU): `finish` fails.
    Invalid,
    /// `finish` has run.
    Finished,
}

impl WGPUCommandEncoder {
    /// The encoder for `call`, or `None` after reporting why it cannot
    /// take one: a pass has it locked (which also invalidates it, as
    /// WebGPU says), or it has finished. Calls on an invalid encoder are
    /// dropped quietly; `finish` reports it.
    fn open<'a>(&self, slot: &'a mut EncoderSlot, call: &str) -> Option<&'a mut CommandEncoder> {
        match slot {
            EncoderSlot::Open(encoder) => return Some(encoder),
            EncoderSlot::Locked { misused } => {
                *misused = true;
                self.1.report_validation_error(format!(
                    "{call}: the command encoder is locked while a pass is open"
                ));
            }
            EncoderSlot::Finished => self
                .1
                .report_validation_error(format!("{call}: the command encoder has finished")),
            EncoderSlot::Invalid => {}
        }
        None
    }

    /// The encoder for a pass to own, leaving the slot locked; or `None`
    /// after reporting, as `open`.
    /// A command the binding refuses: a validation error, and the encoder
    /// is invalid from here on, so its finish gives no command buffer.
    fn invalidate(&self, slot: &mut EncoderSlot, why: String) {
        self.1.report_validation_error(why);
        if matches!(slot, EncoderSlot::Locked { .. }) {
            *slot = EncoderSlot::Locked { misused: true };
        } else if matches!(slot, EncoderSlot::Open(_)) {
            *slot = EncoderSlot::Invalid;
        }
    }

    fn take_for_pass(&self, slot: &mut EncoderSlot, call: &str) -> Option<CommandEncoder> {
        if !matches!(slot, EncoderSlot::Open(_)) {
            self.open(slot, call);
            return None;
        }
        match std::mem::replace(slot, EncoderSlot::Locked { misused: false }) {
            EncoderSlot::Open(encoder) => Some(encoder),
            _ => unreachable!(),
        }
    }

    /// The encoder back from an ended pass (`None`: the pass panicked and
    /// took it along). Invalid if it was misused while locked.
    fn give_back(&self, slot: &mut EncoderSlot, encoder: Option<CommandEncoder>) {
        *slot = match (std::mem::replace(slot, EncoderSlot::Invalid), encoder) {
            (EncoderSlot::Locked { misused: false }, Some(encoder)) => EncoderSlot::Open(encoder),
            _ => EncoderSlot::Invalid,
        };
    }
}

/// A pass between `begin*Pass` and `end`: bgpu's owned pass, which holds
/// the encoder, and the encoder's handle to give it back to.
pub struct LivePass<P> {
    encoder_handle: Handle,
    pass: P,
}

/// A compute pass between `beginComputePass` and `end`.
pub struct WGPUComputePass(pub Mutex<Option<LivePass<wgpu::OwnedComputePass>>>);
/// A render pass between `beginRenderPass` and `end`.
pub struct WGPURenderPass(pub Mutex<Option<LivePass<wgpu::OwnedRenderPass>>>);

impl LivePass<wgpu::OwnedComputePass> {
    fn record(&mut self, command: ComputeCommand) {
        guarded((), || self.pass.with(|pass| apply_compute(pass, &command)));
    }
}

impl LivePass<wgpu::OwnedRenderPass> {
    fn record(&mut self, command: RenderCommand) {
        guarded((), || self.pass.with(|pass| apply_render(pass, &command)));
    }
}

fn apply_compute(pass: &mut wgpu::ComputePass<'_>, command: &ComputeCommand) {
    match command {
        ComputeCommand::SetPipeline(p) => pass.set_pipeline(p),
        ComputeCommand::SetBindGroup(i, g, offsets) => pass.set_bind_group(*i, g, offsets),
        ComputeCommand::Dispatch(x, y, z) => pass.dispatch_workgroups(*x, *y, *z),
        ComputeCommand::DispatchIndirect(b, at) => pass.dispatch_workgroups_indirect(b, *at),
    }
}

fn apply_render(pass: &mut wgpu::RenderPass<'_>, command: &RenderCommand) {
    match command {
        RenderCommand::SetPipeline(p) => pass.set_pipeline(p),
        RenderCommand::SetBindGroup(i, g, offsets) => pass.set_bind_group(*i, g, offsets),
        RenderCommand::SetVertexBuffer(slot, b, off, size) => {
            pass.set_vertex_buffer(*slot, buffer_part(b, *off, *size))
        }
        RenderCommand::SetIndexBuffer(b, format, off, size) => {
            pass.set_index_buffer(buffer_part(b, *off, *size), *format)
        }
        RenderCommand::Draw(v, i) => pass.draw(v.clone(), i.clone()),
        RenderCommand::DrawIndexed(ix, base, i) => pass.draw_indexed(ix.clone(), *base, i.clone()),
        RenderCommand::DrawIndirect(b, at) => pass.draw_indirect(b, *at),
        RenderCommand::DrawIndexedIndirect(b, at) => pass.draw_indexed_indirect(b, *at),
        RenderCommand::SetViewport([x, y, w, h, near, far]) => {
            pass.set_viewport(*x, *y, *w, *h, *near, *far)
        }
        RenderCommand::SetScissorRect(x, y, w, h) => pass.set_scissor_rect(*x, *y, *w, *h),
        RenderCommand::SetStencilReference(reference) => pass.set_stencil_reference(*reference),
        RenderCommand::SetBlendConstant(colour) => pass.set_blend_constant(*colour),
        RenderCommand::BeginOcclusionQuery(index) => pass.begin_occlusion_query(*index),
        RenderCommand::EndOcclusionQuery => pass.end_occlusion_query(),
    }
}

enum ComputeCommand {
    SetPipeline(ComputePipeline),
    SetBindGroup(u32, BindGroup, Vec<u32>),
    Dispatch(u32, u32, u32),
    DispatchIndirect(Buffer, u64),
}

/// View, load, store, the resolve target if any, and the slice of a 3D view.
type ColorRecording = (
    wgpu::TextureView,
    wgpu::LoadOp<wgpu::Color>,
    wgpu::StoreOp,
    Option<wgpu::TextureView>,
    Option<u32>,
);

/// View, depth load and store, and the stencil's if the pass says them.
type DepthRecording = (
    wgpu::TextureView,
    wgpu::LoadOp<f32>,
    wgpu::StoreOp,
    Option<(wgpu::LoadOp<u32>, wgpu::StoreOp)>,
    // `depthReadOnly`, `stencilReadOnly`.
    (bool, bool),
);

enum RenderCommand {
    SetPipeline(wgpu::RenderPipeline),
    SetBindGroup(u32, BindGroup, Vec<u32>),
    SetVertexBuffer(u32, Buffer, u64, u64),
    SetIndexBuffer(Buffer, wgpu::IndexFormat, u64, u64),
    Draw(std::ops::Range<u32>, std::ops::Range<u32>),
    DrawIndexed(std::ops::Range<u32>, i32, std::ops::Range<u32>),
    DrawIndirect(Buffer, u64),
    DrawIndexedIndirect(Buffer, u64),
    SetViewport([f32; 6]),
    SetScissorRect(u32, u32, u32, u32),
    SetStencilReference(u32),
    SetBlendConstant(wgpu::Color),
    BeginOcclusionQuery(u32),
    EndOcclusionQuery,
}

/// A part of a buffer: `size == 0` means to its end, as the binding's
/// FFI does.
fn buffer_part(buffer: &Buffer, offset: u64, size: u64) -> wgpu::BufferSlice<'_> {
    if size == 0 {
        buffer.slice(offset..)
    } else {
        buffer.slice(offset..offset + size)
    }
}

/// Calls into bgpu behind a panic guard. bgpu reports an error that no
/// error scope catches with a panic, and it checks some misuse with
/// `assert!`. Unwinding out of an `extern "C"` function aborts the
/// process, so each entry point that reaches bgpu runs here instead: the
/// panic's message is printed (by the panic hook) and the call returns
/// `fallback`, which is `0`, the invalid handle, for the calls that create.
fn guarded<R>(fallback: R, f: impl FnOnce() -> R) -> R {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(fallback)
}

/// Creates a pipeline for `create*PipelineAsync`, on the worker. As the
/// spec says, a validation or internal error rejects the promise (a
/// `GPUPipelineError`) and does not reach the program's error scopes: the
/// work runs inside scopes of its own, and the first error is the reason.
fn create_or_reason<P>(device: &Device, create: impl FnOnce() -> P) -> Result<P, String> {
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let made = guarded(None, || Some(create()));
    // Innermost first: popping an outer scope drops the ones inside it.
    let internal = pollster::block_on(internal.pop());
    let validation = pollster::block_on(validation.pop());
    match (validation, internal) {
        (Some(e), _) => Err(format!("GPUPipelineError (validation): {e}")),
        (None, Some(e)) => Err(format!("GPUPipelineError (internal): {e}")),
        (None, None) => made.ok_or_else(|| "GPUPipelineError: pipeline creation failed".into()),
    }
}


/// A new object made inside a [`with_handle`] lookup, to register once the
/// lookup has returned. perry-ffi's `with_handle` keeps the handle table's
/// shard locked while its closure runs, and `register_handle` writes to the
/// same table: registering inside the closure hangs whenever the new id
/// falls in the parent's shard (on a 4-core machine, within a few objects).
struct Made(Box<dyn FnOnce() -> Handle>);

fn made<T: 'static + Send + Sync>(value: T) -> Option<Made> {
    Some(Made(Box::new(move || register_handle(value))))
}

/// Registers what a lookup made: `0` if the parent handle is no live
/// object, or nothing was made.
fn register_made(made: Option<Option<Made>>) -> Handle {
    made.flatten().map_or(0, |m| (m.0)())
}

/// The commands, and the handle of the encoder that recorded them: `submit`
/// drops both handles. Until then the finished encoder stays, so using it
/// again is still reported.
pub struct WGPUCommandBuffer(pub Mutex<Option<CommandBuffer>>, pub Handle);
/// A texture and its device, to report errors in calls that name only
/// the texture (`createView`).
pub struct WGPUTexture(pub wgpu::Texture, pub Device);
pub struct WGPUTextureView(pub wgpu::TextureView);
pub struct WGPUSampler(pub wgpu::Sampler);
/// A query set and how many queries it holds.
pub struct WGPUQuerySet(pub wgpu::QuerySet, pub u32);

// ════════════════════════════════════════════════════════════════════
// Adapter / Device / Queue
// ════════════════════════════════════════════════════════════════════

/// `navigator.gpu.requestAdapter() -> Promise<GPUAdapter | null>` —
/// requests a default adapter (high-performance, fallback allowed).
///
/// `surface_handle` is a native spec-extra (#5812 item 3): pass a surface
/// handle to pick an adapter compatible with it, or `0` for none. On
/// d3d12 / vulkan the adapter must be surface-compatible or a later
/// `surface.configure` fails; Metal ignores it. The idiomatic native
/// order is therefore surface-first: wrap the view with
/// `surfaceFromNativeView`, then `requestAdapter(surface)`.
///
/// Resolves to a numeric adapter handle, or rejects if no adapter is
/// available. The spec returns `null` when no adapter is found; we
/// reject instead to make the failure surface in async error-handling
/// paths instead of silently returning `0`. TS-side wrappers can map
/// this to `null` if literal spec parity matters.
#[no_mangle]
pub extern "C" fn js_webgpu_request_adapter(surface: f64) -> *mut Promise {
    // A `jsvalue` in the manifest, not a handle: `requestAdapter(undefined)`
    // is how a program written for the browser passes "no options", and
    // perry refuses `undefined` for a handle or number parameter. A value
    // that is no number arrives as a NaN.
    let surface_handle: Handle = if surface.is_finite() { surface as Handle } else { 0 };
    let promise = JsPromise::new();
    let raw = promise.as_raw();

    spawn_blocking(move || match pick_adapter(surface_handle) {
        Some(h) => promise.resolve(JsValue::from_number(h as f64)),
        None => promise.reject_string("webgpu requestAdapter: no compatible adapter"),
    });
    raw
}

/// The adapter for `requestAdapter` and `requestAdapterJson`, registered, or None.
///
/// #5812 item 3 — pick the adapter against the target surface when one is
/// supplied (`surface_handle == 0` means none). On d3d12 / vulkan the
/// adapter (and the device requested from it) must be compatible with the
/// surface, or a later `surface.configure` fails with a "no queue family
/// supports presentation" error; Metal ignores this. Callers that already
/// hold a surface (the native pattern: create the view, wrap it, then
/// request the adapter) pass it here.
fn pick_adapter(surface_handle: Handle) -> Option<Handle> {
    let adapter = if surface_handle == 0 {
        pollster::block_on(instance().request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }))
        .ok()
    } else {
        with_handle::<WGPUSurface, _, _>(surface_handle, |s| {
            pollster::block_on(instance().request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: Some(&s.surface),
            }))
            .ok()
        })
        .flatten()
    };
    adapter.map(|a| register_handle(WGPUAdapter(a)))
}

/// `requestAdapter` without the promise, for a program that needs the GPU
/// while its modules load (a top-level `await` holds back only the modules
/// that import the awaiting one): `{"adapter": handle}`, or `{"error":
/// message}`.
#[no_mangle]
pub extern "C" fn js_webgpu_request_adapter_json(surface: f64) -> i64 {
    let surface_handle: Handle = if surface.is_finite() { surface as Handle } else { 0 };
    let json = match pick_adapter(surface_handle) {
        Some(h) => serde_json::json!({ "adapter": h }),
        None => serde_json::json!({ "error": "webgpu requestAdapter: no compatible adapter" }),
    };
    perry_ffi::alloc_string(&json.to_string()).as_raw() as i64
}

/// `adapter.requestDevice(descriptor?) -> Promise<GPUDevice>` — requests
/// a device from the adapter with default limits and the descriptor's
/// `requiredFeatures`. A feature the adapter lacks, or a name that is no
/// feature, rejects with a TypeError, as the spec says. Resolves with an
/// object `{ device, queue }` (numeric handles); the TS-side wrapper
/// destructures it onto the `GPUDevice.queue` property in one step,
/// which matches how browsers expose them (a `GPUDevice` always has
/// the same `queue` for its lifetime).
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_adapter_request_device(
    adapter_handle: Handle,
    descriptor_ptr: *const StringHeader,
) -> *mut Promise {
    let promise = JsPromise::new();
    let raw = promise.as_raw();
    let (required_features, required_limits) = match device_request(adapter_handle, read_str(descriptor_ptr)) {
        Ok(r) => r,
        Err(message) => {
            promise.reject_string(&message);
            return raw;
        }
    };
    spawn_blocking(move || match open_device(adapter_handle, required_features, required_limits) {
        Ok((dev_h, q_h)) => {
            // Pack as {device, queue}. The object is built on the main
            // thread: a JS object allocated here, on the worker, lands
            // in the worker's arena and reads back as `undefined`
            // fields (perry-ffi `JsPromise::resolve_with`).
            promise.resolve_with(move || unsafe {
                let keys = ["device", "queue"];
                let (packed, shape) = perry_ffi::build_object_shape(&keys);
                let obj = perry_ffi::js_object_alloc_with_shape(
                    shape,
                    keys.len() as u32,
                    packed.as_ptr(),
                    packed.len() as u32,
                );
                perry_ffi::js_object_set_field(obj, 0, JsValue::from_number(dev_h as f64));
                perry_ffi::js_object_set_field(obj, 1, JsValue::from_number(q_h as f64));
                JsValue::from_object_ptr(obj)
            });
        }
        Err(message) => promise.reject_string(&message),
    });
    raw
}

/// `adapterRequestDevice` without the promise (see `js_webgpu_request_adapter_json`):
/// `{"device": handle, "queue": handle}`, or `{"error": message}`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_adapter_request_device_json(
    adapter_handle: Handle,
    descriptor_ptr: *const StringHeader,
) -> i64 {
    let outcome = device_request(adapter_handle, read_str(descriptor_ptr))
        .and_then(|(features, limits)| open_device(adapter_handle, features, limits));
    let json = match outcome {
        Ok((dev_h, q_h)) => serde_json::json!({ "device": dev_h, "queue": q_h }),
        Err(message) => serde_json::json!({ "error": message }),
    };
    perry_ffi::alloc_string(&json.to_string()).as_raw() as i64
}

/// A device descriptor's features and limits, checked against the adapter: a
/// feature it lacks, or a name that is no feature, is a TypeError, as the spec says.
fn device_request(adapter_handle: Handle, json: Option<String>) -> Result<(wgpu::Features, wgpu::Limits), String> {
    #[derive(Deserialize, Default)]
    struct DeviceDescriptor {
        #[serde(rename = "requiredFeatures", default)]
        required_features: Vec<String>,
        #[serde(rename = "requiredLimits", default)]
        required_limits: Option<serde_json::Map<String, serde_json::Value>>,
    }
    let desc: DeviceDescriptor = match json {
        Some(json) if !json.is_empty() && json != "undefined" && json != "null" => {
            serde_json::from_str(&json).map_err(|e| format!("TypeError: requestDevice: {e}"))?
        }
        _ => DeviceDescriptor::default(),
    };
    let mut required_features = wgpu::Features::empty();
    for name in &desc.required_features {
        let Some(feature) = parse_feature(name) else {
            return Err(format!("TypeError: requestDevice: \"{name}\" is not a feature"));
        };
        required_features |= feature;
    }
    let missing = with_handle::<WGPUAdapter, _, _>(adapter_handle, |a| required_features - a.0.features());
    if let Some(missing) = missing {
        if !missing.is_empty() {
            let names: Vec<&str> = desc
                .required_features
                .iter()
                .filter(|n| parse_feature(n).is_some_and(|f| !f.is_empty() && missing.contains(f)))
                .map(String::as_str)
                .collect();
            return Err(format!("TypeError: requestDevice: the adapter does not have {}", names.join(", ")));
        }
    }
    let asked = desc.required_limits.unwrap_or_default();
    let required_limits = match with_handle::<WGPUAdapter, _, _>(adapter_handle, |a| required_limits(&asked, &a.0.limits())) {
        Some(Ok(limits)) => limits,
        Some(Err(message)) => return Err(message),
        // No such adapter: the request reports it.
        None => wgpu::Limits::defaults(),
    };
    Ok((required_features, required_limits))
}

/// Request the device (blocking) and register it and its queue.
fn open_device(adapter_handle: Handle, required_features: wgpu::Features, required_limits: wgpu::Limits) -> Result<(Handle, Handle), String> {
    let outcome = with_handle::<WGPUAdapter, _, _>(adapter_handle, |a| {
        pollster::block_on(a.0.request_device(&wgpu::DeviceDescriptor {
            label: Some("perry-webgpu-device"),
            required_features,
            required_limits: required_limits.clone(),
            experimental_features: wgpu::ExperimentalFeatures::default(),
            memory_hints: wgpu::MemoryHints::default(),
        }))
    });
    match outcome {
        Some(Ok((device, queue))) => {
            // An error no scope catches is reported as a browser does,
            // on the console, and the program goes on. Without a
            // handler bgpu ends the process.
            device.on_uncaptured_error(std::sync::Arc::new(|error: wgpu::Error| {
                eprintln!("webgpu uncaptured error: {error}");
            }));
            // WebGPU's rules in full, including the ones bgpu's own
            // renderer skips for speed (a texture drawn to and bound
            // in one pass): each is a validation error, and a command
            // buffer with one is refused at submit (engine #482).
            device.set_validation(wgpu::Validation::Full);
            let lost = std::sync::Arc::new(Lost::default());
            let told = lost.clone();
            device.set_device_lost_callback(move |reason, message| told.tell(reason, message));
            let pace = Pace::new(device.clone());
            let dev_h = register_handle(WGPUDevice(device, Mutex::new(Vec::new()), lost));
            let q_h = register_handle(WGPUQueue { queue, device_handle: dev_h, pace });
            Ok((dev_h, q_h))
        }
        Some(Err(e)) => Err(format!("webgpu requestDevice: {}", e)),
        None => Err("webgpu requestDevice: invalid adapter handle".to_string()),
    }
}

/// `adapter.drop()` — synchronous handle release. The spec doesn't
/// expose this, but Perry needs a way to free the wrapper since the
/// adapter is otherwise leaked once the TS handle goes out of scope.
/// (Browser GC eventually reclaims; native tools rely on explicit
/// drops.)
#[no_mangle]
pub extern "C" fn js_webgpu_adapter_drop(adapter_handle: Handle) {
    let _ = take_handle::<WGPUAdapter>(adapter_handle);
    drop_handle(adapter_handle);
}

/// `device.destroy()` — bgpu's `Device::destroy`: submitted work
/// finishes, the device is lost with reason "destroyed", and what that work
/// held is freed. The handle stays: later calls on the device must do
/// nothing, without errors, and `deviceLost` must still answer. So the small
/// wrapper lives as long as the process, like every object perry has no
/// collector hook for. Idempotent.
#[no_mangle]
pub extern "C" fn js_webgpu_device_destroy(device_handle: Handle) {
    // bgpu waits for submitted work, loses the device ("destroyed"), and
    // from then on refuses work without errors, as WebGPU says. The handle
    // stays, as the JS object does: later calls on it do nothing.
    let _ = with_handle::<WGPUDevice, _, _>(device_handle, |d| guarded((), || d.0.destroy()));
}

/// `device.lost -> Promise<string>` — settles once the device is lost,
/// with a JSON `{reason, message}` (`reason` is `"destroyed"` after
/// `deviceDestroy`, else `"unknown"`). Every call gives a promise that
/// settles then.
#[no_mangle]
pub extern "C" fn js_webgpu_device_lost(device_handle: Handle) -> *mut Promise {
    let promise = JsPromise::new();
    let raw = promise.as_raw();
    let lost = with_handle::<WGPUDevice, _, _>(device_handle, |d| d.2.clone());
    match lost {
        Some(lost) => {
            let mut state = lost.0.lock();
            match state.info.clone() {
                Some(json) => {
                    drop(state);
                    promise.resolve_with(move || alloc_str_value(&json))
                }
                None => state.waiting.push(promise),
            }
        }
        None => promise.reject_string("webgpu device.lost: invalid device handle"),
    }
    raw
}

// ════════════════════════════════════════════════════════════════════
// Buffer
// ════════════════════════════════════════════════════════════════════

#[derive(Deserialize)]
struct BufferDescriptor {
    #[serde(default)]
    label: Option<String>,
    size: u64,
    usage: u32,
    #[serde(rename = "mappedAtCreation", default)]
    mapped_at_creation: bool,
}

/// `device.createBuffer(descriptor) -> GPUBuffer` — synchronous.
/// `descriptor` is the JSON form of a `GPUBufferDescriptor`:
/// `{ label?, size, usage, mappedAtCreation? }`. `usage` is the
/// `GPUBufferUsageFlags` bitmask (numeric — `STORAGE | COPY_SRC` etc.,
/// per the spec's flag values).
///
/// # Safety
///
/// `descriptor_ptr` must be a Perry-runtime `StringHeader` produced by
/// `JSON.stringify(...)` on the TS side.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_device_create_buffer(
    device_handle: Handle,
    descriptor_ptr: *const StringHeader,
) -> Handle {
    let Some(json) = read_str(descriptor_ptr) else {
        return 0;
    };
    let desc: BufferDescriptor = match serde_json::from_str(&json) {
        Ok(d) => d,
        Err(_) => return 0,
    };

    register_made(with_handle::<WGPUDevice, _, _>(device_handle, |d| guarded(None, || {
        let buffer = d.0.create_buffer(&wgpu::BufferDescriptor {
            label: desc.label.as_deref(),
            size: desc.size,
            usage: wgpu::BufferUsages::from_bits_truncate(desc.usage),
            mapped_at_creation: desc.mapped_at_creation,
        });
        made(WGPUBuffer(buffer, device_handle))
    }))
    )
}

/// `buffer.destroy()` — bgpu's destroy first, so a command buffer
/// recorded with the buffer before it is refused at submit, and its
/// memory goes once the work before it is done (`Validation::Full`, which
/// every device here has). Then the handle is freed: perry has no GC to
/// free it later. A later use of the handle is a validation error.
/// Idempotent.
#[no_mangle]
pub extern "C" fn js_webgpu_buffer_destroy(buffer_handle: Handle) {
    let _ = with_handle::<WGPUBuffer, _, _>(buffer_handle, |b| guarded((), || b.0.destroy()));
    let _ = take_handle::<WGPUBuffer>(buffer_handle);
    drop_handle(buffer_handle);
}

/// `buffer.mapAsync(mode, offset, size) -> Promise<undefined>` — make
/// the buffer's contents accessible to the host. `mode` is `1` for
/// READ, `2` for WRITE (matches `GPUMapMode.READ` / `WRITE`).
///
/// Resolves once the GPU is done with the buffer and the host can
/// safely access the mapped range. The spec requires the device to be
/// "polled" between the request and the resolution; we do this by
/// scheduling a blocking poll inside the `spawn_blocking` task.
#[no_mangle]
pub extern "C" fn js_webgpu_buffer_map_async(
    buffer_handle: Handle,
    mode: u32,
    offset: f64,
    size: f64,
) -> *mut Promise {
    let promise = JsPromise::new();
    let raw = promise.as_raw();

    spawn_blocking(move || {
        let map_mode = match mode {
            1 => MapMode::Read,
            2 => MapMode::Write,
            _ => {
                promise.reject_string("webgpu mapAsync: invalid mode (expected 1=READ, 2=WRITE)");
                return;
            }
        };
        let off = offset.max(0.0) as u64;
        let sz = size.max(0.0) as u64;

        // bgpu calls the mapping back from the first device poll after
        // the GPU is done with the buffer. We park on a
        // `parking_lot::Mutex` sentinel and poll the buffer's device
        // until it fires.
        let result_slot: std::sync::Arc<Mutex<Option<Result<(), wgpu::BufferAsyncError>>>> =
            std::sync::Arc::new(Mutex::new(None));
        let r2 = result_slot.clone();

        // Scope `with_handle` so we drop the borrow before `poll`.
        let device_handle = with_handle::<WGPUBuffer, _, _>(buffer_handle, |b| {
            guarded(false, || {
                buffer_part(&b.0, off, sz).map_async(map_mode, move |r| {
                    *r2.lock() = Some(r);
                });
                true
            })
            .then_some(b.1)
        })
        .flatten();

        let Some(device_handle) = device_handle else {
            promise.reject_string("webgpu mapAsync: invalid buffer handle");
            return;
        };

        // Poll the device until the callback fires, as the browser's
        // event loop does, with a hard ceiling so a buffer the GPU
        // never finishes with can't hang the worker forever.
        let mut spins = 0u32;
        loop {
            if result_slot.lock().is_some() {
                break;
            }
            let _ = with_handle::<WGPUDevice, _, _>(device_handle, |d| {
                guarded((), || {
                    let _ = d.0.poll(wgpu::PollType::Poll);
                })
            });
            spins += 1;
            if spins > 10_000 {
                promise.reject_string(
                    "webgpu mapAsync: timed out waiting for the GPU to finish with the buffer",
                );
                return;
            }
            std::thread::sleep(std::time::Duration::from_micros(100));
        }

        let result = result_slot.lock().take();
        match result {
            Some(Ok(())) => promise.resolve_undefined(),
            Some(Err(e)) => promise.reject_string(&format!("webgpu mapAsync: {}", e)),
            None => promise.reject_string("webgpu mapAsync: callback dropped without result"),
        }
    });
    raw
}

/// `buffer.getMappedRange(offset?, size?) -> ArrayBuffer` — copies
/// the mapped bytes into a Perry-runtime `Buffer` (Uint8Array view).
/// In the spec this returns an ArrayBuffer that aliases the GPU's
/// staging memory; under Perry we copy because Perry-runtime buffers
/// are independently GC-managed.
///
/// Returns an empty buffer if the handle is unknown or not mapped.
#[no_mangle]
pub extern "C" fn js_webgpu_buffer_get_mapped_range(
    buffer_handle: Handle,
    offset: f64,
    size: f64,
) -> f64 {
    let off = offset.max(0.0) as u64;
    let sz = size.max(0.0) as u64;

    let bytes = with_handle::<WGPUBuffer, _, _>(buffer_handle, |b| {
        guarded(None, || Some(buffer_part(&b.0, off, sz).get_mapped_range().to_vec()))
    })
    .flatten();

    let value = match bytes {
        Some(v) => alloc_buffer_value(&v),
        None => alloc_buffer_value(&[]),
    };
    // A `jsvalue` return travels as a C `double` (perry reads it from the
    // float register), while perry-ffi's `JsValue` is a `u64`: hand back
    // its bits as an `f64` (PerryTS/perry#16895).
    f64::from_bits(value.bits())
}

/// `buffer.unmap()` — releases the host mapping. After this the host
/// can't read the mapped bytes any more, but the GPU can use the
/// buffer again. Idempotent at the wgpu layer.
#[no_mangle]
pub extern "C" fn js_webgpu_buffer_unmap(buffer_handle: Handle) {
    let _ = with_handle::<WGPUBuffer, _, _>(buffer_handle, |b| b.0.unmap());
}

// ════════════════════════════════════════════════════════════════════
// Shader Module
// ════════════════════════════════════════════════════════════════════

/// `device.createShaderModule({ code }) -> GPUShaderModule` — WGSL
/// only (matches the browser's spec — no GLSL/SPIR-V toggle on the
/// public API). The code is passed as a separate string param rather
/// than packed in a JSON descriptor because shader source can be very
/// large and JSON-escaping it is wasteful.
///
/// `label` is deferred to a v0.2 second-arg overload; the spec
/// supports `{ code, label, sourceMap, compilationHints }` but only
/// `code` is load-bearing for compilation.
///
/// # Safety
///
/// `code_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_device_create_shader_module(
    device_handle: Handle,
    code_ptr: *const StringHeader,
) -> Handle {
    let Some(code) = read_str(code_ptr) else {
        return 0;
    };

    register_made(with_handle::<WGPUDevice, _, _>(device_handle, |d| guarded(None, || {
        let module = d.0.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(code.into()),
        });
        made(WGPUShaderModule(module))
    }))
    )
}

// ════════════════════════════════════════════════════════════════════
// BindGroupLayout
// ════════════════════════════════════════════════════════════════════

#[derive(Deserialize)]
struct BglDescriptor {
    #[serde(default)]
    label: Option<String>,
    entries: Vec<BglEntry>,
}

#[derive(Deserialize)]
struct BglEntry {
    binding: u32,
    visibility: u32,
    #[serde(default)]
    buffer: Option<BglBuffer>,
    #[serde(default)]
    sampler: Option<BglSampler>,
    #[serde(default)]
    texture: Option<BglTexture>,
    #[serde(rename = "storageTexture", default)]
    storage_texture: Option<BglStorageTexture>,
}

#[derive(Deserialize)]
struct BglBuffer {
    #[serde(rename = "type", default = "default_buffer_type")]
    ty: String,
    #[serde(rename = "hasDynamicOffset", default)]
    has_dynamic_offset: bool,
    #[serde(rename = "minBindingSize", default)]
    min_binding_size: u64,
}
fn default_buffer_type() -> String {
    "uniform".into()
}

#[derive(Deserialize)]
struct BglSampler {
    #[serde(rename = "type", default)]
    ty: Option<String>,
}

#[derive(Deserialize)]
struct BglTexture {
    #[serde(rename = "sampleType", default)]
    sample_type: Option<String>,
    #[serde(rename = "viewDimension", default)]
    view_dimension: Option<String>,
    #[serde(default)]
    multisampled: bool,
}

#[derive(Deserialize)]
struct BglStorageTexture {
    #[serde(default)]
    access: Option<String>,
    format: Format,
    #[serde(rename = "viewDimension", default)]
    view_dimension: Option<String>,
}

fn parse_buffer_binding_type(s: &str) -> wgpu::BufferBindingType {
    match s {
        "uniform" => wgpu::BufferBindingType::Uniform,
        "storage" => wgpu::BufferBindingType::Storage { read_only: false },
        "read-only-storage" => wgpu::BufferBindingType::Storage { read_only: true },
        _ => wgpu::BufferBindingType::Uniform,
    }
}

/// `device.createBindGroupLayout(descriptor) -> GPUBindGroupLayout` —
/// synchronous. Descriptor JSON shape mirrors the spec; only the
/// buffer/sampler/texture/storageTexture entry types are wired up in
/// v0.1. `externalTexture` is a v0.2 follow-up.
///
/// # Safety
///
/// `descriptor_ptr` must be a Perry-runtime `StringHeader` containing
/// `JSON.stringify(GPUBindGroupLayoutDescriptor)`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_device_create_bind_group_layout(
    device_handle: Handle,
    descriptor_ptr: *const StringHeader,
) -> Handle {
    let Some(json) = read_str(descriptor_ptr) else {
        return 0;
    };
    let desc: BglDescriptor = match serde_json::from_str(&json) {
        Ok(d) => d,
        Err(e) => {
            report_on(device_handle, format!("createBindGroupLayout: {e}"));
            return 0;
        }
    };

    register_made(with_handle::<WGPUDevice, _, _>(device_handle, |d| guarded(None, || {
        let entries: Vec<wgpu::BindGroupLayoutEntry> = desc
            .entries
            .iter()
            .map(|e| {
                let visibility = wgpu::ShaderStages::from_bits_truncate(e.visibility);
                let ty = if let Some(b) = &e.buffer {
                    wgpu::BindingType::Buffer {
                        ty: parse_buffer_binding_type(&b.ty),
                        has_dynamic_offset: b.has_dynamic_offset,
                        min_binding_size: std::num::NonZeroU64::new(b.min_binding_size),
                    }
                } else if let Some(s) = &e.sampler {
                    let sampler_ty = match s.ty.as_deref().unwrap_or("filtering") {
                        "non-filtering" => wgpu::SamplerBindingType::NonFiltering,
                        "comparison" => wgpu::SamplerBindingType::Comparison,
                        _ => wgpu::SamplerBindingType::Filtering,
                    };
                    wgpu::BindingType::Sampler(sampler_ty)
                } else if let Some(t) = &e.texture {
                    wgpu::BindingType::Texture {
                        sample_type: match t.sample_type.as_deref().unwrap_or("float") {
                            "unfilterable-float" => {
                                wgpu::TextureSampleType::Float { filterable: false }
                            }
                            "depth" => wgpu::TextureSampleType::Depth,
                            "sint" => wgpu::TextureSampleType::Sint,
                            "uint" => wgpu::TextureSampleType::Uint,
                            _ => wgpu::TextureSampleType::Float { filterable: true },
                        },
                        view_dimension: parse_view_dimension(t.view_dimension.as_deref()),
                        multisampled: t.multisampled,
                    }
                } else if let Some(st) = &e.storage_texture {
                    wgpu::BindingType::StorageTexture {
                        access: match st.access.as_deref().unwrap_or("write-only") {
                            "read-only" => wgpu::StorageTextureAccess::ReadOnly,
                            "read-write" => wgpu::StorageTextureAccess::ReadWrite,
                            _ => wgpu::StorageTextureAccess::WriteOnly,
                        },
                        format: st.format.0,
                        view_dimension: parse_view_dimension(st.view_dimension.as_deref()),
                    }
                } else {
                    // Default to a uniform buffer if the entry has no
                    // type — keeps `serde_json::from_str` from rejecting
                    // older descriptor shapes that pre-date the typed
                    // entry split.
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    }
                };
                wgpu::BindGroupLayoutEntry {
                    binding: e.binding,
                    visibility,
                    ty,
                    count: None,
                }
            })
            .collect();

        let layout = d.0.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: desc.label.as_deref(),
            entries: &entries,
        });
        made(WGPUBindGroupLayout(layout))
    }))
    )
}

fn parse_view_dimension(s: Option<&str>) -> wgpu::TextureViewDimension {
    match s.unwrap_or("2d") {
        "1d" => wgpu::TextureViewDimension::D1,
        "3d" => wgpu::TextureViewDimension::D3,
        "cube" => wgpu::TextureViewDimension::Cube,
        "cube-array" => wgpu::TextureViewDimension::CubeArray,
        "2d-array" => wgpu::TextureViewDimension::D2Array,
        _ => wgpu::TextureViewDimension::D2,
    }
}

/// Every `GPUFeatureName` the binding knows, with bgpu's feature.
const FEATURE_NAMES: &[(&str, wgpu::Features)] = &[
    ("depth-clip-control", wgpu::Features::DEPTH_CLIP_CONTROL),
    ("depth32float-stencil8", wgpu::Features::DEPTH32FLOAT_STENCIL8),
    ("texture-compression-bc", wgpu::Features::TEXTURE_COMPRESSION_BC),
    ("texture-compression-etc2", wgpu::Features::TEXTURE_COMPRESSION_ETC2),
    ("texture-compression-astc", wgpu::Features::TEXTURE_COMPRESSION_ASTC),
    ("timestamp-query", wgpu::Features::TIMESTAMP_QUERY),
    ("indirect-first-instance", wgpu::Features::INDIRECT_FIRST_INSTANCE),
    ("shader-f16", wgpu::Features::SHADER_F16),
    ("rg11b10ufloat-renderable", wgpu::Features::RG11B10UFLOAT_RENDERABLE),
    ("bgra8unorm-storage", wgpu::Features::BGRA8UNORM_STORAGE),
    ("float32-filterable", wgpu::Features::FLOAT32_FILTERABLE),
    ("dual-source-blending", wgpu::Features::DUAL_SOURCE_BLENDING),
];

/// The feature every adapter and device here has: core WebGPU, not the
/// compatibility mode. It has no bgpu flag. A program that does not find it
/// (three.js, for one) takes the device for a compatibility one.
const CORE_FEATURE: &str = "core-features-and-limits";

/// A `GPUFeatureName` as bgpu's feature. `None` for any other name.
fn parse_feature(name: &str) -> Option<wgpu::Features> {
    if name == CORE_FEATURE {
        return Some(wgpu::Features::empty());
    }
    FEATURE_NAMES.iter().find(|(n, _)| *n == name).map(|(_, f)| *f)
}

/// The names of `features`, as the JSON array `adapter.features` and
/// `device.features` hold.
fn features_json(features: wgpu::Features) -> String {
    let mut names = vec![CORE_FEATURE];
    names.extend(FEATURE_NAMES.iter().filter(|(_, f)| features.contains(*f)).map(|(n, _)| *n));
    serde_json::to_string(&names).expect("strings")
}

/// WebGPU's limits by name, with bgpu's field. `max` limits are better when
/// larger, `min` (the two alignments) when smaller.
macro_rules! webgpu_limits {
    ($each:ident) => {
        $each!("maxTextureDimension1D", max_texture_dimension_1d, max);
        $each!("maxTextureDimension2D", max_texture_dimension_2d, max);
        $each!("maxTextureDimension3D", max_texture_dimension_3d, max);
        $each!("maxTextureArrayLayers", max_texture_array_layers, max);
        $each!("maxBindGroups", max_bind_groups, max);
        $each!("maxBindingsPerBindGroup", max_bindings_per_bind_group, max);
        $each!("maxDynamicUniformBuffersPerPipelineLayout", max_dynamic_uniform_buffers_per_pipeline_layout, max);
        $each!("maxDynamicStorageBuffersPerPipelineLayout", max_dynamic_storage_buffers_per_pipeline_layout, max);
        $each!("maxSampledTexturesPerShaderStage", max_sampled_textures_per_shader_stage, max);
        $each!("maxSamplersPerShaderStage", max_samplers_per_shader_stage, max);
        $each!("maxStorageBuffersPerShaderStage", max_storage_buffers_per_shader_stage, max);
        $each!("maxStorageTexturesPerShaderStage", max_storage_textures_per_shader_stage, max);
        $each!("maxUniformBuffersPerShaderStage", max_uniform_buffers_per_shader_stage, max);
        $each!("maxUniformBufferBindingSize", max_uniform_buffer_binding_size, max);
        $each!("maxStorageBufferBindingSize", max_storage_buffer_binding_size, max);
        $each!("minUniformBufferOffsetAlignment", min_uniform_buffer_offset_alignment, min);
        $each!("minStorageBufferOffsetAlignment", min_storage_buffer_offset_alignment, min);
        $each!("maxVertexBuffers", max_vertex_buffers, max);
        $each!("maxBufferSize", max_buffer_size, max);
        $each!("maxVertexAttributes", max_vertex_attributes, max);
        $each!("maxVertexBufferArrayStride", max_vertex_buffer_array_stride, max);
        $each!("maxInterStageShaderVariables", max_inter_stage_shader_variables, max);
        $each!("maxColorAttachments", max_color_attachments, max);
        $each!("maxColorAttachmentBytesPerSample", max_color_attachment_bytes_per_sample, max);
        $each!("maxComputeWorkgroupStorageSize", max_compute_workgroup_storage_size, max);
        $each!("maxComputeInvocationsPerWorkgroup", max_compute_invocations_per_workgroup, max);
        $each!("maxComputeWorkgroupSizeX", max_compute_workgroup_size_x, max);
        $each!("maxComputeWorkgroupSizeY", max_compute_workgroup_size_y, max);
        $each!("maxComputeWorkgroupSizeZ", max_compute_workgroup_size_z, max);
        $each!("maxComputeWorkgroupsPerDimension", max_compute_workgroups_per_dimension, max);
    };
}

/// `limits` as the JSON object `adapter.limits` and `device.limits` hold.
fn limits_json(limits: &wgpu::Limits) -> String {
    let mut out = serde_json::Map::new();
    macro_rules! put {
        ($name:literal, $field:ident, $kind:ident) => {
            out.insert($name.to_string(), serde_json::json!(limits.$field as u64));
        };
    }
    webgpu_limits!(put);
    serde_json::Value::Object(out).to_string()
}

/// The limits a new device gets, as the spec's `requestDevice` decides
/// them: WebGPU's default for each limit, or the requested value where that
/// is better. A value better than the adapter's, or a name that is no
/// limit, is the `Err` the request is rejected with.
///
/// One departure: where the adapter itself is below a default (a software
/// renderer), the device gets the adapter's value and not an error.
fn required_limits(
    requested: &serde_json::Map<String, serde_json::Value>,
    adapter: &wgpu::Limits,
) -> Result<wgpu::Limits, String> {
    let mut limits = wgpu::Limits::defaults();
    let mut known: Vec<&str> = Vec::new();
    macro_rules! better {
        (max, $a:expr, $b:expr) => { $a > $b };
        (min, $a:expr, $b:expr) => { $a < $b };
    }
    macro_rules! decide {
        ($name:literal, $field:ident, $kind:ident) => {
            known.push($name);
            if better!($kind, limits.$field, adapter.$field) {
                limits.$field = adapter.$field;
            }
            match requested.get($name) {
                None | Some(serde_json::Value::Null) => {}
                Some(value) => {
                    let Some(asked) = value.as_f64().filter(|v| *v >= 0.0 && v.fract() == 0.0) else {
                        return Err(format!("TypeError: requestDevice: {} is not a whole number", $name));
                    };
                    let asked = asked as u64;
                    if better!($kind, asked, adapter.$field as u64) {
                        return Err(format!(
                            "OperationError: requestDevice: {} {} is beyond the adapter's {}",
                            $name, asked, adapter.$field
                        ));
                    }
                    if better!($kind, asked, limits.$field as u64) {
                        limits.$field = asked as _;
                    }
                }
            }
        };
    }
    webgpu_limits!(decide);
    if let Some((unknown, _)) = requested.iter().find(|(k, v)| !v.is_null() && !known.contains(&k.as_str())) {
        return Err(format!("OperationError: requestDevice: \"{unknown}\" is not a limit"));
    }
    Ok(limits)
}

/// A WebGPU format name as a `wgpu::TextureFormat`: every format the
/// spec has. `None` for any other name.
fn parse_texture_format(s: &str) -> Option<wgpu::TextureFormat> {
    use wgpu::TextureFormat::*;
    Some(match s {
        "r8unorm" => R8Unorm,
        "r8snorm" => R8Snorm,
        "r8uint" => R8Uint,
        "r8sint" => R8Sint,
        "r16uint" => R16Uint,
        "r16sint" => R16Sint,
        "r16float" => R16Float,
        "rg8unorm" => Rg8Unorm,
        "rg8snorm" => Rg8Snorm,
        "rg8uint" => Rg8Uint,
        "rg8sint" => Rg8Sint,
        "r32uint" => R32Uint,
        "r32sint" => R32Sint,
        "r32float" => R32Float,
        "rg16uint" => Rg16Uint,
        "rg16sint" => Rg16Sint,
        "rg16float" => Rg16Float,
        "rgba8unorm" => Rgba8Unorm,
        "rgba8unorm-srgb" => Rgba8UnormSrgb,
        "rgba8snorm" => Rgba8Snorm,
        "rgba8uint" => Rgba8Uint,
        "rgba8sint" => Rgba8Sint,
        "bgra8unorm" => Bgra8Unorm,
        "bgra8unorm-srgb" => Bgra8UnormSrgb,
        "rgb9e5ufloat" => Rgb9e5Ufloat,
        "rgb10a2uint" => Rgb10a2Uint,
        "rgb10a2unorm" => Rgb10a2Unorm,
        "rg11b10ufloat" => Rg11b10Ufloat,
        "rg32uint" => Rg32Uint,
        "rg32sint" => Rg32Sint,
        "rg32float" => Rg32Float,
        "rgba16uint" => Rgba16Uint,
        "rgba16sint" => Rgba16Sint,
        "rgba16float" => Rgba16Float,
        "rgba32uint" => Rgba32Uint,
        "rgba32sint" => Rgba32Sint,
        "rgba32float" => Rgba32Float,
        "stencil8" => Stencil8,
        "depth16unorm" => Depth16Unorm,
        "depth24plus" => Depth24Plus,
        "depth24plus-stencil8" => Depth24PlusStencil8,
        "depth32float" => Depth32Float,
        "depth32float-stencil8" => Depth32FloatStencil8,
        "bc1-rgba-unorm" => Bc1RgbaUnorm,
        "bc1-rgba-unorm-srgb" => Bc1RgbaUnormSrgb,
        "bc2-rgba-unorm" => Bc2RgbaUnorm,
        "bc2-rgba-unorm-srgb" => Bc2RgbaUnormSrgb,
        "bc3-rgba-unorm" => Bc3RgbaUnorm,
        "bc3-rgba-unorm-srgb" => Bc3RgbaUnormSrgb,
        "bc4-r-unorm" => Bc4RUnorm,
        "bc4-r-snorm" => Bc4RSnorm,
        "bc5-rg-unorm" => Bc5RgUnorm,
        "bc5-rg-snorm" => Bc5RgSnorm,
        "bc6h-rgb-ufloat" => Bc6hRgbUfloat,
        "bc6h-rgb-float" => Bc6hRgbFloat,
        "bc7-rgba-unorm" => Bc7RgbaUnorm,
        "bc7-rgba-unorm-srgb" => Bc7RgbaUnormSrgb,
        "etc2-rgb8unorm" => Etc2Rgb8Unorm,
        "etc2-rgb8unorm-srgb" => Etc2Rgb8UnormSrgb,
        "etc2-rgb8a1unorm" => Etc2Rgb8A1Unorm,
        "etc2-rgb8a1unorm-srgb" => Etc2Rgb8A1UnormSrgb,
        "etc2-rgba8unorm" => Etc2Rgba8Unorm,
        "etc2-rgba8unorm-srgb" => Etc2Rgba8UnormSrgb,
        "eac-r11unorm" => EacR11Unorm,
        "eac-r11snorm" => EacR11Snorm,
        "eac-rg11unorm" => EacRg11Unorm,
        "eac-rg11snorm" => EacRg11Snorm,
        _ => return parse_astc_format(s),
    })
}

/// `astc-<w>x<h>-unorm` and `astc-<w>x<h>-unorm-srgb`.
fn parse_astc_format(s: &str) -> Option<wgpu::TextureFormat> {
    use wgpu::AstcBlock::*;
    let rest = s.strip_prefix("astc-")?;
    let (block, channel) = match rest.strip_suffix("-unorm-srgb") {
        Some(block) => (block, wgpu::AstcChannel::UnormSrgb),
        None => (rest.strip_suffix("-unorm")?, wgpu::AstcChannel::Unorm),
    };
    let block = match block {
        "4x4" => B4x4,
        "5x4" => B5x4,
        "5x5" => B5x5,
        "6x5" => B6x5,
        "6x6" => B6x6,
        "8x5" => B8x5,
        "8x6" => B8x6,
        "8x8" => B8x8,
        "10x5" => B10x5,
        "10x6" => B10x6,
        "10x8" => B10x8,
        "10x10" => B10x10,
        "12x10" => B12x10,
        "12x12" => B12x12,
        _ => return None,
    };
    Some(wgpu::TextureFormat::Astc { block, channel })
}

/// A texture format in a descriptor. Read with the descriptor, so a name
/// that is no WebGPU format makes the descriptor unreadable, and the call
/// reports it as a validation error.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Format(wgpu::TextureFormat);

impl<'de> Deserialize<'de> for Format {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let name = String::deserialize(d)?;
        parse_texture_format(&name)
            .map(Format)
            .ok_or_else(|| serde::de::Error::custom(format!("\"{name}\" is not a texture format")))
    }
}

/// The kinds of object a command names by handle.
#[derive(Clone, Copy)]
enum Kind {
    Buffer,
    Texture,
    TextureView,
    QuerySet,
}

/// Why a command naming these objects is refused: the first handle that
/// names no live object of its kind. A destroyed buffer, texture or query
/// set has left the registry (perry has no GC hook, so `destroy()` is
/// where the binding frees it), and handles are never reused.
fn missing(objects: &[(Handle, Kind)]) -> Option<String> {
    objects.iter().find_map(|&(h, kind)| {
        let (live, name) = match kind {
            Kind::Buffer => (with_handle::<WGPUBuffer, _, _>(h, |_| ()).is_some(), "GPUBuffer"),
            Kind::Texture => (with_texture(h, |_| ()).is_some(), "GPUTexture"),
            Kind::TextureView => {
                (with_handle::<WGPUTextureView, _, _>(h, |_| ()).is_some(), "GPUTextureView")
            }
            Kind::QuerySet => (with_handle::<WGPUQuerySet, _, _>(h, |_| ()).is_some(), "GPUQuerySet"),
        };
        (!live).then(|| format!("{h} is no live {name} (destroyed, or never made)"))
    })
}

/// The texture behind a handle: a device texture, or the frame a
/// `surfaceGetCurrentTexture` handle stands for while it is the surface's
/// current one (until `surfacePresent`). A browser lets that texture be
/// copied from like any other, if the surface was configured with
/// `COPY_SRC`.
fn with_texture<R>(handle: Handle, f: impl FnOnce(&wgpu::Texture) -> R) -> Option<R> {
    let mut f = Some(f);
    if let Some(r) = with_handle::<WGPUTexture, _, _>(handle, |t| (f.take().expect("unused"))(&t.0)) {
        return Some(r);
    }
    with_handle::<WGPUSurfaceTexture, _, _>(handle, |st| {
        with_handle::<WGPUSurface, _, _>(st.surface_handle, |s| {
            s.current.lock().as_ref().map(|frame| (f.take().expect("unused"))(&frame.texture))
        })
        .flatten()
    })
    .flatten()
}

/// A command the binding refuses on an encoder: a validation error, and
/// the encoder is invalid from here on (or, while a pass holds it, once
/// the pass ends). An encoder that is not open reports its own state.
fn refuse_on_encoder(encoder_handle: Handle, call: &str, why: String) {
    let _ = with_handle::<WGPUCommandEncoder, _, _>(encoder_handle, |ce| {
        let mut slot = ce.0.lock();
        match &*slot {
            EncoderSlot::Locked { .. } => ce.invalidate(&mut slot, format!("{call}: {why}")),
            _ => {
                if ce.open(&mut slot, call).is_some() {
                    ce.invalidate(&mut slot, format!("{call}: {why}"));
                }
            }
        }
    });
}

/// A validation error on the device behind `device_handle`, for a call
/// the binding refuses before bgpu sees it.
fn report_on(device_handle: Handle, why: String) {
    let _ = with_handle::<WGPUDevice, _, _>(device_handle, |d| d.0.report_validation_error(why));
}

// ════════════════════════════════════════════════════════════════════
// PipelineLayout
// ════════════════════════════════════════════════════════════════════

#[derive(Deserialize)]
struct PipelineLayoutDescriptor {
    #[serde(default)]
    label: Option<String>,
    #[serde(rename = "bindGroupLayouts")]
    bind_group_layouts: Vec<i64>,
}

/// `device.createPipelineLayout(descriptor) -> GPUPipelineLayout` —
/// synchronous. The TS-side `bindGroupLayouts: GPUBindGroupLayout[]`
/// array round-trips as numeric handles.
///
/// # Safety
///
/// `descriptor_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_device_create_pipeline_layout(
    device_handle: Handle,
    descriptor_ptr: *const StringHeader,
) -> Handle {
    let Some(json) = read_str(descriptor_ptr) else {
        return 0;
    };
    let desc: PipelineLayoutDescriptor = match serde_json::from_str(&json) {
        Ok(d) => d,
        Err(_) => return 0,
    };

    // Look up each layout via `with_handle` — but `wgpu::PipelineLayoutDescriptor`
    // wants `&[&BindGroupLayout]`, so we collect the raw pointers and re-borrow.
    // Safe because the registry pins each layout for its handle's lifetime.
    let layout_ptrs: Vec<*const BindGroupLayout> = desc
        .bind_group_layouts
        .iter()
        .filter_map(|h| {
            with_handle::<WGPUBindGroupLayout, _, _>(*h, |bgl| &bgl.0 as *const _)
        })
        .collect();

    if layout_ptrs.len() != desc.bind_group_layouts.len() {
        return 0;
    }

    register_made(with_handle::<WGPUDevice, _, _>(device_handle, |d| guarded(None, || {
        let layouts: Vec<Option<&BindGroupLayout>> =
            layout_ptrs.iter().map(|p| Some(&**p)).collect();
        let pl = d.0.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: desc.label.as_deref(),
            bind_group_layouts: &layouts,
            immediate_size: 0,
        });
        made(WGPUPipelineLayout(pl))
    }))
    )
}

// ════════════════════════════════════════════════════════════════════
// BindGroup
// ════════════════════════════════════════════════════════════════════

#[derive(Deserialize)]
struct BindGroupDescriptor {
    #[serde(default)]
    label: Option<String>,
    layout: i64,
    entries: Vec<BindGroupEntry>,
}

#[derive(Deserialize)]
struct BindGroupEntry {
    binding: u32,
    resource: BindGroupResource,
}

/// Wire format for `GPUBindGroupEntry.resource`. The spec's shape is a
/// union without a tag: a `GPUBufferBinding` (`{buffer, offset?,
/// size?}`), or a bare `GPUSampler`, `GPUTextureView` or `GPUBuffer`,
/// which cross the FFI as bare handles. The handle registry knows which
/// type a handle is, so a bare handle is resolved by that. The wrapped
/// forms `{sampler}` and `{textureView}` are accepted too.
#[derive(Deserialize)]
#[serde(untagged)]
enum BindGroupResource {
    Buffer(BindGroupBufferBinding),
    Sampler { sampler: i64 },
    TextureView {
        #[serde(rename = "textureView")]
        texture_view: i64,
    },
    Bare(i64),
}

#[derive(Deserialize)]
struct BindGroupBufferBinding {
    buffer: i64,
    #[serde(default)]
    offset: u64,
    /// `0` means "to the end of the buffer", matching the spec's
    /// `undefined` sentinel.
    #[serde(default)]
    size: u64,
}

/// `device.createBindGroup(descriptor) -> GPUBindGroup` — synchronous.
/// Resources: a `GPUBufferBinding`, or a `GPUSampler`, `GPUTextureView`
/// or `GPUBuffer` (see [`BindGroupResource`]). External textures are
/// deferred until the canvas integration crate exposes them. A
/// descriptor that cannot be read, or names no such object, is a
/// validation error and gives no bind group (`0`).
///
/// # Safety
///
/// `descriptor_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_device_create_bind_group(
    device_handle: Handle,
    descriptor_ptr: *const StringHeader,
) -> Handle {
    let invalid = |why: String| -> Handle {
        let _ = with_handle::<WGPUDevice, _, _>(device_handle, |d| {
            d.0.report_validation_error(format!("createBindGroup: {why}"))
        });
        0
    };
    let Some(json) = read_str(descriptor_ptr) else {
        return invalid("no descriptor".into());
    };
    let desc: BindGroupDescriptor = match serde_json::from_str(&json) {
        Ok(d) => d,
        Err(e) => return invalid(format!("the descriptor cannot be read: {e}")),
    };

    // Resolve the layout pointer first (lifetime-pinned by registry).
    let layout_ptr = match with_handle::<WGPUBindGroupLayout, _, _>(desc.layout, |bgl| {
        &bgl.0 as *const BindGroupLayout
    }) {
        Some(p) => p,
        None => return invalid("the layout is not a GPUBindGroupLayout".into()),
    };

    // Resolve each entry's pointer up front. Pointer-based here
    // because the registry pins each resource for its handle's
    // lifetime — the wgpu side wants `&` references and we can't hold
    // a `with_handle` guard across the closure boundary.
    enum ResolvedEntry {
        Buffer {
            binding: u32,
            buffer_ptr: *const Buffer,
            offset: u64,
            size: u64,
        },
        Sampler {
            binding: u32,
            sampler_ptr: *const wgpu::Sampler,
        },
        TextureView {
            binding: u32,
            view_ptr: *const wgpu::TextureView,
        },
    }
    let mut resolved: Vec<ResolvedEntry> = Vec::with_capacity(desc.entries.len());
    for e in desc.entries.iter() {
        match &e.resource {
            BindGroupResource::Buffer(b) => {
                let bp = with_handle::<WGPUBuffer, _, _>(b.buffer, |bb| &bb.0 as *const Buffer);
                let Some(bp) = bp else {
                    return invalid(format!("entry {}: not a GPUBuffer", e.binding));
                };
                resolved.push(ResolvedEntry::Buffer {
                    binding: e.binding,
                    buffer_ptr: bp,
                    offset: b.offset,
                    size: b.size,
                });
            }
            BindGroupResource::Sampler { sampler } => {
                let sp = with_handle::<WGPUSampler, _, _>(*sampler, |s| {
                    &s.0 as *const wgpu::Sampler
                });
                let Some(sp) = sp else {
                    return invalid(format!("entry {}: not a GPUSampler", e.binding));
                };
                resolved.push(ResolvedEntry::Sampler {
                    binding: e.binding,
                    sampler_ptr: sp,
                });
            }
            BindGroupResource::TextureView { texture_view } => {
                let vp = with_handle::<WGPUTextureView, _, _>(*texture_view, |v| {
                    &v.0 as *const wgpu::TextureView
                });
                let Some(vp) = vp else {
                    return invalid(format!("entry {}: not a GPUTextureView", e.binding));
                };
                resolved.push(ResolvedEntry::TextureView {
                    binding: e.binding,
                    view_ptr: vp,
                });
            }
            BindGroupResource::Bare(h) => {
                let binding = e.binding;
                let entry = if let Some(view_ptr) =
                    with_handle::<WGPUTextureView, _, _>(*h, |v| &v.0 as *const wgpu::TextureView)
                {
                    ResolvedEntry::TextureView { binding, view_ptr }
                } else if let Some(sampler_ptr) =
                    with_handle::<WGPUSampler, _, _>(*h, |s| &s.0 as *const wgpu::Sampler)
                {
                    ResolvedEntry::Sampler { binding, sampler_ptr }
                } else if let Some(buffer_ptr) =
                    with_handle::<WGPUBuffer, _, _>(*h, |b| &b.0 as *const Buffer)
                {
                    // A bare GPUBuffer is the whole buffer.
                    ResolvedEntry::Buffer { binding, buffer_ptr, offset: 0, size: 0 }
                } else {
                    return invalid(format!(
                        "entry {binding}: not a GPUSampler, GPUTextureView or GPUBuffer"
                    ));
                };
                resolved.push(entry);
            }
        }
    }

    register_made(with_handle::<WGPUDevice, _, _>(device_handle, |d| guarded(None, || {
        let bind_entries: Vec<wgpu::BindGroupEntry> = resolved
            .iter()
            .map(|r| match r {
                ResolvedEntry::Buffer {
                    binding,
                    buffer_ptr,
                    offset,
                    size,
                } => wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: unsafe { &**buffer_ptr },
                        offset: *offset,
                        size: std::num::NonZeroU64::new(*size),
                    }),
                },
                ResolvedEntry::Sampler {
                    binding,
                    sampler_ptr,
                } => wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: wgpu::BindingResource::Sampler(unsafe { &**sampler_ptr }),
                },
                ResolvedEntry::TextureView { binding, view_ptr } => wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: wgpu::BindingResource::TextureView(unsafe { &**view_ptr }),
                },
            })
            .collect();
        let bg = d.0.create_bind_group(&wgpu::BindGroupDescriptor {
            label: desc.label.as_deref(),
            layout: unsafe { &*layout_ptr },
            entries: &bind_entries,
        });
        made(WGPUBindGroup(bg))
    }))
    )
}

// ════════════════════════════════════════════════════════════════════
// Compute Pipeline
// ════════════════════════════════════════════════════════════════════

#[derive(Deserialize)]
struct ComputePipelineDescriptor {
    #[serde(default)]
    label: Option<String>,
    /// Either a numeric `GPUPipelineLayout` handle or the literal
    /// string `"auto"` per the spec.
    layout: serde_json::Value,
    compute: ProgrammableStage,
}

/// A stage's `constants`: values for the shader's `override`s, by name or
/// by `@id` as a decimal string. A boolean is 1 or 0, as in the spec. A
/// null is refused: JSON has no NaN or Infinity, so those arrive as null,
/// and skipping one would quietly use the shader's default. (An undefined
/// entry is not in the JSON at all.)
fn de_constants<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<(String, f64)>, D::Error> {
    use serde::de::Error;
    let map: Option<serde_json::Map<String, serde_json::Value>> = Option::deserialize(d)?;
    let mut out = Vec::new();
    for (name, value) in map.unwrap_or_default() {
        match value {
            serde_json::Value::Null => {
                return Err(D::Error::custom(format!("constants: \"{name}\" is not a finite number")))
            }
            serde_json::Value::Bool(b) => out.push((name, if b { 1.0 } else { 0.0 })),
            serde_json::Value::Number(n) => out.push((name, n.as_f64().unwrap_or(0.0))),
            other => return Err(D::Error::custom(format!("constants: \"{name}\" is {other}, not a number"))),
        }
    }
    Ok(out)
}

/// The constants as bgpu takes them.
fn constant_refs(constants: &[(String, f64)]) -> Vec<(&str, f64)> {
    constants.iter().map(|(k, v)| (k.as_str(), *v)).collect()
}

#[derive(Deserialize)]
struct ProgrammableStage {
    module: i64,
    #[serde(rename = "entryPoint", default)]
    entry_point: Option<String>,
    #[serde(default, deserialize_with = "de_constants")]
    constants: Vec<(String, f64)>,
}

/// `device.createComputePipeline(descriptor) -> GPUComputePipeline` —
/// synchronous. `descriptor.layout` accepts either `"auto"` (per
/// spec — wgpu picks the layout from the shader bindings) or a
/// numeric `GPUPipelineLayout` handle.
///
/// # Safety
///
/// `descriptor_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_device_create_compute_pipeline(
    device_handle: Handle,
    descriptor_ptr: *const StringHeader,
) -> Handle {
    let Some(json) = read_str(descriptor_ptr) else {
        return 0;
    };
    let desc: ComputePipelineDescriptor = match serde_json::from_str(&json) {
        Ok(d) => d,
        Err(e) => {
            report_on(device_handle, format!("createComputePipeline: {e}"));
            return 0;
        }
    };

    let layout_ptr: Option<*const PipelineLayout> = match &desc.layout {
        serde_json::Value::String(s) if s == "auto" => None,
        serde_json::Value::Number(n) => {
            let h = n.as_i64().unwrap_or(0);
            with_handle::<WGPUPipelineLayout, _, _>(h, |pl| &pl.0 as *const _)
        }
        _ => return 0,
    };
    let layout_explicit = match &desc.layout {
        serde_json::Value::Number(_) => true,
        _ => false,
    };
    if layout_explicit && layout_ptr.is_none() {
        return 0;
    }

    let module_ptr = match with_handle::<WGPUShaderModule, _, _>(desc.compute.module, |m| {
        &m.0 as *const ShaderModule
    }) {
        Some(p) => p,
        None => return 0,
    };

    // As the spec: an omitted entry point names the module's only one.
    let entry_point = desc.compute.entry_point.as_deref();
    let constants = constant_refs(&desc.compute.constants);

    register_made(with_handle::<WGPUDevice, _, _>(device_handle, |d| guarded(None, || {
        let pipeline = d.0.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: desc.label.as_deref(),
            layout: layout_ptr.map(|p| unsafe { &*p }),
            module: unsafe { &*module_ptr },
            entry_point,
            compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() },
            cache: None,
        });
        made(WGPUComputePipeline(pipeline))
    }))
    )
}

/// `pipeline.getBindGroupLayout(index) -> GPUBindGroupLayout` —
/// synchronous accessor, useful when the pipeline was created with
/// `layout: "auto"` and the user needs the implicit layout for a
/// matching `createBindGroup`.
#[no_mangle]
pub extern "C" fn js_webgpu_compute_pipeline_get_bind_group_layout(
    pipeline_handle: Handle,
    index: u32,
) -> Handle {
    register_made(with_handle::<WGPUComputePipeline, _, _>(pipeline_handle, |p| {
        guarded(None, || {
            let bgl = p.0.get_bind_group_layout(index);
            made(WGPUBindGroupLayout(bgl))
        })
    })
    )
}

// ════════════════════════════════════════════════════════════════════
// Command Encoder + Compute Pass
// ════════════════════════════════════════════════════════════════════

/// `device.createCommandEncoder() -> GPUCommandEncoder` — synchronous.
/// v0.1 takes no descriptor; the spec's `label` slot is a v0.2 add.
#[no_mangle]
pub extern "C" fn js_webgpu_device_create_command_encoder(device_handle: Handle) -> Handle {
    register_made(with_handle::<WGPUDevice, _, _>(device_handle, |d| guarded(None, || {
        let encoder = d
            .0
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        made(WGPUCommandEncoder(Mutex::new(EncoderSlot::Open(encoder)), d.0.clone()))
    }))
    )
}

/// `encoder.beginComputePass(descriptor?) -> GPUComputePassEncoder` —
/// synchronous. The pass owns the encoder until `pass.end()` gives it back
/// (see [`WGPUCommandEncoder`]). The descriptor's `timestampWrites` is read.
///
/// # Safety
///
/// `descriptor_ptr` must be null or a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_command_encoder_begin_compute_pass(
    encoder_handle: Handle,
    descriptor_ptr: *const StringHeader,
) -> Handle {
    #[derive(Deserialize, Default)]
    struct ComputePassDesc {
        #[serde(rename = "timestampWrites", default)]
        timestamp_writes: Option<TimestampWritesDesc>,
    }
    let desc: ComputePassDesc = match read_str(descriptor_ptr) {
        Some(json) if !json.is_empty() && json != "undefined" && json != "null" => {
            match serde_json::from_str(&json) {
                Ok(d) => d,
                Err(e) => {
                    refuse_on_encoder(encoder_handle, "beginComputePass", e.to_string());
                    return 0;
                }
            }
        }
        _ => ComputePassDesc::default(),
    };
    let timestamps = match &desc.timestamp_writes {
        Some(t) => match timestamp_writes(t) {
            Ok(found) => Some(found),
            Err(why) => {
                refuse_on_encoder(encoder_handle, "beginComputePass", why);
                return 0;
            }
        },
        None => None,
    };
    register_made(with_handle::<WGPUCommandEncoder, _, _>(encoder_handle, |ce| {
        let mut slot = ce.0.lock();
        let Some(encoder) = ce.take_for_pass(&mut slot, "beginComputePass") else {
            return None;
        };
        let pass = guarded(None, || {
            Some(encoder.into_compute_pass(|e| {
                e.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: timestamps.as_ref().map(|(set, beginning, end)| {
                        wgpu::ComputePassTimestampWrites {
                            query_set: set,
                            beginning_of_pass_write_index: *beginning,
                            end_of_pass_write_index: *end,
                        }
                    }),
                })
            }))
        });
        let Some(pass) = pass else {
            *slot = EncoderSlot::Invalid;
            return None;
        };
        made(WGPUComputePass(Mutex::new(Some(LivePass { encoder_handle, pass }))))
    })
    )
}

/// `encoder.copyBufferToBuffer(src, srcOffset, dst, dstOffset, size)` —
/// synchronous. All offsets and size are in bytes; `size` must be a
/// multiple of 4 per the spec.
#[no_mangle]
pub extern "C" fn js_webgpu_command_encoder_copy_buffer_to_buffer(
    encoder_handle: Handle,
    src: Handle,
    src_offset: f64,
    dst: Handle,
    dst_offset: f64,
    size: f64,
) {
    let _ = with_handle::<WGPUCommandEncoder, _, _>(encoder_handle, |ce| {
        let mut slot = ce.0.lock();
        if ce.open(&mut slot, "copyBufferToBuffer").is_none() {
            return;
        }
        if let Some(why) = missing(&[(src, Kind::Buffer), (dst, Kind::Buffer)]) {
            ce.invalidate(&mut slot, format!("copyBufferToBuffer: {why}"));
            return;
        }
        let Some(encoder) = ce.open(&mut slot, "copyBufferToBuffer") else { return };
        let _ = with_handle::<WGPUBuffer, _, _>(src, |sb| {
            let _ = with_handle::<WGPUBuffer, _, _>(dst, |db| {
                guarded((), || {
                    encoder.copy_buffer_to_buffer(
                        &sb.0,
                        src_offset.max(0.0) as u64,
                        &db.0,
                        dst_offset.max(0.0) as u64,
                        size.max(0.0) as u64,
                    );
                });
            });
        });
    });
}

/// `encoder.finish() -> GPUCommandBuffer` — synchronous. Consumes the
/// encoder; a later call on it is a validation error. An invalid or
/// locked encoder finishes into no command buffer (`0`), with a
/// validation error.
#[no_mangle]
pub extern "C" fn js_webgpu_command_encoder_finish(encoder_handle: Handle) -> Handle {
    register_made(with_handle::<WGPUCommandEncoder, _, _>(encoder_handle, |ce| {
        let mut slot = ce.0.lock();
        let encoder = match std::mem::replace(&mut *slot, EncoderSlot::Finished) {
            EncoderSlot::Open(e) => e,
            EncoderSlot::Locked { .. } => {
                *slot = EncoderSlot::Locked { misused: true };
                ce.1.report_validation_error(
                    "finish: the command encoder is locked while a pass is open",
                );
                return None;
            }
            EncoderSlot::Invalid => {
                ce.1.report_validation_error("finish: the command encoder is invalid");
                return None;
            }
            EncoderSlot::Finished => {
                ce.1.report_validation_error("finish: the command encoder has finished");
                return None;
            }
        };
        drop(slot);
        let Some(cb) = guarded(None, || Some(encoder.finish())) else {
            return None;
        };
        made(WGPUCommandBuffer(Mutex::new(Some(cb)), encoder_handle))
    })
    )
}

/// `pass.setPipeline(pipeline)` — synchronous.
#[no_mangle]
pub extern "C" fn js_webgpu_compute_pass_set_pipeline(
    pass_handle: Handle,
    pipeline_handle: Handle,
) {
    let _ = with_handle::<WGPUComputePass, _, _>(pass_handle, |cp| {
        let mut slot = cp.0.lock();
        let Some(pass) = slot.as_mut() else { return };
        let _ = with_handle::<WGPUComputePipeline, _, _>(pipeline_handle, |p| {
            pass.record(ComputeCommand::SetPipeline(p.0.clone()));
        });
    });
}

/// `pass.setBindGroup(index, bindGroup, dynamicOffsets?)` —
/// synchronous. Dynamic offsets are deferred to v0.2; v0.1 takes
/// `&[]`.
#[no_mangle]
pub extern "C" fn js_webgpu_compute_pass_set_bind_group(
    pass_handle: Handle,
    index: u32,
    bind_group_handle: Handle,
) {
    let _ = with_handle::<WGPUComputePass, _, _>(pass_handle, |cp| {
        let mut slot = cp.0.lock();
        let Some(pass) = slot.as_mut() else { return };
        let _ = with_handle::<WGPUBindGroup, _, _>(bind_group_handle, |bg| {
            pass.record(ComputeCommand::SetBindGroup(index, bg.0.clone(), Vec::new()));
        });
    });
}

/// An optional count whose default is 1 (`instanceCount`, a dispatch's `y`
/// and `z`). It is a `jsvalue` in the manifest: as an `i32`, an omitted
/// count and a count of 0 both arrive as 0, and 0 must draw nothing.
fn count_or_one(value: f64) -> u32 {
    const UNDEFINED: u64 = 0x7FFC_0000_0000_0001;
    let bits = value.to_bits();
    if bits == UNDEFINED {
        1
    } else if bits >> 48 == 0x7FFE {
        // perry's boxed int32.
        (bits as u32 as i32).max(0) as u32
    } else {
        // A NaN is 0, as WebIDL converts it.
        value as u32
    }
}

/// `pass.dispatchWorkgroups(x, y?, z?)` — synchronous. `y` and `z`
/// default to 1; a count of 0 dispatches nothing.
#[no_mangle]
pub extern "C" fn js_webgpu_compute_pass_dispatch_workgroups(
    pass_handle: Handle,
    x: u32,
    y: f64,
    z: f64,
) {
    let (y, z) = (count_or_one(y), count_or_one(z));
    let _ = with_handle::<WGPUComputePass, _, _>(pass_handle, |cp| {
        let mut slot = cp.0.lock();
        let Some(pass) = slot.as_mut() else { return };
        pass.record(ComputeCommand::Dispatch(x, y, z));
    });
}

/// `pass.dispatchWorkgroupsIndirect(indirectBuffer, indirectOffset)`: the
/// three workgroup counts are read from the buffer when the pass runs.
#[no_mangle]
pub extern "C" fn js_webgpu_compute_pass_dispatch_workgroups_indirect(
    pass_handle: Handle,
    buffer_handle: Handle,
    offset: f64,
) {
    let _ = with_handle::<WGPUComputePass, _, _>(pass_handle, |cp| {
        let mut slot = cp.0.lock();
        let Some(pass) = slot.as_mut() else { return };
        if let Some(why) = missing(&[(buffer_handle, Kind::Buffer)]) {
            refuse_on_encoder(pass.encoder_handle, "dispatchWorkgroupsIndirect", why);
            return;
        }
        let Some(offset) = indirect_offset(offset) else {
            refuse_on_encoder(pass.encoder_handle, "dispatchWorkgroupsIndirect", format!("indirectOffset {offset} is not an offset"));
            return;
        };
        let _ = with_handle::<WGPUBuffer, _, _>(buffer_handle, |b| {
            pass.record(ComputeCommand::DispatchIndirect(b.0.clone(), offset));
        });
    });
}

/// `pass.end()` — synchronous. Ends the bgpu pass and gives the encoder
/// back. After `end()` the pass handle is dead.
#[no_mangle]
pub extern "C" fn js_webgpu_compute_pass_end(pass_handle: Handle) {
    let live = take_handle::<WGPUComputePass>(pass_handle).and_then(|p| p.0.into_inner());
    drop_handle(pass_handle);
    let Some(live) = live else { return };
    let LivePass { encoder_handle, pass } = live;
    let encoder = guarded(None, || Some(pass.end()));
    let _ = with_handle::<WGPUCommandEncoder, _, _>(encoder_handle, |ce| {
        ce.give_back(&mut ce.0.lock(), encoder);
    });
}

// ════════════════════════════════════════════════════════════════════
// Queue
// ════════════════════════════════════════════════════════════════════

/// `queue.submit(commandBuffers) -> undefined` — synchronous.
/// `command_buffers_json` is a JSON array of numeric handles, e.g.
/// `"[123, 456]"`. Each handle is consumed (taken) — submitting twice
/// is a spec error. Waits while more than [`MAX_IN_FLIGHT`] submissions are
/// unfinished.
///
/// # Safety
///
/// `command_buffers_json_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_queue_submit(
    queue_handle: Handle,
    command_buffers_json_ptr: *const StringHeader,
) {
    let Some(json) = read_str(command_buffers_json_ptr) else {
        return;
    };
    let handles: Vec<i64> = match serde_json::from_str(&json) {
        Ok(v) => v,
        Err(_) => return,
    };

    // Take each command buffer out of its slot (consuming the handle).
    let mut buffers: Vec<CommandBuffer> = Vec::with_capacity(handles.len());
    for h in handles.iter() {
        let mut taken = None;
        let encoder = with_handle::<WGPUCommandBuffer, _, _>(*h, |cb| {
            taken = cb.0.lock().take();
            cb.1
        });
        if let Some(encoder) = encoder {
            drop_handle(encoder);
            drop_handle(*h);
        }
        if let Some(cb) = taken {
            buffers.push(cb);
        }
    }

    let sent = with_handle::<WGPUQueue, _, _>(queue_handle, |q| {
        guarded((), || {
            q.queue.submit(buffers);
        });
        (q.queue.clone(), q.pace.clone())
    });
    // After the lookup: this may wait, and a lookup keeps its shard locked.
    if let Some((queue, pace)) = sent {
        guarded((), || pace.submitted(&queue));
    }
}

/// `queue.writeBuffer(buffer, bufferOffset, data) -> undefined` —
/// synchronous. `data` is a Perry-runtime `Buffer` or `Uint8Array`;
/// the bytes are copied into the staging path — no aliasing with the
/// caller's data once this returns.
///
/// # Safety
///
/// `data_ptr` must be null or a Perry-runtime `BufferHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_queue_write_buffer(
    queue_handle: Handle,
    buffer_handle: Handle,
    buffer_offset: f64,
    data_ptr: *const BufferHeader,
) {
    // perry-ffi lends the bytes for a scope in which no GC runs.
    perry_ffi::bytes::no_gc(|scope| {
        let Some(bytes) = perry_ffi::read_buffer_bytes(data_ptr, scope) else {
            return;
        };
        let _ = with_handle::<WGPUQueue, _, _>(queue_handle, |q| {
            if let Some(why) = missing(&[(buffer_handle, Kind::Buffer)]) {
                report_on(q.device_handle, format!("writeBuffer: {why}"));
                return;
            }
            let _ = with_handle::<WGPUBuffer, _, _>(buffer_handle, |b| {
                guarded((), || {
                    q.queue
                        .write_buffer(&b.0, buffer_offset.max(0.0) as u64, bytes)
                });
            });
        });
    });
}

/// `queue.onSubmittedWorkDone() -> Promise<undefined>` — resolves once
/// every command buffer submitted to this queue *before* this call
/// has finished executing. We use wgpu's `Queue::on_submitted_work_done`
/// callback to capture the "before this call" snapshot, then poll the
/// queue's parent device (tracked on the queue wrapper since v0.2) so
/// the callback actually fires.
#[no_mangle]
pub extern "C" fn js_webgpu_queue_on_submitted_work_done(queue_handle: Handle) -> *mut Promise {
    let promise = JsPromise::new();
    let raw = promise.as_raw();

    spawn_blocking(move || {
        // Snapshot: drop a parking-lot sentinel into the
        // on_submitted_work_done callback so we know when wgpu has
        // signalled completion.
        let done: std::sync::Arc<Mutex<bool>> = std::sync::Arc::new(Mutex::new(false));
        let done2 = done.clone();
        let device_handle = match with_handle::<WGPUQueue, _, _>(queue_handle, |q| {
            guarded((), || {
                q.queue.on_submitted_work_done(move || {
                    *done2.lock() = true;
                })
            });
            q.device_handle
        }) {
            Some(h) => h,
            None => {
                promise.reject_string("webgpu onSubmittedWorkDone: invalid queue handle");
                return;
            }
        };

        // Pump the device until the callback fires. Mirrors the
        // mapAsync poll loop — same hard ceiling so a buggy caller
        // can't hang the worker forever.
        let mut spins = 0u32;
        loop {
            if *done.lock() {
                break;
            }
            let _ = with_handle::<WGPUDevice, _, _>(device_handle, |d| {
                guarded((), || {
                    let _ = d.0.poll(wgpu::PollType::Poll);
                })
            });
            spins += 1;
            if spins > 10_000 {
                promise.reject_string(
                    "webgpu onSubmittedWorkDone: timed out (callback never fired)",
                );
                return;
            }
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
        promise.resolve_undefined();
    });
    raw
}

/// `device.poll() -> undefined` — synchronous. Not in the WebGPU spec
/// (browsers poll implicitly via the event loop), but native runtimes
/// must call this between `mapAsync` and the get/unmap cycle so the
/// driver progresses the queue. Equivalent to wgpu's
/// `device.poll(Maintain::Wait)`.
#[no_mangle]
pub extern "C" fn js_webgpu_device_poll(device_handle: Handle) {
    let _ = with_handle::<WGPUDevice, _, _>(device_handle, |d| {
        guarded((), || {
            let _ = d.0.poll(wgpu::PollType::wait_indefinitely());
        })
    });
}

// ════════════════════════════════════════════════════════════════════
// Errors / introspection (v0.1 stubs)
// ════════════════════════════════════════════════════════════════════

fn parse_error_filter(s: &str) -> wgpu::ErrorFilter {
    match s {
        "out-of-memory" => wgpu::ErrorFilter::OutOfMemory,
        "internal" => wgpu::ErrorFilter::Internal,
        // Spec: "validation" is the default, and the parser is
        // permissive — anything unrecognised falls through here.
        _ => wgpu::ErrorFilter::Validation,
    }
}

/// `device.pushErrorScope(filter) -> undefined` — synchronous. Filter
/// is `"validation"` (default) / `"out-of-memory"` / `"internal"`,
/// matching the spec.
///
/// # Safety
///
/// `filter_ptr` must be null or a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_device_push_error_scope(
    device_handle: Handle,
    filter_ptr: *const StringHeader,
) {
    let filter = read_str(filter_ptr).unwrap_or_else(|| "validation".to_string());
    let _ = with_handle::<WGPUDevice, _, _>(device_handle, |d| {
        if let Some(scope) = guarded(None, || Some(d.0.push_error_scope(parse_error_filter(&filter)))) {
            d.1.lock().push(scope);
        }
    });
}

/// `device.popErrorScope() -> Promise<GPUError | null>` — resolves
/// with a JSON-encoded `{type, message}` describing the captured
/// error, or the empty string when the scope captured nothing (which
/// the call site can map to `null`, matching the spec).
///
/// bgpu's scopes belong to the thread that pushed them, and its `pop`
/// is ready at once, so the scope is popped here on the JS thread and
/// the promise settles from it. Popping with no scope pushed rejects, as
/// the spec's `OperationError`.
#[no_mangle]
pub extern "C" fn js_webgpu_device_pop_error_scope(device_handle: Handle) -> *mut Promise {
    let promise = JsPromise::new();
    let raw = promise.as_raw();
    {
        let outcome: Option<Option<wgpu::Error>> =
            match with_handle::<WGPUDevice, _, _>(device_handle, |d| d.1.lock().pop()) {
                Some(Some(scope)) => Some(guarded(None, || pollster::block_on(scope.pop()))),
                Some(None) => {
                    promise.reject_string("webgpu popErrorScope: no error scope pushed");
                    return raw;
                }
                None => None,
            };
        match outcome {
            Some(Some(err)) => {
                // Wrap the error into a `{type, message}` JSON blob —
                // matches the GPUError union the spec uses
                // (GPUValidationError / GPUOutOfMemoryError /
                // GPUInternalError).
                let (kind, msg) = match &err {
                    wgpu::Error::OutOfMemory { .. } => ("out-of-memory", err.to_string()),
                    wgpu::Error::Validation { .. } => ("validation", err.to_string()),
                    wgpu::Error::Internal { .. } => ("internal", err.to_string()),
                };
                let json = format!(
                    "{{\"type\":\"{}\",\"message\":{}}}",
                    kind,
                    serde_json::to_string(&msg).unwrap_or_else(|_| "\"\"".into())
                );
                promise.resolve_with(move || alloc_str_value(&json));
            }
            Some(None) => promise.resolve_with(|| alloc_str_value("")),
            None => promise.reject_string("webgpu popErrorScope: invalid device handle"),
        }
    }
    raw
}

// ════════════════════════════════════════════════════════════════════
// Texture / TextureView / Sampler
// ════════════════════════════════════════════════════════════════════

#[derive(Deserialize)]
struct Extent3dDesc {
    width: u32,
    #[serde(default = "default_one")]
    height: u32,
    #[serde(rename = "depthOrArrayLayers", default = "default_one")]
    depth_or_array_layers: u32,
}
fn default_one() -> u32 {
    1
}

#[derive(Deserialize)]
struct TextureDescriptor {
    #[serde(default)]
    label: Option<String>,
    size: Extent3dDesc,
    #[serde(rename = "mipLevelCount", default = "default_one")]
    mip_level_count: u32,
    #[serde(rename = "sampleCount", default = "default_one")]
    sample_count: u32,
    #[serde(default)]
    dimension: Option<String>,
    format: Format,
    usage: u32,
    #[serde(rename = "viewFormats", default)]
    view_formats: Vec<Format>,
}

fn parse_texture_dimension(s: Option<&str>) -> wgpu::TextureDimension {
    match s.unwrap_or("2d") {
        "1d" => wgpu::TextureDimension::D1,
        "3d" => wgpu::TextureDimension::D3,
        _ => wgpu::TextureDimension::D2,
    }
}

/// `device.createTexture(descriptor) -> GPUTexture` — synchronous.
///
/// # Safety
///
/// `descriptor_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_device_create_texture(
    device_handle: Handle,
    descriptor_ptr: *const StringHeader,
) -> Handle {
    let Some(json) = read_str(descriptor_ptr) else {
        return 0;
    };
    let desc: TextureDescriptor = match serde_json::from_str(&json) {
        Ok(d) => d,
        Err(e) => {
            report_on(device_handle, format!("createTexture: {e}"));
            return 0;
        }
    };

    register_made(with_handle::<WGPUDevice, _, _>(device_handle, |d| guarded(None, || {
        let view_formats: Vec<wgpu::TextureFormat> = desc
            .view_formats
            .iter()
            .map(|f| f.0)
            .collect();
        let texture = d.0.create_texture(&wgpu::TextureDescriptor {
            label: desc.label.as_deref(),
            size: wgpu::Extent3d {
                width: desc.size.width,
                height: desc.size.height,
                depth_or_array_layers: desc.size.depth_or_array_layers,
            },
            mip_level_count: desc.mip_level_count.max(1),
            sample_count: desc.sample_count.max(1),
            dimension: parse_texture_dimension(desc.dimension.as_deref()),
            format: desc.format.0,
            usage: wgpu::TextureUsages::from_bits_truncate(desc.usage),
            view_formats: &view_formats,
        });
        made(WGPUTexture(texture, d.0.clone()))
    }))
    )
}

#[derive(Deserialize, Default)]
struct TextureViewDescriptor {
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    format: Option<Format>,
    #[serde(rename = "dimension", default)]
    dimension: Option<String>,
    #[serde(rename = "aspect", default)]
    aspect: Option<String>,
    #[serde(rename = "baseMipLevel", default)]
    base_mip_level: u32,
    #[serde(rename = "mipLevelCount", default)]
    mip_level_count: u32,
    #[serde(rename = "baseArrayLayer", default)]
    base_array_layer: u32,
    #[serde(rename = "arrayLayerCount", default)]
    array_layer_count: u32,
}

fn parse_texture_aspect(s: Option<&str>) -> wgpu::TextureAspect {
    match s.unwrap_or("all") {
        "stencil-only" => wgpu::TextureAspect::StencilOnly,
        "depth-only" => wgpu::TextureAspect::DepthOnly,
        _ => wgpu::TextureAspect::All,
    }
}

/// `texture.createView(descriptor?) -> GPUTextureView` — synchronous.
/// `descriptor_ptr` may be null/empty for a default view (most common
/// case when binding the whole texture as a render attachment).
///
/// # Safety
///
/// `descriptor_ptr` must be null or a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_texture_create_view(
    texture_handle: Handle,
    descriptor_ptr: *const StringHeader,
) -> Handle {
    let parsed: Result<TextureViewDescriptor, String> = match read_str(descriptor_ptr) {
        Some(json) if !json.is_empty() && json != "undefined" && json != "null" => {
            serde_json::from_str(&json).map_err(|e| format!("createView: {e}"))
        }
        _ => Ok(TextureViewDescriptor::default()),
    };
    let parsed = match parsed {
        Ok(p) => p,
        Err(why) => {
            // A descriptor that cannot be read gives no view: a validation
            // error on the texture's device.
            let reported = with_handle::<WGPUTexture, _, _>(texture_handle, |t| {
                t.1.report_validation_error(why.clone())
            });
            if reported.is_none() {
                eprintln!("webgpu: {why}");
            }
            return 0;
        }
    };

    // Build a view from whichever texture the handle names. It is
    // registered after the lookup returns (see [`register_made`]).
    let make = |tex: &wgpu::Texture| -> Option<WGPUTextureView> {
        let view = guarded(None, || Some(tex.create_view(&wgpu::TextureViewDescriptor {
            label: parsed.label.as_deref(),
            format: parsed.format.map(|f| f.0),
            dimension: parsed
                .dimension
                .as_deref()
                .map(|s| parse_view_dimension(Some(s))),
            usage: None,
            aspect: parse_texture_aspect(parsed.aspect.as_deref()),
            base_mip_level: parsed.base_mip_level,
            mip_level_count: if parsed.mip_level_count == 0 {
                None
            } else {
                Some(parsed.mip_level_count)
            },
            base_array_layer: parsed.base_array_layer,
            array_layer_count: if parsed.array_layer_count == 0 {
                None
            } else {
                Some(parsed.array_layer_count)
            },
        })));
        view.map(WGPUTextureView)
    };

    // A normal device texture.
    if let Some(view) = with_handle::<WGPUTexture, _, _>(texture_handle, |t| make(&t.0)) {
        return view.map_or(0, register_handle);
    }
    // A swapchain texture from `surfaceGetCurrentTexture` — the live
    // `SurfaceTexture` lives on the surface (it isn't cloneable), so
    // borrow it back through the parent handle.
    let Some(surface_handle) =
        with_handle::<WGPUSurfaceTexture, _, _>(texture_handle, |st| st.surface_handle)
    else {
        return 0;
    };
    let Some(view) = with_handle::<WGPUSurface, _, _>(surface_handle, |s| {
        s.current.lock().as_ref().and_then(|frame| make(&frame.texture))
    })
    .flatten() else {
        return 0;
    };
    // The view holds the frame's image: the surface frees it with the frame.
    let view_handle = register_handle(view);
    let _ = with_handle::<WGPUSurface, _, _>(surface_handle, |s| {
        s.frame_views.lock().push(view_handle)
    });
    view_handle
}

/// `texture.destroy()` — as `buffer.destroy()`: bgpu's destroy, then the
/// handle is freed, and a later use is a validation error. Idempotent.
#[no_mangle]
pub extern "C" fn js_webgpu_texture_destroy(texture_handle: Handle) {
    let _ = with_handle::<WGPUTexture, _, _>(texture_handle, |t| guarded((), || t.0.destroy()));
    let _ = take_handle::<WGPUTexture>(texture_handle);
    drop_handle(texture_handle);
}

#[derive(Deserialize)]
struct SamplerDescriptor {
    #[serde(default)]
    label: Option<String>,
    #[serde(rename = "addressModeU", default)]
    address_mode_u: Option<String>,
    #[serde(rename = "addressModeV", default)]
    address_mode_v: Option<String>,
    #[serde(rename = "addressModeW", default)]
    address_mode_w: Option<String>,
    #[serde(rename = "magFilter", default)]
    mag_filter: Option<String>,
    #[serde(rename = "minFilter", default)]
    min_filter: Option<String>,
    #[serde(rename = "mipmapFilter", default)]
    mipmap_filter: Option<String>,
    #[serde(rename = "lodMinClamp", default)]
    lod_min_clamp: f32,
    #[serde(rename = "lodMaxClamp", default = "default_lod_max")]
    lod_max_clamp: f32,
    #[serde(default)]
    compare: Option<String>,
    #[serde(rename = "maxAnisotropy", default = "default_one")]
    max_anisotropy: u32,
}
/// An omitted descriptor is the spec's defaults, the same as `{}`: a
/// derived `Default` would give 0 where the serde defaults give
/// `lodMaxClamp` 32 and `maxAnisotropy` 1.
impl Default for SamplerDescriptor {
    fn default() -> Self {
        serde_json::from_str("{}").expect("every field has a default")
    }
}

/// An omitted `multisample` is `{}`: count 1, mask all ones. A derived
/// `Default` gave mask 0, which Vulkan honours by discarding every
/// fragment (Metal ignores the mask at one sample).
impl Default for MultisampleStateDesc {
    fn default() -> Self {
        serde_json::from_str("{}").expect("every field has a default")
    }
}

fn default_lod_max() -> f32 {
    32.0
}

fn parse_address_mode(s: Option<&str>) -> wgpu::AddressMode {
    match s.unwrap_or("clamp-to-edge") {
        "repeat" => wgpu::AddressMode::Repeat,
        "mirror-repeat" => wgpu::AddressMode::MirrorRepeat,
        _ => wgpu::AddressMode::ClampToEdge,
    }
}

fn parse_filter_mode(s: Option<&str>) -> wgpu::FilterMode {
    match s.unwrap_or("nearest") {
        "linear" => wgpu::FilterMode::Linear,
        _ => wgpu::FilterMode::Nearest,
    }
}

fn parse_compare_function(s: &str) -> wgpu::CompareFunction {
    match s {
        "never" => wgpu::CompareFunction::Never,
        "less" => wgpu::CompareFunction::Less,
        "equal" => wgpu::CompareFunction::Equal,
        "less-equal" => wgpu::CompareFunction::LessEqual,
        "greater" => wgpu::CompareFunction::Greater,
        "not-equal" => wgpu::CompareFunction::NotEqual,
        "greater-equal" => wgpu::CompareFunction::GreaterEqual,
        _ => wgpu::CompareFunction::Always,
    }
}

/// `device.createSampler(descriptor?) -> GPUSampler` — synchronous.
/// All fields are optional; defaults match the spec (clamp-to-edge,
/// nearest, no compare, anisotropy 1).
///
/// # Safety
///
/// `descriptor_ptr` must be null or a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_device_create_sampler(
    device_handle: Handle,
    descriptor_ptr: *const StringHeader,
) -> Handle {
    let desc: SamplerDescriptor = match read_str(descriptor_ptr) {
        Some(json) if !json.is_empty() => serde_json::from_str(&json).unwrap_or_default(),
        _ => SamplerDescriptor::default(),
    };

    register_made(with_handle::<WGPUDevice, _, _>(device_handle, |d| guarded(None, || {
        let sampler = d.0.create_sampler(&wgpu::SamplerDescriptor {
            label: desc.label.as_deref(),
            address_mode_u: parse_address_mode(desc.address_mode_u.as_deref()),
            address_mode_v: parse_address_mode(desc.address_mode_v.as_deref()),
            address_mode_w: parse_address_mode(desc.address_mode_w.as_deref()),
            mag_filter: parse_filter_mode(desc.mag_filter.as_deref()),
            min_filter: parse_filter_mode(desc.min_filter.as_deref()),
            mipmap_filter: match desc.mipmap_filter.as_deref().unwrap_or("nearest") {
                "linear" => wgpu::MipmapFilterMode::Linear,
                _ => wgpu::MipmapFilterMode::Nearest,
            },
            lod_min_clamp: desc.lod_min_clamp,
            lod_max_clamp: desc.lod_max_clamp,
            compare: desc.compare.as_deref().map(parse_compare_function),
            anisotropy_clamp: desc.max_anisotropy.max(1) as u16,
            border_color: None,
        });
        made(WGPUSampler(sampler))
    }))
    )
}

// ════════════════════════════════════════════════════════════════════
// Render Pipeline
// ════════════════════════════════════════════════════════════════════

#[derive(Deserialize)]
struct VertexAttributeDesc {
    format: String,
    offset: u64,
    #[serde(rename = "shaderLocation")]
    shader_location: u32,
}

#[derive(Deserialize)]
struct VertexBufferLayoutDesc {
    #[serde(rename = "arrayStride")]
    array_stride: u64,
    #[serde(rename = "stepMode", default)]
    step_mode: Option<String>,
    attributes: Vec<VertexAttributeDesc>,
}

#[derive(Deserialize)]
struct VertexStateDesc {
    module: i64,
    #[serde(rename = "entryPoint", default)]
    entry_point: Option<String>,
    #[serde(default, deserialize_with = "de_constants")]
    constants: Vec<(String, f64)>,
    #[serde(default)]
    buffers: Vec<VertexBufferLayoutDesc>,
}

#[derive(Deserialize, Default)]
struct PrimitiveStateDesc {
    #[serde(default)]
    topology: Option<String>,
    #[serde(rename = "stripIndexFormat", default)]
    strip_index_format: Option<String>,
    #[serde(rename = "frontFace", default)]
    front_face: Option<String>,
    #[serde(rename = "cullMode", default)]
    cull_mode: Option<String>,
    #[serde(rename = "unclippedDepth", default)]
    unclipped_depth: bool,
}

#[derive(Deserialize)]
struct StencilFaceStateDesc {
    #[serde(default)]
    compare: Option<String>,
    #[serde(rename = "failOp", default)]
    fail_op: Option<String>,
    #[serde(rename = "depthFailOp", default)]
    depth_fail_op: Option<String>,
    #[serde(rename = "passOp", default)]
    pass_op: Option<String>,
}

#[derive(Deserialize)]
struct DepthStencilStateDesc {
    format: Format,
    #[serde(rename = "depthWriteEnabled", default)]
    depth_write_enabled: bool,
    #[serde(rename = "depthCompare", default)]
    depth_compare: Option<String>,
    #[serde(rename = "stencilFront", default)]
    stencil_front: Option<StencilFaceStateDesc>,
    #[serde(rename = "stencilBack", default)]
    stencil_back: Option<StencilFaceStateDesc>,
    #[serde(rename = "stencilReadMask", default = "default_stencil_mask")]
    stencil_read_mask: u32,
    #[serde(rename = "stencilWriteMask", default = "default_stencil_mask")]
    stencil_write_mask: u32,
    #[serde(rename = "depthBias", default)]
    depth_bias: i32,
    #[serde(rename = "depthBiasSlopeScale", default)]
    depth_bias_slope_scale: f32,
    #[serde(rename = "depthBiasClamp", default)]
    depth_bias_clamp: f32,
}
fn default_stencil_mask() -> u32 {
    0xFFFF_FFFF
}

#[derive(Deserialize)]
struct MultisampleStateDesc {
    #[serde(default = "default_one")]
    count: u32,
    #[serde(default = "default_mask_u64")]
    mask: u64,
    #[serde(rename = "alphaToCoverageEnabled", default)]
    alpha_to_coverage_enabled: bool,
}
fn default_mask_u64() -> u64 {
    !0u64
}

#[derive(Deserialize)]
struct BlendComponentDesc {
    #[serde(rename = "srcFactor", default)]
    src_factor: Option<String>,
    #[serde(rename = "dstFactor", default)]
    dst_factor: Option<String>,
    #[serde(default)]
    operation: Option<String>,
}

#[derive(Deserialize)]
struct BlendStateDesc {
    color: BlendComponentDesc,
    alpha: BlendComponentDesc,
}

#[derive(Deserialize)]
struct ColorTargetStateDesc {
    format: Format,
    #[serde(default)]
    blend: Option<BlendStateDesc>,
    #[serde(rename = "writeMask", default = "default_write_mask_u32")]
    write_mask: u32,
}
fn default_write_mask_u32() -> u32 {
    0xF
}

#[derive(Deserialize)]
struct FragmentStateDesc {
    module: i64,
    #[serde(rename = "entryPoint", default)]
    entry_point: Option<String>,
    #[serde(default, deserialize_with = "de_constants")]
    constants: Vec<(String, f64)>,
    targets: Vec<Option<ColorTargetStateDesc>>,
}

#[derive(Deserialize)]
struct RenderPipelineDescriptor {
    #[serde(default)]
    label: Option<String>,
    layout: serde_json::Value,
    vertex: VertexStateDesc,
    #[serde(default)]
    primitive: PrimitiveStateDesc,
    #[serde(rename = "depthStencil", default)]
    depth_stencil: Option<DepthStencilStateDesc>,
    #[serde(default)]
    multisample: MultisampleStateDesc,
    #[serde(default)]
    fragment: Option<FragmentStateDesc>,
}

fn parse_vertex_format(s: &str) -> wgpu::VertexFormat {
    use wgpu::VertexFormat::*;
    match s {
        "uint8x2" => Uint8x2,
        "uint8x4" => Uint8x4,
        "sint8x2" => Sint8x2,
        "sint8x4" => Sint8x4,
        "unorm8x2" => Unorm8x2,
        "unorm8x4" => Unorm8x4,
        "snorm8x2" => Snorm8x2,
        "snorm8x4" => Snorm8x4,
        "uint16x2" => Uint16x2,
        "uint16x4" => Uint16x4,
        "sint16x2" => Sint16x2,
        "sint16x4" => Sint16x4,
        "unorm16x2" => Unorm16x2,
        "unorm16x4" => Unorm16x4,
        "snorm16x2" => Snorm16x2,
        "snorm16x4" => Snorm16x4,
        "float16x2" => Float16x2,
        "float16x4" => Float16x4,
        "float32" => Float32,
        "float32x2" => Float32x2,
        "float32x3" => Float32x3,
        "float32x4" => Float32x4,
        "uint32" => Uint32,
        "uint32x2" => Uint32x2,
        "uint32x3" => Uint32x3,
        "uint32x4" => Uint32x4,
        "sint32" => Sint32,
        "sint32x2" => Sint32x2,
        "sint32x3" => Sint32x3,
        "sint32x4" => Sint32x4,
        // Fallback for unknown — same defaulting strategy as
        // texture-format parsing; v0.3 will harden this.
        _ => Float32,
    }
}

fn parse_step_mode(s: Option<&str>) -> wgpu::VertexStepMode {
    match s.unwrap_or("vertex") {
        "instance" => wgpu::VertexStepMode::Instance,
        _ => wgpu::VertexStepMode::Vertex,
    }
}

fn parse_topology(s: Option<&str>) -> wgpu::PrimitiveTopology {
    match s.unwrap_or("triangle-list") {
        "point-list" => wgpu::PrimitiveTopology::PointList,
        "line-list" => wgpu::PrimitiveTopology::LineList,
        "line-strip" => wgpu::PrimitiveTopology::LineStrip,
        "triangle-strip" => wgpu::PrimitiveTopology::TriangleStrip,
        _ => wgpu::PrimitiveTopology::TriangleList,
    }
}

fn parse_index_format(s: &str) -> wgpu::IndexFormat {
    match s {
        "uint16" => wgpu::IndexFormat::Uint16,
        _ => wgpu::IndexFormat::Uint32,
    }
}

fn parse_front_face(s: Option<&str>) -> wgpu::FrontFace {
    match s.unwrap_or("ccw") {
        "cw" => wgpu::FrontFace::Cw,
        _ => wgpu::FrontFace::Ccw,
    }
}

fn parse_cull_mode(s: Option<&str>) -> Option<wgpu::Face> {
    match s.unwrap_or("none") {
        "front" => Some(wgpu::Face::Front),
        "back" => Some(wgpu::Face::Back),
        _ => None,
    }
}

fn parse_blend_factor(s: Option<&str>) -> wgpu::BlendFactor {
    match s.unwrap_or("one") {
        "zero" => wgpu::BlendFactor::Zero,
        "src" => wgpu::BlendFactor::Src,
        "one-minus-src" => wgpu::BlendFactor::OneMinusSrc,
        "src-alpha" => wgpu::BlendFactor::SrcAlpha,
        "one-minus-src-alpha" => wgpu::BlendFactor::OneMinusSrcAlpha,
        "dst" => wgpu::BlendFactor::Dst,
        "one-minus-dst" => wgpu::BlendFactor::OneMinusDst,
        "dst-alpha" => wgpu::BlendFactor::DstAlpha,
        "one-minus-dst-alpha" => wgpu::BlendFactor::OneMinusDstAlpha,
        "src-alpha-saturated" => wgpu::BlendFactor::SrcAlphaSaturated,
        "constant" => wgpu::BlendFactor::Constant,
        "one-minus-constant" => wgpu::BlendFactor::OneMinusConstant,
        _ => wgpu::BlendFactor::One,
    }
}

fn parse_blend_op(s: Option<&str>) -> wgpu::BlendOperation {
    match s.unwrap_or("add") {
        "subtract" => wgpu::BlendOperation::Subtract,
        "reverse-subtract" => wgpu::BlendOperation::ReverseSubtract,
        "min" => wgpu::BlendOperation::Min,
        "max" => wgpu::BlendOperation::Max,
        _ => wgpu::BlendOperation::Add,
    }
}

fn parse_blend_component(c: &BlendComponentDesc) -> wgpu::BlendComponent {
    wgpu::BlendComponent {
        src_factor: parse_blend_factor(c.src_factor.as_deref()),
        dst_factor: parse_blend_factor(c.dst_factor.as_deref()),
        operation: parse_blend_op(c.operation.as_deref()),
    }
}

fn parse_stencil_op(s: Option<&str>) -> wgpu::StencilOperation {
    match s.unwrap_or("keep") {
        "zero" => wgpu::StencilOperation::Zero,
        "replace" => wgpu::StencilOperation::Replace,
        "invert" => wgpu::StencilOperation::Invert,
        "increment-clamp" => wgpu::StencilOperation::IncrementClamp,
        "decrement-clamp" => wgpu::StencilOperation::DecrementClamp,
        "increment-wrap" => wgpu::StencilOperation::IncrementWrap,
        "decrement-wrap" => wgpu::StencilOperation::DecrementWrap,
        _ => wgpu::StencilOperation::Keep,
    }
}

fn parse_stencil_face(s: &Option<StencilFaceStateDesc>) -> wgpu::StencilFaceState {
    match s {
        Some(f) => wgpu::StencilFaceState {
            compare: f
                .compare
                .as_deref()
                .map(parse_compare_function)
                .unwrap_or(wgpu::CompareFunction::Always),
            fail_op: parse_stencil_op(f.fail_op.as_deref()),
            depth_fail_op: parse_stencil_op(f.depth_fail_op.as_deref()),
            pass_op: parse_stencil_op(f.pass_op.as_deref()),
        },
        None => wgpu::StencilFaceState::IGNORE,
    }
}

/// Build a `RenderPipeline` from a parsed descriptor, given the
/// already-resolved layout / vertex-module / fragment-module
/// pointers. Shared by the sync + async create paths.
unsafe fn build_render_pipeline(
    device: &wgpu::Device,
    desc: &RenderPipelineDescriptor,
    layout_ptr: Option<*const PipelineLayout>,
    vertex_module_ptr: *const ShaderModule,
    fragment_module_ptr: Option<*const ShaderModule>,
) -> wgpu::RenderPipeline {
    // Vertex buffers: collect attributes per-buffer first (they need
    // to outlive the `&` borrow inside `VertexBufferLayout`).
    let attrs_per_buffer: Vec<Vec<wgpu::VertexAttribute>> = desc
        .vertex
        .buffers
        .iter()
        .map(|b| {
            b.attributes
                .iter()
                .map(|a| wgpu::VertexAttribute {
                    format: parse_vertex_format(&a.format),
                    offset: a.offset,
                    shader_location: a.shader_location,
                })
                .collect()
        })
        .collect();
    let vertex_buffers: Vec<wgpu::VertexBufferLayout> = desc
        .vertex
        .buffers
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::VertexBufferLayout {
            array_stride: b.array_stride,
            step_mode: parse_step_mode(b.step_mode.as_deref()),
            attributes: &attrs_per_buffer[i],
        })
        .collect();

    // As the spec: an omitted entry point names the module's only one.
    let vertex_entry = desc.vertex.entry_point.as_deref();

    let primitive = wgpu::PrimitiveState {
        topology: parse_topology(desc.primitive.topology.as_deref()),
        strip_index_format: desc
            .primitive
            .strip_index_format
            .as_deref()
            .map(parse_index_format),
        front_face: parse_front_face(desc.primitive.front_face.as_deref()),
        cull_mode: parse_cull_mode(desc.primitive.cull_mode.as_deref()),
        unclipped_depth: desc.primitive.unclipped_depth,
        polygon_mode: wgpu::PolygonMode::Fill,
        conservative: false,
    };

    let depth_stencil = desc.depth_stencil.as_ref().map(|ds| wgpu::DepthStencilState {
        format: ds.format.0,
        depth_write_enabled: Some(ds.depth_write_enabled),
        depth_compare: Some(
            ds.depth_compare
                .as_deref()
                .map(parse_compare_function)
                .unwrap_or(wgpu::CompareFunction::Always),
        ),
        stencil: wgpu::StencilState {
            front: parse_stencil_face(&ds.stencil_front),
            back: parse_stencil_face(&ds.stencil_back),
            read_mask: ds.stencil_read_mask,
            write_mask: ds.stencil_write_mask,
        },
        bias: wgpu::DepthBiasState {
            constant: ds.depth_bias,
            slope_scale: ds.depth_bias_slope_scale,
            clamp: ds.depth_bias_clamp,
        },
    });

    let multisample = wgpu::MultisampleState {
        count: desc.multisample.count.max(1),
        mask: desc.multisample.mask,
        alpha_to_coverage_enabled: desc.multisample.alpha_to_coverage_enabled,
    };

    let fragment_targets: Vec<Option<wgpu::ColorTargetState>> = desc
        .fragment
        .as_ref()
        .map(|f| {
            f.targets
                .iter()
                .map(|t| {
                    t.as_ref().map(|t| wgpu::ColorTargetState {
                        format: t.format.0,
                        blend: t.blend.as_ref().map(|b| wgpu::BlendState {
                            color: parse_blend_component(&b.color),
                            alpha: parse_blend_component(&b.alpha),
                        }),
                        write_mask: wgpu::ColorWrites::from_bits_truncate(t.write_mask),
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let fragment_entry = desc.fragment.as_ref().and_then(|f| f.entry_point.as_deref());
    let fragment_constants = desc.fragment.as_ref().map(|f| constant_refs(&f.constants)).unwrap_or_default();
    let vertex_constants = constant_refs(&desc.vertex.constants);

    let fragment_state =
        if let (Some(fmp), Some(_)) = (fragment_module_ptr, desc.fragment.as_ref()) {
            Some(wgpu::FragmentState {
                module: &*fmp,
                entry_point: fragment_entry,
                compilation_options: wgpu::PipelineCompilationOptions { constants: &fragment_constants, ..Default::default() },
                targets: &fragment_targets,
            })
        } else {
            None
        };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: desc.label.as_deref(),
        layout: layout_ptr.map(|p| &*p),
        vertex: wgpu::VertexState {
            module: &*vertex_module_ptr,
            entry_point: vertex_entry,
            compilation_options: wgpu::PipelineCompilationOptions { constants: &vertex_constants, ..Default::default() },
            buffers: &vertex_buffers,
        },
        primitive,
        depth_stencil,
        multisample,
        fragment: fragment_state,
        multiview_mask: None,
        cache: None,
    })
}

/// Resolve a `RenderPipelineDescriptor`'s handle fields to raw
/// pointers (registry-pinned). Returns `None` if any handle is bad.
/// Shared by sync + async create paths.
fn resolve_render_pipeline_handles(
    desc: &RenderPipelineDescriptor,
) -> Option<(
    Option<*const PipelineLayout>,
    *const ShaderModule,
    Option<*const ShaderModule>,
    bool, // layout was explicit (not "auto")
)> {
    let layout_explicit = matches!(desc.layout, serde_json::Value::Number(_));
    let layout_ptr: Option<*const PipelineLayout> = match &desc.layout {
        serde_json::Value::String(s) if s == "auto" => None,
        serde_json::Value::Number(n) => with_handle::<WGPUPipelineLayout, _, _>(
            n.as_i64().unwrap_or(0),
            |pl| &pl.0 as *const _,
        ),
        _ => return None,
    };
    if layout_explicit && layout_ptr.is_none() {
        return None;
    }
    let vmodule_ptr = with_handle::<WGPUShaderModule, _, _>(desc.vertex.module, |m| {
        &m.0 as *const ShaderModule
    })?;
    let fmodule_ptr = match &desc.fragment {
        Some(f) => Some(with_handle::<WGPUShaderModule, _, _>(f.module, |m| {
            &m.0 as *const ShaderModule
        })?),
        None => None,
    };
    Some((layout_ptr, vmodule_ptr, fmodule_ptr, layout_explicit))
}

/// `device.createRenderPipeline(descriptor) -> GPURenderPipeline` —
/// synchronous. The descriptor mirrors `GPURenderPipelineDescriptor`
/// from the spec — vertex / fragment / primitive / depthStencil /
/// multisample, with `"auto"` or a `GPUPipelineLayout` handle for
/// `layout`.
///
/// # Safety
///
/// `descriptor_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_device_create_render_pipeline(
    device_handle: Handle,
    descriptor_ptr: *const StringHeader,
) -> Handle {
    let Some(json) = read_str(descriptor_ptr) else {
        return 0;
    };
    let desc: RenderPipelineDescriptor = match serde_json::from_str(&json) {
        Ok(d) => d,
        Err(e) => {
            report_on(device_handle, format!("createRenderPipeline: {e}"));
            return 0;
        }
    };
    let Some((layout_ptr, vmod_ptr, fmod_ptr, _)) = resolve_render_pipeline_handles(&desc) else {
        return 0;
    };

    register_made(with_handle::<WGPUDevice, _, _>(device_handle, |d| guarded(None, || {
        let pipeline = build_render_pipeline(&d.0, &desc, layout_ptr, vmod_ptr, fmod_ptr);
        made(WGPURenderPipeline(pipeline))
    }))
    )
}

/// `pipeline.getBindGroupLayout(index) -> GPUBindGroupLayout` —
/// synchronous accessor for render pipelines (mirrors the compute
/// version above).
#[no_mangle]
pub extern "C" fn js_webgpu_render_pipeline_get_bind_group_layout(
    pipeline_handle: Handle,
    index: u32,
) -> Handle {
    register_made(with_handle::<WGPURenderPipeline, _, _>(pipeline_handle, |p| {
        guarded(None, || {
            let bgl = p.0.get_bind_group_layout(index);
            made(WGPUBindGroupLayout(bgl))
        })
    })
    )
}

/// `device.createRenderPipelineAsync(descriptor) -> Promise<GPURenderPipeline>`.
/// wgpu has no native async pipeline-create, so we run the sync
/// build inside a `spawn_blocking` task — same effect as the browser's
/// async dispatch (the work happens off the JS thread; the user's
/// promise unblocks when the pipeline is ready).
///
/// # Safety
///
/// `descriptor_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_device_create_render_pipeline_async(
    device_handle: Handle,
    descriptor_ptr: *const StringHeader,
) -> *mut Promise {
    let promise = JsPromise::new();
    let raw = promise.as_raw();
    let Some(json) = read_str(descriptor_ptr) else {
        promise.reject_string("webgpu createRenderPipelineAsync: missing descriptor");
        return raw;
    };
    // The error scopes pushed on the JS thread, carried to the worker, so
    // they catch the pipeline's errors. Await the pipeline before popping.
    let Some(carried) =
        with_handle::<WGPUDevice, _, _>(device_handle, |d| d.0.carry_error_scopes())
    else {
        promise.reject_string("webgpu createRenderPipelineAsync: invalid device handle");
        return raw;
    };

    spawn_blocking(move || carried.run(|| {
        let desc: RenderPipelineDescriptor = match serde_json::from_str(&json) {
            Ok(d) => d,
            Err(e) => {
                promise.reject_string(&format!(
                    "webgpu createRenderPipelineAsync: bad descriptor: {}",
                    e
                ));
                return;
            }
        };
        let Some((layout_ptr, vmod_ptr, fmod_ptr, _)) = resolve_render_pipeline_handles(&desc)
        else {
            promise.reject_string(
                "webgpu createRenderPipelineAsync: invalid layout / module handle",
            );
            return;
        };

        // A pipeline error rejects (`create_or_reason`); an error of
        // another kind goes to the carried scopes, or the device's handler.
        let outcome = with_handle::<WGPUDevice, _, _>(device_handle, |d| {
            create_or_reason(&d.0, || unsafe {
                build_render_pipeline(&d.0, &desc, layout_ptr, vmod_ptr, fmod_ptr)
            })
        })
        // Registered only once it is known to be good, so a rejected
        // pipeline leaves no handle behind; and after the lookup returns
        // (see [`register_made`]).
        .map(|made| made.map(|pipeline| register_handle(WGPURenderPipeline(pipeline))));
        match outcome {
            Some(Err(reason)) => {
                promise.reject_string(&format!("webgpu createRenderPipelineAsync: {reason}"))
            }
            Some(Ok(h)) => promise.resolve(JsValue::from_number(h as f64)),
            None => {
                promise.reject_string("webgpu createRenderPipelineAsync: invalid device handle")
            }
        }
    }));
    raw
}

/// `device.createComputePipelineAsync(descriptor) -> Promise<GPUComputePipeline>`.
/// Same dispatch model as the render variant — wgpu compiles the
/// pipeline synchronously, we run it off the JS thread via
/// `spawn_blocking`.
///
/// # Safety
///
/// `descriptor_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_device_create_compute_pipeline_async(
    device_handle: Handle,
    descriptor_ptr: *const StringHeader,
) -> *mut Promise {
    let promise = JsPromise::new();
    let raw = promise.as_raw();
    let Some(json) = read_str(descriptor_ptr) else {
        promise.reject_string("webgpu createComputePipelineAsync: missing descriptor");
        return raw;
    };
    // The error scopes pushed on the JS thread, carried to the worker, so
    // they catch the pipeline's errors. Await the pipeline before popping.
    let Some(carried) =
        with_handle::<WGPUDevice, _, _>(device_handle, |d| d.0.carry_error_scopes())
    else {
        promise.reject_string("webgpu createComputePipelineAsync: invalid device handle");
        return raw;
    };

    spawn_blocking(move || carried.run(|| {
        let desc: ComputePipelineDescriptor = match serde_json::from_str(&json) {
            Ok(d) => d,
            Err(e) => {
                promise.reject_string(&format!(
                    "webgpu createComputePipelineAsync: bad descriptor: {}",
                    e
                ));
                return;
            }
        };

        let layout_ptr: Option<*const PipelineLayout> = match &desc.layout {
            serde_json::Value::String(s) if s == "auto" => None,
            serde_json::Value::Number(n) => with_handle::<WGPUPipelineLayout, _, _>(
                n.as_i64().unwrap_or(0),
                |pl| &pl.0 as *const _,
            ),
            _ => {
                promise.reject_string("webgpu createComputePipelineAsync: bad layout");
                return;
            }
        };
        let layout_explicit = matches!(desc.layout, serde_json::Value::Number(_));
        if layout_explicit && layout_ptr.is_none() {
            promise.reject_string("webgpu createComputePipelineAsync: invalid layout handle");
            return;
        }
        let module_ptr = match with_handle::<WGPUShaderModule, _, _>(desc.compute.module, |m| {
            &m.0 as *const ShaderModule
        }) {
            Some(p) => p,
            None => {
                promise.reject_string(
                    "webgpu createComputePipelineAsync: invalid shader module handle",
                );
                return;
            }
        };
        let entry_point = desc.compute.entry_point.as_deref();
        let constants = constant_refs(&desc.compute.constants);

        // As `createRenderPipelineAsync`.
        let outcome = with_handle::<WGPUDevice, _, _>(device_handle, |d| create_or_reason(&d.0, || {
            d.0.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: desc.label.as_deref(),
                layout: layout_ptr.map(|p| unsafe { &*p }),
                module: unsafe { &*module_ptr },
                entry_point,
                compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() },
                cache: None,
            })
        }))
        .map(|made| made.map(|pipeline| register_handle(WGPUComputePipeline(pipeline))));
        match outcome {
            Some(Err(reason)) => {
                promise.reject_string(&format!("webgpu createComputePipelineAsync: {reason}"))
            }
            Some(Ok(h)) => promise.resolve(JsValue::from_number(h as f64)),
            None => {
                promise.reject_string(
                    "webgpu createComputePipelineAsync: invalid device handle",
                )
            }
        }
    }));
    raw
}

// ════════════════════════════════════════════════════════════════════
// Render Pass + draw / set ops
// ════════════════════════════════════════════════════════════════════

#[derive(Deserialize)]
struct RenderPassColorAttachmentDesc {
    view: i64,
    /// The slice of a 3D view the pass draws into.
    #[serde(rename = "depthSlice", default)]
    depth_slice: Option<u32>,
    #[serde(rename = "resolveTarget", default)]
    resolve_target: Option<i64>,
    /// `"clear"` or `"load"` per the spec.
    #[serde(rename = "loadOp", default)]
    load_op: Option<String>,
    /// `"store"` or `"discard"` per the spec.
    #[serde(rename = "storeOp", default)]
    store_op: Option<String>,
    /// Spec wire shape: `{r,g,b,a}` (numbers in 0..=1 for unorm formats).
    #[serde(rename = "clearValue", default)]
    clear_value: Option<ColorClearValue>,
}

#[derive(Deserialize)]
struct ColorClearValue {
    #[serde(default)]
    r: f64,
    #[serde(default)]
    g: f64,
    #[serde(default)]
    b: f64,
    #[serde(default)]
    a: f64,
}

// The stencil fields and the read-only flags are parsed so a spec
// descriptor deserializes, but bgpu's `DepthTarget` has no place for them
// yet (see `beginRenderPass`).
#[derive(Deserialize)]
#[allow(dead_code)]
struct RenderPassDepthStencilAttachmentDesc {
    view: i64,
    #[serde(rename = "depthClearValue", default)]
    depth_clear_value: f32,
    #[serde(rename = "depthLoadOp", default)]
    depth_load_op: Option<String>,
    #[serde(rename = "depthStoreOp", default)]
    depth_store_op: Option<String>,
    #[serde(rename = "depthReadOnly", default)]
    depth_read_only: bool,
    #[serde(rename = "stencilClearValue", default)]
    stencil_clear_value: u32,
    #[serde(rename = "stencilLoadOp", default)]
    stencil_load_op: Option<String>,
    #[serde(rename = "stencilStoreOp", default)]
    stencil_store_op: Option<String>,
    #[serde(rename = "stencilReadOnly", default)]
    stencil_read_only: bool,
}

#[derive(Deserialize)]
struct RenderPassDescriptor {
    #[serde(default)]
    label: Option<String>,
    #[serde(rename = "colorAttachments")]
    color_attachments: Vec<Option<RenderPassColorAttachmentDesc>>,
    #[serde(rename = "depthStencilAttachment", default)]
    depth_stencil_attachment: Option<RenderPassDepthStencilAttachmentDesc>,
    #[serde(rename = "occlusionQuerySet", default)]
    occlusion_query_set: Option<i64>,
    #[serde(rename = "timestampWrites", default)]
    timestamp_writes: Option<TimestampWritesDesc>,
}

/// The spec's `GPURenderPassTimestampWrites` / `GPUComputePassTimestampWrites`:
/// where a pass writes the time it began and ended.
#[derive(Deserialize)]
struct TimestampWritesDesc {
    #[serde(rename = "querySet")]
    query_set: i64,
    #[serde(rename = "beginningOfPassWriteIndex", default)]
    beginning: Option<u32>,
    #[serde(rename = "endOfPassWriteIndex", default)]
    end: Option<u32>,
}

/// The query set of a pass's `timestampWrites` with its two indices, or
/// why the pass cannot begin: an index past the set's end, or the same
/// index twice.
fn timestamp_writes(t: &TimestampWritesDesc) -> Result<(wgpu::QuerySet, Option<u32>, Option<u32>), String> {
    if let Some(why) = missing(&[(t.query_set, Kind::QuerySet)]) {
        return Err(why);
    }
    let Some((set, count)) = with_handle::<WGPUQuerySet, _, _>(t.query_set, |q| (q.0.clone(), q.1)) else {
        return Err("timestampWrites: the query set is gone".to_string());
    };
    for (name, index) in [("beginningOfPassWriteIndex", t.beginning), ("endOfPassWriteIndex", t.end)] {
        if let Some(i) = index.filter(|i| *i >= count) {
            return Err(format!("timestampWrites: {name} {i} is beyond the query set's {count} queries"));
        }
    }
    if t.beginning.is_some() && t.beginning == t.end {
        return Err("timestampWrites: both indices name the same query".to_string());
    }
    Ok((set, t.beginning, t.end))
}

fn parse_load_op_color(s: Option<&str>, clear: Option<&ColorClearValue>) -> wgpu::LoadOp<wgpu::Color> {
    match s.unwrap_or("clear") {
        "load" => wgpu::LoadOp::Load,
        _ => wgpu::LoadOp::Clear(match clear {
            Some(c) => wgpu::Color {
                r: c.r,
                g: c.g,
                b: c.b,
                a: c.a,
            },
            None => wgpu::Color::TRANSPARENT,
        }),
    }
}

fn parse_load_op_f32(s: Option<&str>, clear: f32) -> wgpu::LoadOp<f32> {
    match s.unwrap_or("clear") {
        "load" => wgpu::LoadOp::Load,
        _ => wgpu::LoadOp::Clear(clear),
    }
}

fn parse_store_op(s: Option<&str>) -> wgpu::StoreOp {
    match s.unwrap_or("store") {
        "discard" => wgpu::StoreOp::Discard,
        _ => wgpu::StoreOp::Store,
    }
}

/// `encoder.beginRenderPass(descriptor) -> GPURenderPassEncoder` —
/// synchronous. The pass owns the encoder until `pass.end()` gives it
/// back (see [`WGPUCommandEncoder`]).
///
/// # Safety
///
/// `descriptor_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_command_encoder_begin_render_pass(
    encoder_handle: Handle,
    descriptor_ptr: *const StringHeader,
) -> Handle {
    let Some(json) = read_str(descriptor_ptr) else {
        return 0;
    };
    let desc: RenderPassDescriptor = match serde_json::from_str(&json) {
        Ok(d) => d,
        Err(e) => {
            refuse_on_encoder(encoder_handle, "beginRenderPass", e.to_string());
            return 0;
        }
    };

    // Every view and the occlusion query set must name a live object:
    // otherwise the command is refused and the encoder is invalid.
    let mut named: Vec<(Handle, Kind)> = Vec::new();
    for att in desc.color_attachments.iter().flatten() {
        named.push((att.view, Kind::TextureView));
        if let Some(r) = att.resolve_target {
            named.push((r, Kind::TextureView));
        }
    }
    if let Some(d) = &desc.depth_stencil_attachment {
        named.push((d.view, Kind::TextureView));
    }
    if let Some(q) = desc.occlusion_query_set {
        named.push((q, Kind::QuerySet));
    }
    if let Some(t) = &desc.timestamp_writes {
        named.push((t.query_set, Kind::QuerySet));
    }
    if let Some(why) = missing(&named) {
        refuse_on_encoder(encoder_handle, "beginRenderPass", why);
        return 0;
    }

    // Resolve all texture-view + query-set handles up front so the
    // wgpu call only sees registry-pinned `&` references.
    let view_ptrs: Vec<Option<(*const wgpu::TextureView, Option<*const wgpu::TextureView>)>> = desc
        .color_attachments
        .iter()
        .map(|a| match a {
            Some(att) => {
                let v = with_handle::<WGPUTextureView, _, _>(att.view, |v| {
                    &v.0 as *const wgpu::TextureView
                })?;
                let r = match att.resolve_target {
                    Some(rh) => with_handle::<WGPUTextureView, _, _>(rh, |v| {
                        &v.0 as *const wgpu::TextureView
                    }),
                    None => None,
                };
                Some((v, r))
            }
            None => None,
        })
        .collect();
    if desc
        .color_attachments
        .iter()
        .zip(view_ptrs.iter())
        .any(|(a, p)| a.is_some() && p.is_none())
    {
        return 0;
    }

    let depth_view_ptr = match &desc.depth_stencil_attachment {
        Some(d) => {
            let v = with_handle::<WGPUTextureView, _, _>(d.view, |v| {
                &v.0 as *const wgpu::TextureView
            });
            let Some(v) = v else { return 0 };
            Some(v)
        }
        None => None,
    };
    let occlusion_qs_ptr = match desc.occlusion_query_set {
        Some(h) => with_handle::<WGPUQuerySet, _, _>(h, |q| &q.0 as *const wgpu::QuerySet),
        None => None,
    };

    if desc.occlusion_query_set.is_some() && occlusion_qs_ptr.is_none() {
        return 0;
    }

    let color: Vec<Option<ColorRecording>> = desc
        .color_attachments
        .iter()
        .zip(view_ptrs.iter())
        .map(|(att, ptrs)| match (att, ptrs) {
            (Some(att), Some((view_ptr, resolve_ptr))) => Some((
                unsafe { (**view_ptr).clone() },
                parse_load_op_color(att.load_op.as_deref(), att.clear_value.as_ref()),
                parse_store_op(att.store_op.as_deref()),
                resolve_ptr.map(|r| unsafe { (*r).clone() }),
                att.depth_slice,
            )),
            _ => None,
        })
        .collect();

    let depth: Option<DepthRecording> = match (&desc.depth_stencil_attachment, depth_view_ptr) {
        (Some(d), Some(vp)) => {
            // A depth attachment without depth ops (stencil-only or
            // depth-read-only in the spec) loads and keeps the depth.
            let (load, store) = if d.depth_load_op.is_some() || d.depth_store_op.is_some() {
                (
                    parse_load_op_f32(d.depth_load_op.as_deref(), d.depth_clear_value),
                    parse_store_op(d.depth_store_op.as_deref()),
                )
            } else {
                (wgpu::LoadOp::Load, wgpu::StoreOp::Store)
            };
            // The stencil's ops, when the pass says them (a format with a
            // stencil). Otherwise bgpu follows the depth's load.
            let stencil = if d.stencil_load_op.is_some() || d.stencil_store_op.is_some() {
                let load = match d.stencil_load_op.as_deref().unwrap_or("clear") {
                    "load" => wgpu::LoadOp::Load,
                    _ => wgpu::LoadOp::Clear(d.stencil_clear_value),
                };
                Some((load, parse_store_op(d.stencil_store_op.as_deref())))
            } else {
                None
            };
            Some((
                unsafe { (*vp).clone() },
                load,
                store,
                stencil,
                (d.depth_read_only, d.stencil_read_only),
            ))
        }
        _ => None,
    };

    let occlusion = occlusion_qs_ptr.map(|q| unsafe { (*q).clone() });
    let timestamps = match &desc.timestamp_writes {
        Some(t) => match timestamp_writes(t) {
            Ok(found) => Some(found),
            Err(why) => {
                refuse_on_encoder(encoder_handle, "beginRenderPass", why);
                return 0;
            }
        },
        None => None,
    };

    register_made(with_handle::<WGPUCommandEncoder, _, _>(encoder_handle, |ce| {
        let mut slot = ce.0.lock();
        let Some(encoder) = ce.take_for_pass(&mut slot, "beginRenderPass") else {
            return None;
        };
        let pass = guarded(None, || {
            let color: Vec<Option<wgpu::ColorTarget<'_>>> = color
                .iter()
                .map(|c| {
                    c.as_ref().map(|(view, load, store, resolve, slice)| {
                        let mut target = wgpu::ColorTarget::new(view, *load, *store);
                        if let Some(slice) = slice {
                            target = target.with_depth_slice(*slice);
                        }
                        match resolve {
                            Some(r) => target.with_resolve_target(r),
                            None => target,
                        }
                    })
                })
                .collect();
            let depth = depth
                .as_ref()
                .map(|(view, load, store, stencil, (depth_ro, stencil_ro))| {
                    let mut target = wgpu::DepthTarget::new(view, *load, *store);
                    if let Some((sl, ss)) = stencil {
                        target = target.with_stencil(*sl, *ss);
                    }
                    if *depth_ro {
                        target = target.read_only_depth();
                    }
                    if *stencil_ro {
                        target = target.read_only_stencil();
                    }
                    target
                });
            let targets = wgpu::RenderTargets {
                label: desc.label.as_deref(),
                color: &color,
                depth,
                timestamps: timestamps.as_ref().map(|(set, beginning, end)| {
                    wgpu::RenderPassTimestampWrites {
                        query_set: set,
                        beginning_of_pass_write_index: *beginning,
                        end_of_pass_write_index: *end,
                    }
                }),
            };
            Some(match &occlusion {
                Some(queries) => encoder.into_render_pass(|e| e.begin_render_occluded(&targets, queries)),
                None => encoder.into_render_pass(|e| e.begin_render(&targets)),
            })
        });
        let Some(pass) = pass else {
            *slot = EncoderSlot::Invalid;
            return None;
        };
        made(WGPURenderPass(Mutex::new(Some(LivePass { encoder_handle, pass }))))
    })
    )
}

/// `pass.setPipeline(pipeline)` for render passes.
#[no_mangle]
pub extern "C" fn js_webgpu_render_pass_set_pipeline(
    pass_handle: Handle,
    pipeline_handle: Handle,
) {
    let _ = with_handle::<WGPURenderPass, _, _>(pass_handle, |rp| {
        let mut slot = rp.0.lock();
        let Some(pass) = slot.as_mut() else { return };
        let _ = with_handle::<WGPURenderPipeline, _, _>(pipeline_handle, |p| {
            pass.record(RenderCommand::SetPipeline(p.0.clone()));
        });
    });
}

/// `pass.setBindGroup(index, bindGroup)` for render passes.
#[no_mangle]
pub extern "C" fn js_webgpu_render_pass_set_bind_group(
    pass_handle: Handle,
    index: u32,
    bind_group_handle: Handle,
) {
    let _ = with_handle::<WGPURenderPass, _, _>(pass_handle, |rp| {
        let mut slot = rp.0.lock();
        let Some(pass) = slot.as_mut() else { return };
        let _ = with_handle::<WGPUBindGroup, _, _>(bind_group_handle, |bg| {
            pass.record(RenderCommand::SetBindGroup(index, bg.0.clone(), Vec::new()));
        });
    });
}

/// `pass.setBindGroup(index, bindGroup, dynamicOffsets)` — render
/// pass variant with dynamic offsets, JSON-encoded as a number array.
///
/// # Safety
///
/// `offsets_json_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_render_pass_set_bind_group_dyn(
    pass_handle: Handle,
    index: u32,
    bind_group_handle: Handle,
    offsets_json_ptr: *const StringHeader,
) {
    let offsets: Vec<u32> = match read_str(offsets_json_ptr) {
        Some(j) => serde_json::from_str(&j).unwrap_or_default(),
        None => Vec::new(),
    };
    let _ = with_handle::<WGPURenderPass, _, _>(pass_handle, |rp| {
        let mut slot = rp.0.lock();
        let Some(pass) = slot.as_mut() else { return };
        let _ = with_handle::<WGPUBindGroup, _, _>(bind_group_handle, |bg| {
            pass.record(RenderCommand::SetBindGroup(index, bg.0.clone(), offsets));
        });
    });
}

/// `setBindGroup` with dynamic offsets for compute passes.
///
/// # Safety
///
/// `offsets_json_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_compute_pass_set_bind_group_dyn(
    pass_handle: Handle,
    index: u32,
    bind_group_handle: Handle,
    offsets_json_ptr: *const StringHeader,
) {
    let offsets: Vec<u32> = match read_str(offsets_json_ptr) {
        Some(j) => serde_json::from_str(&j).unwrap_or_default(),
        None => Vec::new(),
    };
    let _ = with_handle::<WGPUComputePass, _, _>(pass_handle, |cp| {
        let mut slot = cp.0.lock();
        let Some(pass) = slot.as_mut() else { return };
        let _ = with_handle::<WGPUBindGroup, _, _>(bind_group_handle, |bg| {
            pass.record(ComputeCommand::SetBindGroup(index, bg.0.clone(), offsets));
        });
    });
}

/// `pass.setVertexBuffer(slot, buffer, offset?, size?)`.
#[no_mangle]
pub extern "C" fn js_webgpu_render_pass_set_vertex_buffer(
    pass_handle: Handle,
    slot: u32,
    buffer_handle: Handle,
    offset: f64,
    size: f64,
) {
    let _ = with_handle::<WGPURenderPass, _, _>(pass_handle, |rp| {
        let mut slot_g = rp.0.lock();
        let Some(pass) = slot_g.as_mut() else { return };
        if let Some(why) = missing(&[(buffer_handle, Kind::Buffer)]) {
            refuse_on_encoder(pass.encoder_handle, "setVertexBuffer", why);
            return;
        }
        let _ = with_handle::<WGPUBuffer, _, _>(buffer_handle, |b| {
            let off = offset.max(0.0) as u64;
            let sz = size.max(0.0) as u64;
            pass.record(RenderCommand::SetVertexBuffer(slot, b.0.clone(), off, sz));
        });
    });
}

/// `pass.setIndexBuffer(buffer, indexFormat, offset?, size?)`.
///
/// # Safety
///
/// `format_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_render_pass_set_index_buffer(
    pass_handle: Handle,
    buffer_handle: Handle,
    format_ptr: *const StringHeader,
    offset: f64,
    size: f64,
) {
    let format = read_str(format_ptr).unwrap_or_else(|| "uint32".to_string());
    let _ = with_handle::<WGPURenderPass, _, _>(pass_handle, |rp| {
        let mut slot_g = rp.0.lock();
        let Some(pass) = slot_g.as_mut() else { return };
        if let Some(why) = missing(&[(buffer_handle, Kind::Buffer)]) {
            refuse_on_encoder(pass.encoder_handle, "setIndexBuffer", why);
            return;
        }
        let _ = with_handle::<WGPUBuffer, _, _>(buffer_handle, |b| {
            let off = offset.max(0.0) as u64;
            let sz = size.max(0.0) as u64;
            pass.record(RenderCommand::SetIndexBuffer(
                b.0.clone(),
                parse_index_format(&format),
                off,
                sz,
            ));
        });
    });
}

/// `pass.draw(vertexCount, instanceCount?, firstVertex?, firstInstance?)`.
#[no_mangle]
pub extern "C" fn js_webgpu_render_pass_draw(
    pass_handle: Handle,
    vertex_count: u32,
    instance_count: f64,
    first_vertex: u32,
    first_instance: u32,
) {
    let _ = with_handle::<WGPURenderPass, _, _>(pass_handle, |rp| {
        let mut slot = rp.0.lock();
        let Some(pass) = slot.as_mut() else { return };
        let inst = count_or_one(instance_count);
        pass.record(RenderCommand::Draw(
            first_vertex..first_vertex + vertex_count,
            first_instance..first_instance + inst,
        ));
    });
}

/// `pass.drawIndexed(indexCount, instanceCount?, firstIndex?, baseVertex?, firstInstance?)`.
#[no_mangle]
pub extern "C" fn js_webgpu_render_pass_draw_indexed(
    pass_handle: Handle,
    index_count: u32,
    instance_count: f64,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
) {
    let _ = with_handle::<WGPURenderPass, _, _>(pass_handle, |rp| {
        let mut slot = rp.0.lock();
        let Some(pass) = slot.as_mut() else { return };
        let inst = count_or_one(instance_count);
        pass.record(RenderCommand::DrawIndexed(
            first_index..first_index + index_count,
            base_vertex,
            first_instance..first_instance + inst,
        ));
    });
}

/// `pass.drawIndirect(indirectBuffer, indirectOffset)`: the four draw
/// arguments (vertexCount, instanceCount, firstVertex, firstInstance) are
/// read from the buffer when the pass runs.
#[no_mangle]
pub extern "C" fn js_webgpu_render_pass_draw_indirect(
    pass_handle: Handle,
    buffer_handle: Handle,
    offset: f64,
) {
    render_pass_indirect(pass_handle, buffer_handle, offset, "drawIndirect", RenderCommand::DrawIndirect);
}

/// `pass.drawIndexedIndirect(indirectBuffer, indirectOffset)`: five
/// arguments (indexCount, instanceCount, firstIndex, baseVertex,
/// firstInstance) read from the buffer.
#[no_mangle]
pub extern "C" fn js_webgpu_render_pass_draw_indexed_indirect(
    pass_handle: Handle,
    buffer_handle: Handle,
    offset: f64,
) {
    render_pass_indirect(
        pass_handle,
        buffer_handle,
        offset,
        "drawIndexedIndirect",
        RenderCommand::DrawIndexedIndirect,
    );
}

/// An indirect call's byte offset: a whole number, not negative.
fn indirect_offset(offset: f64) -> Option<u64> {
    (offset >= 0.0 && offset.fract() == 0.0 && offset <= u64::MAX as f64).then_some(offset as u64)
}

fn render_pass_indirect(
    pass_handle: Handle,
    buffer_handle: Handle,
    offset: f64,
    call: &'static str,
    command: fn(Buffer, u64) -> RenderCommand,
) {
    let _ = with_handle::<WGPURenderPass, _, _>(pass_handle, |rp| {
        let mut slot = rp.0.lock();
        let Some(pass) = slot.as_mut() else { return };
        if let Some(why) = missing(&[(buffer_handle, Kind::Buffer)]) {
            refuse_on_encoder(pass.encoder_handle, call, why);
            return;
        }
        let Some(offset) = indirect_offset(offset) else {
            refuse_on_encoder(pass.encoder_handle, call, format!("indirectOffset {offset} is not an offset"));
            return;
        };
        let _ = with_handle::<WGPUBuffer, _, _>(buffer_handle, |b| {
            pass.record(command(b.0.clone(), offset));
        });
    });
}

/// `pass.setViewport(x, y, w, h, minDepth, maxDepth)`.
///
/// The parameters are `f64`: the manifest declares them `number`, which
/// perry passes as doubles. Declared `f32` here, each read the low half of
/// a double, which is 0 for any whole number, so every viewport was empty
/// and the pass drew nothing.
#[no_mangle]
pub extern "C" fn js_webgpu_render_pass_set_viewport(
    pass_handle: Handle,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    min_depth: f64,
    max_depth: f64,
) {
    let _ = with_handle::<WGPURenderPass, _, _>(pass_handle, |rp| {
        let mut slot = rp.0.lock();
        let Some(pass) = slot.as_mut() else { return };
        pass.record(RenderCommand::SetViewport(
            [x, y, w, h, min_depth, max_depth].map(|v| v as f32),
        ));
    });
}

/// `pass.setScissorRect(x, y, w, h)`.
#[no_mangle]
pub extern "C" fn js_webgpu_render_pass_set_scissor_rect(
    pass_handle: Handle,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
) {
    let _ = with_handle::<WGPURenderPass, _, _>(pass_handle, |rp| {
        let mut slot = rp.0.lock();
        let Some(pass) = slot.as_mut() else { return };
        pass.record(RenderCommand::SetScissorRect(x, y, w, h));
    });
}

/// `pass.setBlendConstant({r,g,b,a})` — components in 0..=1 for unorm
/// formats. Spec wire shape is the same `{r,g,b,a}` clear-color blob.
#[no_mangle]
pub extern "C" fn js_webgpu_render_pass_set_blend_constant(
    pass_handle: Handle,
    r: f64,
    g: f64,
    b: f64,
    a: f64,
) {
    let _ = with_handle::<WGPURenderPass, _, _>(pass_handle, |rp| {
        let mut slot = rp.0.lock();
        let Some(pass) = slot.as_mut() else { return };
        pass.record(RenderCommand::SetBlendConstant(wgpu::Color { r, g, b, a }));
    });
}

/// `pass.setStencilReference(reference)`.
#[no_mangle]
pub extern "C" fn js_webgpu_render_pass_set_stencil_reference(
    pass_handle: Handle,
    reference: u32,
) {
    let _ = with_handle::<WGPURenderPass, _, _>(pass_handle, |rp| {
        let mut slot = rp.0.lock();
        let Some(pass) = slot.as_mut() else { return };
        pass.record(RenderCommand::SetStencilReference(reference));
    });
}

/// `pass.beginOcclusionQuery(queryIndex)`.
#[no_mangle]
pub extern "C" fn js_webgpu_render_pass_begin_occlusion_query(
    pass_handle: Handle,
    query_index: u32,
) {
    let _ = with_handle::<WGPURenderPass, _, _>(pass_handle, |rp| {
        let mut slot = rp.0.lock();
        let Some(pass) = slot.as_mut() else { return };
        pass.record(RenderCommand::BeginOcclusionQuery(query_index));
    });
}

/// `pass.endOcclusionQuery()`.
#[no_mangle]
pub extern "C" fn js_webgpu_render_pass_end_occlusion_query(pass_handle: Handle) {
    let _ = with_handle::<WGPURenderPass, _, _>(pass_handle, |rp| {
        let mut slot = rp.0.lock();
        let Some(pass) = slot.as_mut() else { return };
        pass.record(RenderCommand::EndOcclusionQuery);
    });
}

/// `pass.end()` — ends the bgpu render pass and gives the encoder back.
#[no_mangle]
pub extern "C" fn js_webgpu_render_pass_end(pass_handle: Handle) {
    let live = take_handle::<WGPURenderPass>(pass_handle).and_then(|p| p.0.into_inner());
    drop_handle(pass_handle);
    let Some(live) = live else { return };
    let LivePass { encoder_handle, pass } = live;
    let encoder = guarded(None, || Some(pass.end()));
    let _ = with_handle::<WGPUCommandEncoder, _, _>(encoder_handle, |ce| {
        ce.give_back(&mut ce.0.lock(), encoder);
    });
}

// ════════════════════════════════════════════════════════════════════
// QuerySet
// ════════════════════════════════════════════════════════════════════

#[derive(Deserialize)]
struct QuerySetDescriptor {
    #[serde(default)]
    label: Option<String>,
    #[serde(rename = "type")]
    ty: String,
    count: u32,
}

/// `device.createQuerySet({type, count}) -> GPUQuerySet` —
/// synchronous. Type is `"occlusion"` or `"timestamp"` per the spec.
/// Pipeline-statistics queries are gated behind a wgpu feature we
/// don't request; v0.1 surfaces them as `"occlusion"` (a safe
/// default — same fallthrough strategy as `parse_buffer_binding_type`).
///
/// # Safety
///
/// `descriptor_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_device_create_query_set(
    device_handle: Handle,
    descriptor_ptr: *const StringHeader,
) -> Handle {
    let Some(json) = read_str(descriptor_ptr) else {
        return 0;
    };
    let desc: QuerySetDescriptor = match serde_json::from_str(&json) {
        Ok(d) => d,
        Err(_) => return 0,
    };
    let ty = match desc.ty.as_str() {
        "timestamp" => wgpu::QueryType::Timestamp,
        _ => wgpu::QueryType::Occlusion,
    };

    register_made(with_handle::<WGPUDevice, _, _>(device_handle, |d| guarded(None, || {
        let qs = d.0.create_query_set(&wgpu::QuerySetDescriptor {
            label: desc.label.as_deref(),
            ty,
            count: desc.count,
        });
        made(WGPUQuerySet(qs, desc.count))
    }))
    )
}

/// `querySet.destroy()` — frees the handle; bgpu frees the queries with
/// the last reference, after the work that writes them. A later use of
/// the handle is a validation error and invalidates its encoder.
/// Idempotent.
#[no_mangle]
pub extern "C" fn js_webgpu_query_set_destroy(query_set_handle: Handle) {
    let _ = with_handle::<WGPUQuerySet, _, _>(query_set_handle, |q| guarded((), || q.0.destroy()));
    let _ = take_handle::<WGPUQuerySet>(query_set_handle);
    drop_handle(query_set_handle);
}

/// `encoder.resolveQuerySet(querySet, firstQuery, queryCount, destination, destinationOffset)`.
#[no_mangle]
pub extern "C" fn js_webgpu_command_encoder_resolve_query_set(
    encoder_handle: Handle,
    query_set: Handle,
    first_query: u32,
    query_count: u32,
    destination: Handle,
    destination_offset: f64,
) {
    let _ = with_handle::<WGPUCommandEncoder, _, _>(encoder_handle, |ce| {
        let mut slot = ce.0.lock();
        if ce.open(&mut slot, "resolveQuerySet").is_none() {
            return;
        }
        if let Some(why) = missing(&[(query_set, Kind::QuerySet), (destination, Kind::Buffer)]) {
            ce.invalidate(&mut slot, format!("resolveQuerySet: {why}"));
            return;
        }
        let Some(encoder) = ce.open(&mut slot, "resolveQuerySet") else { return };
        let _ = with_handle::<WGPUQuerySet, _, _>(query_set, |qs| {
            let _ = with_handle::<WGPUBuffer, _, _>(destination, |b| {
                guarded((), || {
                    encoder.resolve_query_set(
                        &qs.0,
                        first_query..first_query + query_count,
                        &b.0,
                        destination_offset.max(0.0) as u64,
                    );
                });
            });
        });
    });
}

// ════════════════════════════════════════════════════════════════════
// Queue.writeTexture + texture-related copy ops
// ════════════════════════════════════════════════════════════════════

#[derive(Deserialize)]
struct ImageCopyTextureDesc {
    texture: i64,
    #[serde(rename = "mipLevel", default)]
    mip_level: u32,
    #[serde(default)]
    origin: Option<Origin3dDesc>,
    #[serde(default)]
    aspect: Option<String>,
}

#[derive(Deserialize, Default, Clone)]
struct Origin3dDesc {
    #[serde(default)]
    x: u32,
    #[serde(default)]
    y: u32,
    #[serde(default)]
    z: u32,
}

#[derive(Deserialize)]
struct ImageDataLayoutDesc {
    #[serde(default)]
    offset: u64,
    #[serde(rename = "bytesPerRow", default)]
    bytes_per_row: u32,
    #[serde(rename = "rowsPerImage", default)]
    rows_per_image: u32,
}

#[derive(Deserialize)]
struct ImageCopyBufferDesc {
    buffer: i64,
    #[serde(default)]
    offset: u64,
    #[serde(rename = "bytesPerRow", default)]
    bytes_per_row: u32,
    #[serde(rename = "rowsPerImage", default)]
    rows_per_image: u32,
}

#[derive(Deserialize)]
struct WriteTextureCall {
    destination: ImageCopyTextureDesc,
    #[serde(rename = "dataLayout")]
    data_layout: ImageDataLayoutDesc,
    size: Extent3dDesc,
}

/// `queue.writeTexture(destination, data, dataLayout, size)`. The
/// four spec args are packed into one JSON descriptor + a separate
/// data buffer to keep the FFI surface tractable.
///
/// # Safety
///
/// `descriptor_ptr` must be a Perry-runtime `StringHeader`; `data_ptr`
/// must be null or a Perry-runtime `BufferHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_queue_write_texture(
    queue_handle: Handle,
    descriptor_ptr: *const StringHeader,
    data_ptr: *const BufferHeader,
) {
    let Some(json) = read_str(descriptor_ptr) else {
        return;
    };
    let call: WriteTextureCall = match serde_json::from_str(&json) {
        Ok(c) => c,
        Err(_) => return,
    };
    // perry-ffi lends the bytes for a scope in which no GC runs.
    perry_ffi::bytes::no_gc(|scope| {
        let Some(bytes) = perry_ffi::read_buffer_bytes(data_ptr, scope) else {
            return;
        };

        let _ = with_handle::<WGPUQueue, _, _>(queue_handle, |q| {
            if let Some(why) = missing(&[(call.destination.texture, Kind::Texture)]) {
                report_on(q.device_handle, format!("writeTexture: {why}"));
                return;
            }
            let _ = with_handle::<WGPUTexture, _, _>(call.destination.texture, |t| {
                let origin = call.destination.origin.unwrap_or_default();
                guarded((), || {
                    q.queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &t.0,
                            mip_level: call.destination.mip_level,
                            origin: wgpu::Origin3d {
                                x: origin.x,
                                y: origin.y,
                                z: origin.z,
                            },
                            aspect: parse_texture_aspect(call.destination.aspect.as_deref()),
                        },
                        bytes,
                        wgpu::TexelCopyBufferLayout {
                            offset: call.data_layout.offset,
                            bytes_per_row: if call.data_layout.bytes_per_row == 0 {
                                None
                            } else {
                                Some(call.data_layout.bytes_per_row)
                            },
                            rows_per_image: if call.data_layout.rows_per_image == 0 {
                                None
                            } else {
                                Some(call.data_layout.rows_per_image)
                            },
                        },
                        wgpu::Extent3d {
                            width: call.size.width,
                            height: call.size.height,
                            depth_or_array_layers: call.size.depth_or_array_layers,
                        },
                    )
                });
            });
        });
    });
}

#[derive(Deserialize)]
struct CopyBufferToTextureCall {
    source: ImageCopyBufferDesc,
    destination: ImageCopyTextureDesc,
    size: Extent3dDesc,
}

#[derive(Deserialize)]
struct CopyTextureToBufferCall {
    source: ImageCopyTextureDesc,
    destination: ImageCopyBufferDesc,
    size: Extent3dDesc,
}

#[derive(Deserialize)]
struct CopyTextureToTextureCall {
    source: ImageCopyTextureDesc,
    destination: ImageCopyTextureDesc,
    size: Extent3dDesc,
}

/// `encoder.copyBufferToTexture(source, destination, copySize)`.
///
/// # Safety
///
/// `descriptor_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_command_encoder_copy_buffer_to_texture(
    encoder_handle: Handle,
    descriptor_ptr: *const StringHeader,
) {
    let Some(json) = read_str(descriptor_ptr) else {
        return;
    };
    let call: CopyBufferToTextureCall = match serde_json::from_str(&json) {
        Ok(c) => c,
        Err(_) => return,
    };

    let _ = with_handle::<WGPUCommandEncoder, _, _>(encoder_handle, |ce| {
        let mut slot = ce.0.lock();
        if ce.open(&mut slot, "copyBufferToTexture").is_none() {
            return;
        }
        if let Some(why) = missing(&[(call.source.buffer, Kind::Buffer), (call.destination.texture, Kind::Texture)]) {
            ce.invalidate(&mut slot, format!("copyBufferToTexture: {why}"));
            return;
        }
        let Some(encoder) = ce.open(&mut slot, "copyBufferToTexture") else { return };
        let _ = with_handle::<WGPUBuffer, _, _>(call.source.buffer, |sb| {
            let _ = with_handle::<WGPUTexture, _, _>(call.destination.texture, |dt| {
                let dorigin = call.destination.origin.clone().unwrap_or_default();
                guarded((), || {
                    encoder.copy_buffer_to_texture(
                        wgpu::TexelCopyBufferInfo {
                            buffer: &sb.0,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: call.source.offset,
                                bytes_per_row: if call.source.bytes_per_row == 0 {
                                    None
                                } else {
                                    Some(call.source.bytes_per_row)
                                },
                                rows_per_image: if call.source.rows_per_image == 0 {
                                    None
                                } else {
                                    Some(call.source.rows_per_image)
                                },
                            },
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture: &dt.0,
                            mip_level: call.destination.mip_level,
                            origin: wgpu::Origin3d {
                                x: dorigin.x,
                                y: dorigin.y,
                                z: dorigin.z,
                            },
                            aspect: parse_texture_aspect(call.destination.aspect.as_deref()),
                        },
                        wgpu::Extent3d {
                            width: call.size.width,
                            height: call.size.height,
                            depth_or_array_layers: call.size.depth_or_array_layers,
                        },
                    );
                });
            });
        });
    });
}

/// `encoder.copyTextureToBuffer(source, destination, copySize)`.
///
/// # Safety
///
/// `descriptor_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_command_encoder_copy_texture_to_buffer(
    encoder_handle: Handle,
    descriptor_ptr: *const StringHeader,
) {
    let Some(json) = read_str(descriptor_ptr) else {
        return;
    };
    let call: CopyTextureToBufferCall = match serde_json::from_str(&json) {
        Ok(c) => c,
        Err(_) => return,
    };

    let _ = with_handle::<WGPUCommandEncoder, _, _>(encoder_handle, |ce| {
        let mut slot = ce.0.lock();
        if ce.open(&mut slot, "copyTextureToBuffer").is_none() {
            return;
        }
        if let Some(why) = missing(&[(call.source.texture, Kind::Texture), (call.destination.buffer, Kind::Buffer)]) {
            ce.invalidate(&mut slot, format!("copyTextureToBuffer: {why}"));
            return;
        }
        let Some(encoder) = ce.open(&mut slot, "copyTextureToBuffer") else { return };
        let _ = with_texture(call.source.texture, |st| {
            let _ = with_handle::<WGPUBuffer, _, _>(call.destination.buffer, |db| {
                let sorigin = call.source.origin.clone().unwrap_or_default();
                guarded((), || {
                    encoder.copy_texture_to_buffer(
                        wgpu::TexelCopyTextureInfo {
                            texture: st,
                            mip_level: call.source.mip_level,
                            origin: wgpu::Origin3d {
                                x: sorigin.x,
                                y: sorigin.y,
                                z: sorigin.z,
                            },
                            aspect: parse_texture_aspect(call.source.aspect.as_deref()),
                        },
                        wgpu::TexelCopyBufferInfo {
                            buffer: &db.0,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: call.destination.offset,
                                bytes_per_row: if call.destination.bytes_per_row == 0 {
                                    None
                                } else {
                                    Some(call.destination.bytes_per_row)
                                },
                                rows_per_image: if call.destination.rows_per_image == 0 {
                                    None
                                } else {
                                    Some(call.destination.rows_per_image)
                                },
                            },
                        },
                        wgpu::Extent3d {
                            width: call.size.width,
                            height: call.size.height,
                            depth_or_array_layers: call.size.depth_or_array_layers,
                        },
                    );
                });
            });
        });
    });
}

/// `encoder.copyTextureToTexture(source, destination, copySize)`.
///
/// # Safety
///
/// `descriptor_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_command_encoder_copy_texture_to_texture(
    encoder_handle: Handle,
    descriptor_ptr: *const StringHeader,
) {
    let Some(json) = read_str(descriptor_ptr) else {
        return;
    };
    let call: CopyTextureToTextureCall = match serde_json::from_str(&json) {
        Ok(c) => c,
        Err(_) => return,
    };

    let _ = with_handle::<WGPUCommandEncoder, _, _>(encoder_handle, |ce| {
        let mut slot = ce.0.lock();
        if ce.open(&mut slot, "copyTextureToTexture").is_none() {
            return;
        }
        if let Some(why) = missing(&[(call.source.texture, Kind::Texture), (call.destination.texture, Kind::Texture)]) {
            ce.invalidate(&mut slot, format!("copyTextureToTexture: {why}"));
            return;
        }
        let Some(encoder) = ce.open(&mut slot, "copyTextureToTexture") else { return };
        let _ = with_texture(call.source.texture, |st| {
            let _ = with_texture(call.destination.texture, |dt| {
                let sorigin = call.source.origin.clone().unwrap_or_default();
                let dorigin = call.destination.origin.clone().unwrap_or_default();
                guarded((), || {
                    encoder.copy_texture_to_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: st,
                            mip_level: call.source.mip_level,
                            origin: wgpu::Origin3d {
                                x: sorigin.x,
                                y: sorigin.y,
                                z: sorigin.z,
                            },
                            aspect: parse_texture_aspect(call.source.aspect.as_deref()),
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture: dt,
                            mip_level: call.destination.mip_level,
                            origin: wgpu::Origin3d {
                                x: dorigin.x,
                                y: dorigin.y,
                                z: dorigin.z,
                            },
                            aspect: parse_texture_aspect(call.destination.aspect.as_deref()),
                        },
                        wgpu::Extent3d {
                            width: call.size.width,
                            height: call.size.height,
                            depth_or_array_layers: call.size.depth_or_array_layers,
                        },
                    );
                });
            });
        });
    });
}

// ════════════════════════════════════════════════════════════════════
// On-screen surface — `GPUSurface` / `GPUCanvasContext`
// ════════════════════════════════════════════════════════════════════
//
// WebGPU presents to a window via a swapchain. The browser hides this
// behind `canvas.getContext("webgpu")`; natively, wgpu wants a
// `Surface` built from a platform window/view handle.
//
// Perry programs are headless by default, so on-screen rendering rides
// on perry-ui: it owns the OS window and the main-thread event loop and
// exposes one cross-platform seam — `perry_ui_embed_nsview(ptr)` — that
// adopts an externally-created native view into the widget tree (the
// symbol name is historical; on Windows it takes an `HWND`, on GTK a
// widget pointer, on iOS/Android a `UIView`/Android `View`).
//
// The dependency direction matters: `@perryts/webgpu` must stay useful
// headless (compute, render-to-texture), so it does **not** link
// perry-ui. Instead:
//
//   1. `requestSurface({width,height})` allocates a GPU-capable native
//      view, builds the `wgpu::Surface`, and returns a surface handle.
//   2. `surfaceGetViewPtr(surface)` hands the raw view pointer back; the
//      caller passes it to perry-ui's `embedNativeView()`.
//   3. The usual configure / getCurrentTexture / render / present loop
//      drives frames.
//
// `surfaceFromNativeView(ptr)` is the inverse seam: wrap a view the host
// already created (the path for platforms whose toolkit owns the view,
// and the hook a future "wrap an existing wgpu device" bloom-interop
// entry point builds on).
//
// Threading: a swapchain surface must be configured / acquired /
// presented on the thread that owns its backing layer — the main thread
// under every platform's UI toolkit. Perry runs JS on the main thread,
// so these calls are main-thread by construction; calling them from a
// worker is undefined behaviour (same constraint as the spec, where
// `GPUCanvasContext` lives on the `Window`).

pub struct WGPUSurface {
    surface: wgpu::Surface<'static>,
    /// Pointer to a native view we allocated in `requestSurface` and own
    /// (`0` when we merely wrapped a caller-supplied view — then we must
    /// not release it). Released in `surfaceDrop`.
    owned_view: i64,
    /// The pointer handed back via `surfaceGetViewPtr` for embedding —
    /// equal to `owned_view` for a created view, or the wrapped pointer.
    view_ptr: i64,
    /// Last applied configuration, kept so a resize can re-`configure`
    /// with the same format/usage by only swapping width/height.
    config: Mutex<Option<wgpu::SurfaceConfiguration>>,
    /// The swapchain image acquired by `getCurrentTexture`, held until
    /// `present` consumes it. `wgpu::SurfaceTexture` is neither `Clone`
    /// nor splittable, so the frame lives here and the handle handed to
    /// JS ([`WGPUSurfaceTexture`]) just points back at this surface.
    current: Mutex<Option<wgpu::SurfaceTexture>>,
    /// Handle of the [`WGPUSurfaceTexture`] currently issued to JS, so a
    /// new acquire / a present can free the previous one and per-frame
    /// handles don't accumulate.
    issued_tex: Mutex<Handle>,
    /// Views made from the current frame (`textureCreateView` on the
    /// [`WGPUSurfaceTexture`]). Each owns the swapchain image, so they are
    /// freed with the frame's handle: at present, at the next acquire, and
    /// before a configure. Direct3D 12 refuses to resize a swap chain while
    /// any of its images is still referenced (`ResizeBuffers` gives
    /// `DXGI_ERROR_INVALID_CALL`), and a program makes one view a frame.
    frame_views: Mutex<Vec<Handle>>,
    /// Device handle captured by `surfaceConfigure` (0 = unconfigured),
    /// so the swapchain can be re-`configure`d without JS involvement
    /// when the backing window is reparented (see `configured_root`).
    #[cfg(target_os = "windows")]
    configured_device: Mutex<Handle>,
    /// Top-level ancestor (`GetAncestor(GA_ROOT)`) of `view_ptr` when
    /// `surfaceConfigure` ran. perry-ui creates widget HWNDs under a
    /// hidden *parking* window and only reparents them into the real
    /// app window when the body is mounted — typically *after* the
    /// surface was configured. A DXGI swapchain created while the HWND
    /// hung under the parking window presents successfully but never
    /// composites into the on-screen window (#5812 item 5), so
    /// `getCurrentTexture` compares the current root against this and
    /// re-configures (rebuilding the swapchain) when it changed.
    #[cfg(target_os = "windows")]
    configured_root: Mutex<i64>,
}

/// The handle `getCurrentTexture` returns. It carries no texture of its
/// own — the live `SurfaceTexture` sits on the parent [`WGPUSurface`] —
/// so `textureCreateView` resolves the texture by borrowing it back.
/// This keeps the spec's two-step `getCurrentTexture().createView()`
/// shape despite `wgpu::Texture` not being cloneable.
pub struct WGPUSurfaceTexture {
    pub surface_handle: Handle,
}

fn parse_present_mode(s: Option<&str>) -> wgpu::PresentMode {
    match s.unwrap_or("fifo") {
        "immediate" => wgpu::PresentMode::Immediate,
        "mailbox" => wgpu::PresentMode::Mailbox,
        "fifo-relaxed" => wgpu::PresentMode::FifoRelaxed,
        // The spec's `GPUCanvasConfiguration` has no presentMode knob;
        // FIFO (vsync) is the universally-supported default and matches
        // the browser's implicit behaviour.
        _ => wgpu::PresentMode::Fifo,
    }
}

fn parse_alpha_mode(s: Option<&str>) -> wgpu::CompositeAlphaMode {
    match s.unwrap_or("opaque") {
        "premultiplied" => wgpu::CompositeAlphaMode::PreMultiplied,
        "postmultiplied" => wgpu::CompositeAlphaMode::PostMultiplied,
        "inherit" => wgpu::CompositeAlphaMode::Inherit,
        "auto" => wgpu::CompositeAlphaMode::Auto,
        _ => wgpu::CompositeAlphaMode::Opaque,
    }
}

/// Reverse of [`parse_texture_format`] for the formats a swapchain
/// actually reports. Not exhaustive over every `TextureFormat` — only
/// the surface-capable set `getPreferredFormat` can return — with a
/// `bgra8unorm` fallback (the most widely-supported swapchain format).
fn surface_format_to_str(f: wgpu::TextureFormat) -> &'static str {
    use wgpu::TextureFormat as F;
    match f {
        F::Bgra8Unorm => "bgra8unorm",
        F::Bgra8UnormSrgb => "bgra8unorm-srgb",
        F::Rgba8Unorm => "rgba8unorm",
        F::Rgba8UnormSrgb => "rgba8unorm-srgb",
        F::Rgba16Float => "rgba16float",
        F::Rgb10a2Unorm => "rgb10a2unorm",
        _ => "bgra8unorm",
    }
}

/// `navigator.gpu` → request a swapchain surface. `descriptor` is the
/// JSON form of `{ width, height, label? }`. Allocates a GPU-capable
/// native view (see [`surface_view`]) and builds the `wgpu::Surface`.
/// Returns a numeric surface handle, or `0` on failure (bad JSON, no
/// view available on this platform, or surface creation rejected).
///
/// The created view is retained for the surface's lifetime; retrieve its
/// pointer with `surfaceGetViewPtr` and embed it via perry-ui.
///
/// # Safety
///
/// `descriptor_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_request_surface(descriptor_ptr: *const StringHeader) -> Handle {
    #[derive(Deserialize)]
    struct SurfaceDescriptor {
        width: u32,
        height: u32,
        #[serde(default)]
        #[allow(dead_code)]
        label: Option<String>,
    }

    let Some(json) = read_str(descriptor_ptr) else {
        return 0;
    };
    let desc: SurfaceDescriptor = match serde_json::from_str(&json) {
        Ok(d) => d,
        Err(_) => return 0,
    };

    let Some(view) = surface_view::create(desc.width.max(1), desc.height.max(1)) else {
        return 0;
    };

    // SAFETY: the handles describe the live view we just created; it
    // outlives the surface because the wrapper holds a +1 ref (released
    // in `surfaceDrop`).
    let target = wgpu::SurfaceTargetUnsafe::RawHandle {
        raw_display_handle: Some(view.display_handle),
        raw_window_handle: view.window_handle,
    };
    match instance().create_surface_unsafe(target) {
        Ok(surface) => register_handle(WGPUSurface {
            surface,
            owned_view: view.view_ptr,
            view_ptr: view.view_ptr,
            config: Mutex::new(None),
            current: Mutex::new(None),
            issued_tex: Mutex::new(0),
            frame_views: Mutex::new(Vec::new()),
            #[cfg(target_os = "windows")]
            configured_device: Mutex::new(0),
            #[cfg(target_os = "windows")]
            configured_root: Mutex::new(0),
        }),
        Err(e) => {
            eprintln!("webgpu requestSurface: create_surface failed: {e}");
            surface_view::destroy(view.view_ptr);
            0
        }
    }
}

/// Wrap a native view/window the host already created into a wgpu
/// surface — the inverse of `requestSurface`. `view_ptr` is interpreted
/// per platform: `NSView*` (macOS), `UIView*` (iOS), `HWND` (Windows),
/// `ANativeWindow*` (Android). The view must be GPU-capable (e.g. a
/// `CAMetalLayer`-backed view on Apple platforms). We do **not** take
/// ownership — the host keeps managing the view's lifetime, which must
/// outlive the surface. Returns `0` if `view_ptr` is null or the
/// platform isn't wired.
#[no_mangle]
pub extern "C" fn js_webgpu_surface_from_native_view(view_ptr: i64) -> Handle {
    if view_ptr == 0 {
        return 0;
    }
    #[cfg(target_os = "windows")]
    win32::diag("surfaceFromNativeView", view_ptr);
    let Some((window_handle, display_handle)) = surface_view::wrap(view_ptr) else {
        return 0;
    };
    let target = wgpu::SurfaceTargetUnsafe::RawHandle {
        raw_display_handle: Some(display_handle),
        raw_window_handle: window_handle,
    };
    // SAFETY: caller guarantees `view_ptr` references a live GPU-capable
    // view that outlives the returned surface.
    match unsafe { instance().create_surface_unsafe(target) } {
        Ok(surface) => register_handle(WGPUSurface {
            surface,
            owned_view: 0, // borrowed — never released by us
            view_ptr,
            config: Mutex::new(None),
            current: Mutex::new(None),
            issued_tex: Mutex::new(0),
            frame_views: Mutex::new(Vec::new()),
            #[cfg(target_os = "windows")]
            configured_device: Mutex::new(0),
            #[cfg(target_os = "windows")]
            configured_root: Mutex::new(0),
        }),
        Err(e) => {
            eprintln!("webgpu surfaceFromNativeView: create_surface failed: {e}");
            0
        }
    }
}

/// The native view pointer backing this surface — pass it to perry-ui's
/// `embedNativeView()` to mount the surface in the widget tree. Returns
/// `0` for an unknown handle.
#[no_mangle]
pub extern "C" fn js_webgpu_surface_get_view_ptr(surface_handle: Handle) -> i64 {
    with_handle::<WGPUSurface, _, _>(surface_handle, |s| s.view_ptr).unwrap_or(0)
}

/// The size of the surface's native view now, as JSON
/// `{"width","height","scale"}`: device pixels, and device pixels per
/// layout point. A program calls it each frame and configures the surface
/// again when it changes, as a page does with `canvas.width`. The size is
/// 0 until the toolkit has laid the view out. `scale` is null on Android,
/// whose `ANativeWindow` does not know it. `null` for no such surface, or
/// away from the main thread on Apple's systems.
#[no_mangle]
pub extern "C" fn js_webgpu_surface_get_view_size(surface_handle: Handle) -> i64 {
    // The view is asked after the handle table is released.
    let view_ptr = with_handle::<WGPUSurface, _, _>(surface_handle, |s| s.view_ptr).unwrap_or(0);
    let json = match surface_view::size(view_ptr) {
        Some((width, height, scale)) => {
            serde_json::json!({ "width": width, "height": height, "scale": scale }).to_string()
        }
        None => "null".to_string(),
    };
    perry_ffi::alloc_string(&json).as_raw() as i64
}

/// `adapter.features`, as a JSON array of feature names.
#[no_mangle]
pub extern "C" fn js_webgpu_adapter_get_features(adapter_handle: Handle) -> i64 {
    let json = with_handle::<WGPUAdapter, _, _>(adapter_handle, |a| features_json(a.0.features()))
        .unwrap_or_else(|| "[]".to_string());
    perry_ffi::alloc_string(&json).as_raw() as i64
}

/// `adapter.limits`, as a JSON object of the spec's limit names.
#[no_mangle]
pub extern "C" fn js_webgpu_adapter_get_limits(adapter_handle: Handle) -> i64 {
    let json = with_handle::<WGPUAdapter, _, _>(adapter_handle, |a| limits_json(&a.0.limits()))
        .unwrap_or_else(|| "{}".to_string());
    perry_ffi::alloc_string(&json).as_raw() as i64
}

/// `device.features`, as a JSON array of feature names: the ones the
/// device was asked for.
#[no_mangle]
pub extern "C" fn js_webgpu_device_get_features(device_handle: Handle) -> i64 {
    let json = with_handle::<WGPUDevice, _, _>(device_handle, |d| features_json(d.0.features()))
        .unwrap_or_else(|| "[]".to_string());
    perry_ffi::alloc_string(&json).as_raw() as i64
}

/// `device.limits`, as a JSON object of the spec's limit names: the limits
/// the device enforces, not the adapter's.
#[no_mangle]
pub extern "C" fn js_webgpu_device_get_limits(device_handle: Handle) -> i64 {
    let json = with_handle::<WGPUDevice, _, _>(device_handle, |d| limits_json(&d.0.limits()))
        .unwrap_or_else(|| "{}".to_string());
    perry_ffi::alloc_string(&json).as_raw() as i64
}

/// `navigator.gpu.getPreferredCanvasFormat()` (queried per-surface so we
/// can validate it against the chosen adapter). Returns the surface's
/// preferred format as a string, or `"bgra8unorm"` if the handle pair is
/// unknown. The returned `i64` is a `*StringHeader` address — declared
/// `i64_str` in the manifest.
#[no_mangle]
pub extern "C" fn js_webgpu_surface_get_preferred_format(
    surface_handle: Handle,
    adapter_handle: Handle,
) -> i64 {
    let fmt = with_handle::<WGPUSurface, _, _>(surface_handle, |s| {
        with_handle::<WGPUAdapter, _, _>(adapter_handle, |a| {
            preferred_surface_format(&s.surface.get_capabilities(&a.0).formats)
        })
        .flatten()
    })
    .flatten();
    let name = fmt.map(surface_format_to_str).unwrap_or("bgra8unorm");
    perry_ffi::alloc_string(name).as_raw() as i64
}

/// The spec's `getPreferredCanvasFormat()` is always `bgra8unorm` or
/// `rgba8unorm`, never an `-srgb` format: shaders written for the browser
/// output sRGB-encoded colours, and an `-srgb` swapchain would encode them a
/// second time. Direct3D 12 lists `bgra8unorm-srgb` first, so the surface's
/// first format is not the answer. The answer is always a format the surface
/// offers, since `configure` refuses any other: failing the two, the first
/// one that is not `-srgb`, and only a surface with nothing else gets one.
fn preferred_surface_format(formats: &[wgpu::TextureFormat]) -> Option<wgpu::TextureFormat> {
    use wgpu::TextureFormat as F;
    [F::Bgra8Unorm, F::Rgba8Unorm]
        .into_iter()
        .find(|f| formats.contains(f))
        .or_else(|| formats.iter().copied().find(|f| !f.is_srgb()))
        .or_else(|| formats.first().copied())
}

/// `context.configure(configuration)` — bind the surface to a device and
/// swapchain format. `descriptor` is the JSON form of a
/// `GPUCanvasConfiguration` extended with the native swapchain knobs:
/// `{ device, format, usage?, alphaMode?, width, height, presentMode?,
/// viewFormats? }`. `width`/`height` are required here (the browser
/// reads them from the canvas element; natively we have no element).
///
/// # Safety
///
/// `descriptor_ptr` must be a Perry-runtime `StringHeader`.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_surface_configure(
    surface_handle: Handle,
    descriptor_ptr: *const StringHeader,
) {
    #[derive(Deserialize)]
    struct CanvasConfig {
        device: Handle,
        format: Format,
        #[serde(default)]
        usage: Option<u32>,
        #[serde(rename = "alphaMode", default)]
        alpha_mode: Option<String>,
        width: u32,
        height: u32,
        #[serde(rename = "presentMode", default)]
        present_mode: Option<String>,
        #[serde(rename = "viewFormats", default)]
        view_formats: Vec<Format>,
    }

    let Some(json) = read_str(descriptor_ptr) else {
        return;
    };
    let cfg: CanvasConfig = match serde_json::from_str(&json) {
        Ok(c) => c,
        Err(e) => {
            // A configuration that cannot be read (a format that is no
            // texture format, say) is a validation error on its device,
            // and the surface is left as it was.
            let device = serde_json::from_str::<serde_json::Value>(&json)
                .ok()
                .and_then(|v| v.get("device").and_then(serde_json::Value::as_i64));
            match device {
                Some(device) => report_on(device, format!("configure: {e}")),
                None => eprintln!("webgpu: configure: {e}"),
            }
            return;
        }
    };

    let config = wgpu::SurfaceConfiguration {
        // Spec default for a canvas context is RENDER_ATTACHMENT.
        usage: cfg
            .usage
            .map(wgpu::TextureUsages::from_bits_truncate)
            .unwrap_or(wgpu::TextureUsages::RENDER_ATTACHMENT),
        format: cfg.format.0,
        width: cfg.width.max(1),
        height: cfg.height.max(1),
        present_mode: parse_present_mode(cfg.present_mode.as_deref()),
        alpha_mode: parse_alpha_mode(cfg.alpha_mode.as_deref()),
        view_formats: cfg
            .view_formats
            .iter()
            .map(|f| f.0)
            .collect(),
        desired_maximum_frame_latency: 2,
    };

    // A frame not presented, and the handles of the last frame, are let go
    // first: configuring replaces the swapchain's images, which Direct3D 12
    // does only once nothing refers to them.
    let prev = with_handle::<WGPUSurface, _, _>(surface_handle, |s| {
        *s.current.lock() = None;
        take_frame_handles(s)
    });
    free_frame_handles(prev);

    let _ = with_handle::<WGPUSurface, _, _>(surface_handle, |s| {
        // Kept as the surface's configuration (for a resize or a rebind)
        // only if bgpu accepted it: a refused one is reported to the
        // program's scopes and the previous configuration stays.
        let applied = with_handle::<WGPUDevice, _, _>(cfg.device, |d| {
            let scope = d.0.push_error_scope(wgpu::ErrorFilter::Validation);
            let ran = guarded(false, || {
                s.surface.configure(&d.0, &config);
                true
            });
            match pollster::block_on(scope.pop()) {
                Some(error) => {
                    d.0.report_validation_error(error.to_string());
                    false
                }
                None => ran,
            }
        })
        .unwrap_or(false);
        if applied {
            *s.config.lock() = Some(config.clone());
            #[cfg(target_os = "windows")]
            {
                *s.configured_device.lock() = cfg.device;
                *s.configured_root.lock() = win32::root_of(s.view_ptr);
                win32::diag("surfaceConfigure", s.view_ptr);
            }
        }
    });
}

/// `context.getCurrentTexture()` — acquire the next swapchain image.
/// Returns a texture handle (a [`WGPUSurfaceTexture`]) usable with
/// `textureCreateView` exactly like a device texture; the view is the
/// render-pass color attachment for this frame. Returns `0` if the
/// surface is unconfigured or the swapchain is lost (reconfigure and
/// retry, per the spec). Call `surfacePresent` after submitting the
/// frame's command buffers.
/// #5812 item 5 — rebind the swapchain after the backing window was
/// reparented. perry-ui creates widget HWNDs under a hidden *message-only*
/// parking window (`HWND_MESSAGE`) and moves them into the real app window
/// when the body mounts — typically AFTER `surfaceConfigure` already built
/// the swapchain. A DXGI swapchain created while its HWND hung under a
/// message-only window is outside DWM's composition tree: `Present`
/// succeeds forever but the content never reaches the screen (the reported
/// gray window). Re-`configure` alone doesn't help — wgpu's dx12 backend
/// calls `ResizeBuffers` on the *existing* swapchain, keeping the stale
/// binding — so on a top-level-ancestor change we recreate the
/// `wgpu::Surface` itself and configure the fresh one, which goes through
/// `CreateSwapChainForHwnd` against the HWND's current (visible) ancestry.
///
/// Lock discipline: the DashMap write borrow (`with_handle_mut`) never
/// nests another handle lookup — the device configure runs under the same
/// read-borrow pattern `surfaceConfigure` already uses.
#[cfg(target_os = "windows")]
fn rebind_surface_if_reparented(surface_handle: Handle) {
    // Debug escape hatch (bisection only): reproduce the pre-fix behavior.
    if std::env::var_os("PERRY_WEBGPU_NO_REBIND").is_some() {
        return;
    }
    // Cheap read: has the top-level ancestor changed since configure?
    let needs = with_handle::<WGPUSurface, _, _>(surface_handle, |s| {
        let root_now = win32::root_of(s.view_ptr);
        let cfg_root = *s.configured_root.lock();
        if cfg_root != 0 && root_now != 0 && root_now != cfg_root {
            Some((s.view_ptr, root_now))
        } else {
            None
        }
    })
    .flatten();
    let Some((view_ptr, root_now)) = needs else {
        return;
    };
    win32::diag("getCurrentTexture: window reparented — rebinding", view_ptr);

    // Build the replacement surface outside any handle borrow.
    let Some((window_handle, display_handle)) = surface_view::wrap(view_ptr) else {
        return;
    };
    let target = wgpu::SurfaceTargetUnsafe::RawHandle {
        raw_display_handle: Some(display_handle),
        raw_window_handle: window_handle,
    };
    // SAFETY: `view_ptr` referenced a live view when the surface was
    // created and the caller keeps it alive for the surface's lifetime
    // (same contract as `surfaceFromNativeView`).
    let new_surface = match unsafe { instance().create_surface_unsafe(target) } {
        Ok(s) => s,
        Err(e) => {
            eprintln!("webgpu surfaceGetCurrentTexture: rebind create_surface failed: {e}");
            return;
        }
    };

    // Swap it in under the write borrow (drops the old surface + its
    // stale swapchain), then configure under read borrows.
    let swapped = perry_ffi::with_handle_mut::<WGPUSurface, _, _>(surface_handle, |s| {
        *s.current.lock() = None; // stale frame from the old swapchain
        s.surface = new_surface;
        take_frame_handles(s)
    });
    let Some(prev) = swapped else {
        return;
    };
    free_frame_handles(Some(prev));
    let _ = with_handle::<WGPUSurface, _, _>(surface_handle, |s| {
        let device = *s.configured_device.lock();
        let config = s.config.lock().clone();
        if let Some(config) = config {
            let applied = with_handle::<WGPUDevice, _, _>(device, |d| {
                guarded((), || s.surface.configure(&d.0, &config));
            })
            .is_some();
            if applied {
                *s.configured_root.lock() = root_now;
                win32::diag("getCurrentTexture: swapchain recreated", s.view_ptr);
            } else {
                eprintln!(
                    "webgpu surfaceGetCurrentTexture: reparent rebind failed \
                     (device handle {device} gone?)"
                );
            }
        }
    });
}

#[no_mangle]
pub extern "C" fn js_webgpu_surface_get_current_texture(surface_handle: Handle) -> Handle {
    // #5812 item 5 (Windows): while the backing HWND is not visible —
    // parked under perry-ui's hidden parking window before `App()` mounts
    // the body, or the app window is hidden — report "not presentable
    // yet" (0) instead of acquiring. Presents against an invisible child
    // are never consumed by DWM, so after the swapchain queue fills
    // (buffer count + frame latency ≈ 10 frames) the next acquire blocks
    // the main thread FOREVER — before `App()` even runs. Returning 0
    // matches the macOS "view not yet on screen; wait + retry" contract
    // the render-loop examples already handle, and lets bounded-burst
    // renderers survive the mount instead of exhausting their frames
    // into the invisible parking window (the reporter's "15 frames
    // present fine but the window stays gray").
    #[cfg(target_os = "windows")]
    {
        let visible = with_handle::<WGPUSurface, _, _>(surface_handle, |s| {
            let v = win32::is_visible(s.view_ptr);
            if !v {
                win32::diag("getCurrentTexture: view not visible — not presentable", s.view_ptr);
            }
            v
        })
        .unwrap_or(false);
        if !visible {
            return 0;
        }
        rebind_surface_if_reparented(surface_handle);
    }

    let acquired = with_handle::<WGPUSurface, _, _>(surface_handle, |s| {
        if s.config.lock().is_none() {
            eprintln!(
                "webgpu surfaceGetCurrentTexture: the surface is not configured \
                 (surfaceConfigure has not run, or its configuration was refused)"
            );
            return false;
        }
        match guarded(wgpu::CurrentSurfaceTexture::Lost, || s.surface.get_current_texture()) {
            wgpu::CurrentSurfaceTexture::Success(st)
            | wgpu::CurrentSurfaceTexture::Suboptimal(st) => {
                *s.current.lock() = Some(st);
                true
            }
            // Not presentable yet (the view is not on screen, or no
            // drawable came in time): `0`, and the caller retries.
            wgpu::CurrentSurfaceTexture::Occluded | wgpu::CurrentSurfaceTexture::Timeout => false,
            other => {
                eprintln!("webgpu surfaceGetCurrentTexture: {other:?}");
                false
            }
        }
    })
    .unwrap_or(false);
    if !acquired {
        return 0;
    }

    let tex_handle = register_handle(WGPUSurfaceTexture { surface_handle });
    // Drop a prior frame's handle the caller never presented, so the
    // registry doesn't grow one entry per frame.
    let prev = with_handle::<WGPUSurface, _, _>(surface_handle, |s| {
        let views = std::mem::take(&mut *s.frame_views.lock());
        (std::mem::replace(&mut *s.issued_tex.lock(), tex_handle), views)
    });
    free_frame_handles(prev);
    tex_handle
}

/// Takes a surface's frame handles out, under its lookup: the
/// [`WGPUSurfaceTexture`] issued to JS and the views made from it.
fn take_frame_handles(s: &WGPUSurface) -> (Handle, Vec<Handle>) {
    let views = std::mem::take(&mut *s.frame_views.lock());
    (std::mem::replace(&mut *s.issued_tex.lock(), 0), views)
}

/// Frees what [`take_frame_handles`] took out. Not inside the surface's
/// lookup: that keeps the table's shard locked (see [`Made`]). A view used
/// after this is a validation error, as with a texture destroyed: the spec
/// destroys a canvas's texture when it is presented.
fn free_frame_handles(prev: Option<(Handle, Vec<Handle>)>) {
    let Some((tex, views)) = prev else {
        return;
    };
    for view in views {
        let _ = take_handle::<WGPUTextureView>(view);
        drop_handle(view);
    }
    if tex != 0 {
        let _ = take_handle::<WGPUSurfaceTexture>(tex);
        drop_handle(tex);
    }
}

/// Present the frame previously acquired by `getCurrentTexture`. The
/// browser presents implicitly at the end of the task that drew; native
/// wgpu requires an explicit hand-back, so this is a spec-extra (the one
/// call a ported render loop must add). No-op if nothing is in flight.
#[no_mangle]
pub extern "C" fn js_webgpu_surface_present(surface_handle: Handle) {
    let prev = with_handle::<WGPUSurface, _, _>(surface_handle, |s| {
        if let Some(st) = s.current.lock().take() {
            guarded((), || st.present());
            #[cfg(target_os = "windows")]
            win32::diag("surfacePresent", s.view_ptr);
        }
        take_frame_handles(s)
    });
    free_frame_handles(prev);
}

/// `context.unconfigure()` — drop the swapchain and any in-flight frame.
/// The surface can be re-`configure`d afterwards (e.g. after a resize).
#[no_mangle]
pub extern "C" fn js_webgpu_surface_unconfigure(surface_handle: Handle) {
    let prev = with_handle::<WGPUSurface, _, _>(surface_handle, |s| {
        *s.current.lock() = None;
        *s.config.lock() = None;
        take_frame_handles(s)
    });
    free_frame_handles(prev);
}

/// Release the surface and, if we created its view, the native view too.
/// Idempotent. (The wgpu `Surface` drops with the wrapper.)
#[no_mangle]
pub extern "C" fn js_webgpu_surface_drop(surface_handle: Handle) {
    if let Some(s) = take_handle::<WGPUSurface>(surface_handle) {
        *s.current.lock() = None;
        free_frame_handles(Some(take_frame_handles(&s)));
        if s.owned_view != 0 {
            surface_view::destroy(s.owned_view);
        }
    }
    drop_handle(surface_handle);
}

// ─── Per-platform native-view creation ──────────────────────────────
//
// `create` allocates a brand-new GPU-capable view (the `requestSurface`
// path); `wrap` builds raw-window handles from a caller-supplied view
// pointer (the `surfaceFromNativeView` path); `destroy` releases a view
// `create` allocated. Only the host target's arm compiles.
//
// `wrap` needs nothing but `raw-window-handle`, so it is wired on every
// platform that has a single unambiguous window-handle variant. `create`
// is currently implemented for macOS (where wgpu's Metal HAL turns a
// bare `NSView` into a `CAMetalLayer`-backed swapchain for us); other
// desktop targets allocate their view through perry-ui and use `wrap`.
/// Minimal user32 bindings for the reparent-detection fix + `PERRY_WEBGPU_DIAG`
/// window-state logging (#5812). Raw externs — not worth a `windows` crate
/// dependency for four calls.
#[cfg(target_os = "windows")]
mod win32 {
    #[repr(C)]
    pub struct Rect {
        pub left: i32,
        pub top: i32,
        pub right: i32,
        pub bottom: i32,
    }

    #[link(name = "user32")]
    extern "system" {
        fn GetAncestor(hwnd: isize, ga_flags: u32) -> isize;
        fn GetParent(hwnd: isize) -> isize;
        fn IsWindowVisible(hwnd: isize) -> i32;
        fn GetWindowRect(hwnd: isize, rect: *mut Rect) -> i32;
    }

    const GA_ROOT: u32 = 2;

    /// Top-level ancestor of `hwnd` (the window DWM composes it under).
    pub fn root_of(hwnd: i64) -> i64 {
        unsafe { GetAncestor(hwnd as isize, GA_ROOT) as i64 }
    }

    /// Whole-chain visibility: false while the window (or any ancestor —
    /// e.g. perry-ui's hidden parking window) is not shown.
    pub fn is_visible(hwnd: i64) -> bool {
        unsafe { IsWindowVisible(hwnd as isize) != 0 }
    }

    /// One-line window-state dump, gated on `PERRY_WEBGPU_DIAG=1`.
    pub fn diag(tag: &str, hwnd: i64) {
        if std::env::var_os("PERRY_WEBGPU_DIAG").is_none() {
            return;
        }
        unsafe {
            let mut rc = Rect {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            };
            GetWindowRect(hwnd as isize, &mut rc);
            eprintln!(
                "[webgpu diag] {tag}: hwnd={hwnd:#x} visible={} parent={:#x} root={:#x} rect=({},{})-({},{})",
                IsWindowVisible(hwnd as isize),
                GetParent(hwnd as isize) as i64,
                root_of(hwnd),
                rc.left,
                rc.top,
                rc.right,
                rc.bottom,
            );
        }
    }
}

mod surface_view {
    use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

    pub struct NativeView {
        pub view_ptr: i64,
        pub window_handle: RawWindowHandle,
        pub display_handle: RawDisplayHandle,
    }

    #[cfg(target_os = "macos")]
    pub fn create(width: u32, height: u32) -> Option<NativeView> {
        use objc2::rc::Retained;
        use objc2::MainThreadOnly;
        use objc2_app_kit::NSView;
        use objc2_foundation::{MainThreadMarker, NSPoint, NSRect, NSSize};
        use raw_window_handle::{AppKitDisplayHandle, AppKitWindowHandle};
        use std::ptr::NonNull;

        // A swapchain view must be created on the main thread — bail
        // clearly rather than tripping AppKit's own assertion deep in
        // wgpu if a worker called us.
        let Some(mtm) = MainThreadMarker::new() else {
            eprintln!("webgpu requestSurface: must be called on the main thread");
            return None;
        };
        let frame = NSRect::new(
            NSPoint::new(0.0, 0.0),
            NSSize::new(width as f64, height as f64),
        );
        // Standard AppKit alloc/init on the main thread (`mtm` proves it).
        let view = {
            let v = NSView::initWithFrame(NSView::alloc(mtm), frame);
            // `wantsLayer` lets wgpu attach a CAMetalLayer to this view.
            v.setWantsLayer(true);
            v
        };
        // Leak a +1 reference: the surface owns the view for its
        // lifetime. perry-ui's `embedNativeView` retains its own +1, so
        // the view survives until both release it. `destroy` reclaims
        // this ref.
        let raw: *mut NSView = Retained::into_raw(view);
        let ns_view = NonNull::new(raw as *mut std::ffi::c_void)?;
        Some(NativeView {
            view_ptr: raw as i64,
            window_handle: RawWindowHandle::AppKit(AppKitWindowHandle::new(ns_view)),
            display_handle: RawDisplayHandle::AppKit(AppKitDisplayHandle::new()),
        })
    }

    #[cfg(not(target_os = "macos"))]
    pub fn create(_width: u32, _height: u32) -> Option<NativeView> {
        // Only macOS can allocate the view itself today. On other
        // platforms the toolkit owns view creation — make the view via
        // perry-ui and adopt it with `surfaceFromNativeView`.
        eprintln!(
            "webgpu requestSurface: window creation is only wired on macOS; \
             create the platform view via perry-ui and pass its pointer to \
             surfaceFromNativeView()"
        );
        None
    }

    #[cfg(target_os = "macos")]
    pub fn destroy(view_ptr: i64) {
        use objc2::rc::Retained;
        use objc2_app_kit::NSView;
        if view_ptr == 0 {
            return;
        }
        // Reclaim the +1 leaked in `create`; dropping releases it.
        // SAFETY: `view_ptr` came from `Retained::into_raw` in `create`
        // and is released exactly once (guarded by `owned_view != 0`).
        unsafe {
            let _ = Retained::from_raw(view_ptr as *mut NSView);
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn destroy(_view_ptr: i64) {}

    /// A view's width and height in device pixels, and its scale.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn size(view_ptr: i64) -> Option<(u32, u32, Option<f64>)> {
        use objc2::msg_send;
        use objc2::runtime::AnyObject;
        use objc2_foundation::{MainThreadMarker, NSRect};
        if view_ptr == 0 {
            return None;
        }
        if MainThreadMarker::new().is_none() {
            eprintln!("webgpu surfaceGetViewSize: must be called on the main thread");
            return None;
        }
        let view = view_ptr as *mut AnyObject;
        // SAFETY: the surface's view is live (the host's promise to
        // `surfaceFromNativeView`, or our own reference), and this is the
        // main thread.
        unsafe {
            let bounds: NSRect = msg_send![view, bounds];
            #[cfg(target_os = "macos")]
            let scale: f64 = {
                let window: *mut AnyObject = msg_send![view, window];
                if window.is_null() {
                    // In no window yet: the screen a new one opens on.
                    let screen: *mut AnyObject = msg_send![objc2::class!(NSScreen), mainScreen];
                    if screen.is_null() { 1.0 } else { msg_send![screen, backingScaleFactor] }
                } else {
                    msg_send![window, backingScaleFactor]
                }
            };
            #[cfg(target_os = "ios")]
            let scale: f64 = {
                let traits: *mut AnyObject = msg_send![view, traitCollection];
                let scale: f64 = msg_send![traits, displayScale];
                // 0 is UIKit's "unspecified", before the view is in a window.
                if scale > 0.0 { scale } else { 1.0 }
            };
            let pixels = |points: f64| (points * scale).round().max(0.0) as u32;
            Some((pixels(bounds.size.width), pixels(bounds.size.height), Some(scale)))
        }
    }

    #[cfg(target_os = "windows")]
    pub fn size(view_ptr: i64) -> Option<(u32, u32, Option<f64>)> {
        use windows::Win32::Foundation::{HWND, RECT};
        use windows::Win32::UI::HiDpi::GetDpiForWindow;
        use windows::Win32::UI::WindowsAndMessaging::GetClientRect;
        if view_ptr == 0 {
            return None;
        }
        let hwnd = HWND(view_ptr as *mut std::ffi::c_void);
        let mut rect = RECT::default();
        // SAFETY: both calls fail on a window that is gone.
        let dpi = unsafe {
            GetClientRect(hwnd, &mut rect).ok()?;
            GetDpiForWindow(hwnd)
        };
        let side = |from: i32, to: i32| (to - from).max(0) as u32;
        Some((
            side(rect.left, rect.right),
            side(rect.top, rect.bottom),
            (dpi != 0).then(|| dpi as f64 / 96.0),
        ))
    }

    #[cfg(target_os = "android")]
    pub fn size(view_ptr: i64) -> Option<(u32, u32, Option<f64>)> {
        let window = std::ptr::NonNull::new(view_ptr as *mut ndk::native_window::NativeWindow as *mut _)?;
        // SAFETY: the host keeps the `ANativeWindow` alive with the surface;
        // the clone takes and releases a reference of its own.
        let window = unsafe { ndk::native_window::NativeWindow::clone_from_ptr(window) };
        Some((window.width().max(0) as u32, window.height().max(0) as u32, None))
    }

    /// No surface exists on the other systems, so no view does.
    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "windows",
        target_os = "android"
    )))]
    pub fn size(_view_ptr: i64) -> Option<(u32, u32, Option<f64>)> {
        None
    }

    /// Build `(window, display)` raw handles from a caller-supplied
    /// native view pointer. Returns `None` on platforms whose handle is
    /// ambiguous from a single pointer (e.g. X11/Wayland, which also
    /// need a display connection) — those need a richer entry point.
    #[allow(unused_variables)]
    pub fn wrap(view_ptr: i64) -> Option<(RawWindowHandle, RawDisplayHandle)> {
        // Windows wraps an integer HWND (NonZeroIsize) and the fallback
        // arm wraps nothing — only the pointer-handle platforms need
        // NonNull, so scope the import to them to stay warning-free.
        #[cfg(any(target_os = "macos", target_os = "ios", target_os = "android"))]
        use std::ptr::NonNull;
        #[cfg(target_os = "macos")]
        {
            use raw_window_handle::{AppKitDisplayHandle, AppKitWindowHandle};
            let v = NonNull::new(view_ptr as *mut std::ffi::c_void)?;
            Some((
                RawWindowHandle::AppKit(AppKitWindowHandle::new(v)),
                RawDisplayHandle::AppKit(AppKitDisplayHandle::new()),
            ))
        }
        #[cfg(target_os = "ios")]
        {
            use raw_window_handle::{UiKitDisplayHandle, UiKitWindowHandle};
            let v = NonNull::new(view_ptr as *mut std::ffi::c_void)?;
            Some((
                RawWindowHandle::UiKit(UiKitWindowHandle::new(v)),
                RawDisplayHandle::UiKit(UiKitDisplayHandle::new()),
            ))
        }
        #[cfg(target_os = "windows")]
        {
            use raw_window_handle::{Win32WindowHandle, WindowsDisplayHandle};
            let hwnd = std::num::NonZeroIsize::new(view_ptr as isize)?;
            Some((
                RawWindowHandle::Win32(Win32WindowHandle::new(hwnd)),
                RawDisplayHandle::Windows(WindowsDisplayHandle::new()),
            ))
        }
        #[cfg(target_os = "android")]
        {
            use raw_window_handle::{AndroidDisplayHandle, AndroidNdkWindowHandle};
            // `view_ptr` is an `ANativeWindow*` (e.g. from
            // `ANativeWindow_fromSurface`), not a Java `View`.
            let w = NonNull::new(view_ptr as *mut std::ffi::c_void)?;
            Some((
                RawWindowHandle::AndroidNdk(AndroidNdkWindowHandle::new(w)),
                RawDisplayHandle::Android(AndroidDisplayHandle::new()),
            ))
        }
        #[cfg(not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "windows",
            target_os = "android"
        )))]
        {
            // X11/Wayland need a display connection alongside the window,
            // which a single pointer can't carry — see the README's
            // platform-status note.
            eprintln!(
                "webgpu surfaceFromNativeView: not wired on this platform \
                 (X11/Wayland need a display handle too)"
            );
            None
        }
    }
}

mod glsl;

/// A WebGL 2 program's two shaders (GLSL ES 3.00) as WGSL, for a WebGL 2
/// layer drawn with WebGPU (see `glsl.rs`). Returns JSON: `{ vertex,
/// fragment, uniformSize, uniforms, attributes, textures }`, or `{ error }`
/// with the compiler's message, as a WebGL program's info log would carry it.
/// With `points` non-zero the vertex shader draws each point as a quad.
#[no_mangle]
pub unsafe extern "C" fn js_webgpu_glsl_to_wgsl(
    vertex_ptr: *const StringHeader,
    fragment_ptr: *const StringHeader,
    points: f64,
) -> i64 {
    let json = match (read_str(vertex_ptr), read_str(fragment_ptr)) {
        (Some(vs), Some(fs)) => match guarded(Err("the translator failed".to_string()), || glsl::translate(&vs, &fs, points != 0.0)) {
            Ok(t) => serde_json::to_string(&t).unwrap_or_else(|e| serde_json::json!({ "error": e.to_string() }).to_string()),
            Err(e) => serde_json::json!({ "error": e }).to_string(),
        },
        _ => serde_json::json!({ "error": "a shader is not a string" }).to_string(),
    };
    perry_ffi::alloc_string(&json).as_raw() as i64
}

#[cfg(test)]
mod tests {
    #[test]
    fn omitted_descriptors_take_the_spec_defaults() {
        let m = super::MultisampleStateDesc::default();
        assert_eq!((m.count, m.mask, m.alpha_to_coverage_enabled), (1, !0u64, false));
        let s = super::SamplerDescriptor::default();
        assert_eq!((s.lod_min_clamp, s.lod_max_clamp, s.max_anisotropy), (0.0, 32.0, 1));
    }

    use super::*;

    #[test]
    fn preferred_surface_format_is_never_srgb() {
        use wgpu::TextureFormat as F;
        // Direct3D 12's order: the -srgb variant first.
        let d3d12 = [F::Bgra8UnormSrgb, F::Bgra8Unorm, F::Rgba8Unorm, F::Rgba16Float];
        assert_eq!(preferred_surface_format(&d3d12), Some(F::Bgra8Unorm));
        assert_eq!(preferred_surface_format(&[F::Rgba8UnormSrgb, F::Rgba8Unorm]), Some(F::Rgba8Unorm));
        // Never a format the surface does not offer: configure would refuse it.
        assert_eq!(preferred_surface_format(&[F::Bgra8UnormSrgb, F::Rgba16Float]), Some(F::Rgba16Float));
        assert_eq!(preferred_surface_format(&[F::Bgra8UnormSrgb]), Some(F::Bgra8UnormSrgb));
        assert_eq!(preferred_surface_format(&[F::Rgba16Float]), Some(F::Rgba16Float));
        assert_eq!(preferred_surface_format(&[]), None);
    }

    #[test]
    fn parse_buffer_bindings() {
        assert!(matches!(
            parse_buffer_binding_type("uniform"),
            wgpu::BufferBindingType::Uniform
        ));
        assert!(matches!(
            parse_buffer_binding_type("storage"),
            wgpu::BufferBindingType::Storage { read_only: false }
        ));
        assert!(matches!(
            parse_buffer_binding_type("read-only-storage"),
            wgpu::BufferBindingType::Storage { read_only: true }
        ));
        // unknown defaults to uniform — same fallback the spec uses.
        assert!(matches!(
            parse_buffer_binding_type("garbage"),
            wgpu::BufferBindingType::Uniform
        ));
    }

    #[test]
    fn parse_view_dim_defaults_2d() {
        assert!(matches!(
            parse_view_dimension(None),
            wgpu::TextureViewDimension::D2
        ));
        assert!(matches!(
            parse_view_dimension(Some("3d")),
            wgpu::TextureViewDimension::D3
        ));
        assert!(matches!(
            parse_view_dimension(Some("cube")),
            wgpu::TextureViewDimension::Cube
        ));
    }

    #[test]
    fn parse_format_known_and_unknown() {
        assert!(matches!(parse_texture_format("rgba8unorm"), Some(wgpu::TextureFormat::Rgba8Unorm)));
        assert!(matches!(parse_texture_format("depth32float"), Some(wgpu::TextureFormat::Depth32Float)));
        assert!(matches!(
            parse_texture_format("bc1-rgba-unorm-srgb"),
            Some(wgpu::TextureFormat::Bc1RgbaUnormSrgb)
        ));
        assert!(matches!(
            parse_texture_format("astc-10x8-unorm-srgb"),
            Some(wgpu::TextureFormat::Astc {
                block: wgpu::AstcBlock::B10x8,
                channel: wgpu::AstcChannel::UnormSrgb
            })
        ));
        assert!(parse_texture_format("astc-3x3-unorm").is_none());
        assert!(parse_texture_format("definitely-not-a-format").is_none());
    }

    #[test]
    fn buffer_descriptor_round_trip() {
        let json = r#"{"size": 1024, "usage": 140, "mappedAtCreation": true}"#;
        let d: BufferDescriptor = serde_json::from_str(json).unwrap();
        assert_eq!(d.size, 1024);
        assert_eq!(d.usage, 140);
        assert!(d.mapped_at_creation);
        assert!(d.label.is_none());
    }

    #[test]
    fn bind_group_layout_descriptor_buffer_entry() {
        let json = r#"{
            "entries": [
              {"binding": 0, "visibility": 4, "buffer": {"type": "storage"}},
              {"binding": 1, "visibility": 4, "buffer": {"type": "read-only-storage"}}
            ]
        }"#;
        let d: BglDescriptor = serde_json::from_str(json).unwrap();
        assert_eq!(d.entries.len(), 2);
        assert_eq!(d.entries[0].binding, 0);
        assert_eq!(d.entries[0].visibility, 4);
        assert_eq!(
            d.entries[0].buffer.as_ref().unwrap().ty,
            "storage".to_string()
        );
    }

    #[test]
    fn pipeline_layout_descriptor_handles() {
        let json = r#"{"bindGroupLayouts": [42, 99]}"#;
        let d: PipelineLayoutDescriptor = serde_json::from_str(json).unwrap();
        assert_eq!(d.bind_group_layouts, vec![42i64, 99i64]);
    }

    #[test]
    fn compute_pipeline_descriptor_layout_auto() {
        let json = r#"{
            "layout": "auto",
            "compute": {"module": 5, "entryPoint": "main"}
        }"#;
        let d: ComputePipelineDescriptor = serde_json::from_str(json).unwrap();
        assert!(matches!(d.layout, serde_json::Value::String(ref s) if s == "auto"));
        assert_eq!(d.compute.module, 5);
        assert_eq!(d.compute.entry_point.as_deref(), Some("main"));
    }

    #[test]
    fn compute_pipeline_descriptor_layout_handle() {
        let json = r#"{
            "layout": 7,
            "compute": {"module": 5}
        }"#;
        let d: ComputePipelineDescriptor = serde_json::from_str(json).unwrap();
        assert!(matches!(d.layout, serde_json::Value::Number(_)));
        assert!(d.compute.entry_point.is_none());
    }

    #[test]
    fn bind_group_descriptor_buffer_entry() {
        let json = r#"{
            "layout": 1,
            "entries": [
              {"binding": 0, "resource": {"buffer": 5, "offset": 0, "size": 64}}
            ]
        }"#;
        let d: BindGroupDescriptor = serde_json::from_str(json).unwrap();
        assert_eq!(d.layout, 1);
        assert_eq!(d.entries.len(), 1);
        match &d.entries[0].resource {
            BindGroupResource::Buffer(b) => {
                assert_eq!(b.buffer, 5);
                assert_eq!(b.size, 64);
            }
            _ => panic!("expected Buffer resource"),
        }
    }

    #[test]
    fn texture_descriptor_round_trip() {
        let json = r#"{
            "size": {"width": 256, "height": 256},
            "format": "rgba8unorm",
            "usage": 18,
            "viewFormats": ["rgba8unorm-srgb"]
        }"#;
        let d: TextureDescriptor = serde_json::from_str(json).unwrap();
        assert_eq!(d.size.width, 256);
        assert_eq!(d.size.height, 256);
        assert_eq!(d.size.depth_or_array_layers, 1); // default
        assert_eq!(d.format.0, wgpu::TextureFormat::Rgba8Unorm);
        assert_eq!(d.usage, 18);
        assert_eq!(d.view_formats, vec![Format(wgpu::TextureFormat::Rgba8UnormSrgb)]);
    }

    #[test]
    fn sampler_descriptor_defaults() {
        let json = r#"{}"#;
        let d: SamplerDescriptor = serde_json::from_str(json).unwrap();
        assert!(d.address_mode_u.is_none());
        assert!(d.compare.is_none());
        assert_eq!(d.lod_min_clamp, 0.0);
        assert_eq!(d.lod_max_clamp, 32.0); // default
        assert_eq!(d.max_anisotropy, 1); // default
    }

    #[test]
    fn render_pipeline_descriptor_minimal() {
        // Vertex stage only, no fragment, layout: "auto" — exercises
        // the most-defaulted path through the parser.
        let json = r#"{
            "layout": "auto",
            "vertex": {"module": 7}
        }"#;
        let d: RenderPipelineDescriptor = serde_json::from_str(json).unwrap();
        assert_eq!(d.vertex.module, 7);
        assert!(d.vertex.buffers.is_empty());
        assert!(d.fragment.is_none());
        assert!(d.depth_stencil.is_none());
    }

    #[test]
    fn render_pipeline_descriptor_full() {
        let json = r#"{
            "layout": 1,
            "vertex": {
                "module": 7,
                "entryPoint": "vs_main",
                "buffers": [
                    {
                        "arrayStride": 32,
                        "stepMode": "vertex",
                        "attributes": [
                            {"format": "float32x3", "offset": 0,  "shaderLocation": 0},
                            {"format": "float32x2", "offset": 12, "shaderLocation": 1}
                        ]
                    }
                ]
            },
            "primitive": {"topology": "triangle-list", "cullMode": "back"},
            "depthStencil": {
                "format": "depth32float",
                "depthWriteEnabled": true,
                "depthCompare": "less"
            },
            "multisample": {"count": 4, "alphaToCoverageEnabled": true},
            "fragment": {
                "module": 8,
                "entryPoint": "fs_main",
                "targets": [
                    {"format": "bgra8unorm", "writeMask": 15}
                ]
            }
        }"#;
        let d: RenderPipelineDescriptor = serde_json::from_str(json).unwrap();
        assert_eq!(d.vertex.buffers.len(), 1);
        assert_eq!(d.vertex.buffers[0].attributes.len(), 2);
        assert_eq!(d.multisample.count, 4);
        assert!(d.multisample.alpha_to_coverage_enabled);
        let frag = d.fragment.as_ref().unwrap();
        assert_eq!(frag.targets.len(), 1);
    }

    #[test]
    fn render_pass_descriptor_with_color_attachment() {
        let json = r#"{
            "colorAttachments": [
                {
                    "view": 5,
                    "loadOp": "clear",
                    "storeOp": "store",
                    "clearValue": {"r": 0.1, "g": 0.2, "b": 0.3, "a": 1.0}
                }
            ]
        }"#;
        let d: RenderPassDescriptor = serde_json::from_str(json).unwrap();
        assert_eq!(d.color_attachments.len(), 1);
        let att = d.color_attachments[0].as_ref().unwrap();
        assert_eq!(att.view, 5);
        assert_eq!(att.load_op.as_deref(), Some("clear"));
    }

    #[test]
    fn bind_group_resource_sampler_and_texture_view() {
        // The new {sampler:n} / {textureView:n} wire shapes — see the
        // module-level doc comment on `BindGroupResource`.
        let json = r#"{
            "layout": 1,
            "entries": [
              {"binding": 0, "resource": {"sampler": 11}},
              {"binding": 1, "resource": {"textureView": 22}},
              {"binding": 2, "resource": {"buffer": 33}}
            ]
        }"#;
        let d: BindGroupDescriptor = serde_json::from_str(json).unwrap();
        assert_eq!(d.entries.len(), 3);
        assert!(matches!(
            d.entries[0].resource,
            BindGroupResource::Sampler { sampler: 11 }
        ));
        assert!(matches!(
            d.entries[1].resource,
            BindGroupResource::TextureView { texture_view: 22 }
        ));
        assert!(matches!(d.entries[2].resource, BindGroupResource::Buffer(_)));
    }

    #[test]
    fn write_texture_call_round_trip() {
        let json = r#"{
            "destination": {
                "texture": 5,
                "mipLevel": 0,
                "origin": {"x": 0, "y": 0, "z": 0},
                "aspect": "all"
            },
            "dataLayout": {"offset": 0, "bytesPerRow": 1024, "rowsPerImage": 256},
            "size": {"width": 256, "height": 256}
        }"#;
        let c: WriteTextureCall = serde_json::from_str(json).unwrap();
        assert_eq!(c.destination.texture, 5);
        assert_eq!(c.data_layout.bytes_per_row, 1024);
        assert_eq!(c.size.width, 256);
    }

    #[test]
    fn query_set_descriptor_round_trip() {
        let d: QuerySetDescriptor =
            serde_json::from_str(r#"{"type": "timestamp", "count": 16}"#).unwrap();
        assert_eq!(d.ty, "timestamp");
        assert_eq!(d.count, 16);
    }

    #[test]
    fn parse_address_mode_defaults_clamp() {
        assert!(matches!(parse_address_mode(None), wgpu::AddressMode::ClampToEdge));
        assert!(matches!(
            parse_address_mode(Some("repeat")),
            wgpu::AddressMode::Repeat
        ));
    }

    #[test]
    fn parse_blend_factor_known_and_fallback() {
        assert!(matches!(
            parse_blend_factor(Some("zero")),
            wgpu::BlendFactor::Zero
        ));
        assert!(matches!(
            parse_blend_factor(Some("one-minus-src-alpha")),
            wgpu::BlendFactor::OneMinusSrcAlpha
        ));
        assert!(matches!(parse_blend_factor(None), wgpu::BlendFactor::One));
        // Unknown falls back to one.
        assert!(matches!(parse_blend_factor(Some("nope")), wgpu::BlendFactor::One));
    }

    // End-to-end wgpu tests need a live GPU adapter, which we can't
    // assume in CI. The wrapper just plumbs through wgpu's public
    // methods, which have their own upstream test coverage. Smoke
    // testing happens via TS integration in release builds (mirrors
    // iroh-bindings' approach).
}
