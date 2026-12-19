# @perryts/webgpu on bgpu

The binding's GPU layer is [bgpu](https://github.com/Bloom-Engine/bgpu), the Bloom
engine's own GPU layer, instead of wgpu. bgpu's API follows wgpu 29's names, so `Cargo.toml` imports it under the
name `wgpu` (`wgpu = { package = "bgpu", version = "=0.1.0-alpha.7" }`, from crates.io), and the port reads as a diff of API differences, not renames.
The plan bgpu follows is RFC 0004 (`docs/rfc/0004-bgpu.md` in Bloom-Engine/engine), sections 6 to 8. Its two
layers for exactly this program, `bgpu-webgpu` and `bgpu-wgpu`, do not exist yet. This binding is written
against bgpu itself.

**Verified** on Metal through bgpu `0.1.0-alpha.3` with perry `2e1d018897` (macOS, Apple silicon). Every
device runs with bgpu's full WebGPU validation (`Validation::Full`). Each headless example prints PASS:
- `examples/compute-readback`: a compute pass, a copy, a `MAP_READ` readback, a buffer mapped at
  creation;
- `examples/error-scopes`: scopes on the JS thread and carried to an async pipeline's worker, misuse as a
  validation error, a call on a locked encoder and the failed finish after it, an uncaptured error reported while
  the program goes on;
- `examples/msaa-resolve`: a 4-sample triangle resolved through `resolveTarget` and read back, with
  blended pixels along its edges, its colour bound through the pipeline's own layout;
- `examples/stencil-mask`: a stencil written and stored in one pass, loaded in the next, and drawn
  through with a stencil reference;
- `examples/occlusion-query`: four occlusion queries, hidden, in front, empty and uncovered, resolved and read
  back as 0, non-zero, 0, non-zero;
- `examples/blend-constant`: blending by a constant set in one pass, and by 0 in the next;
- `examples/read-only-depth`: a pass tests against a read-only depth target and reads the same texture in its
  shader, and the depth is kept; the same pass with the depth writable is a validation error;
- `examples/destroy`: a destroyed buffer or texture used afterwards is a validation error, and a command buffer
  recorded before the destroy and submitted after it is refused, so nothing of it runs; a destroyed query set
  resolved, or counted into by a render pass, is a validation error;
- `examples/features`: on a device without the features, a BC texture, a `depth32float-stencil8` texture, a
  timestamp query set and an `unclippedDepth` pipeline are each a validation error naming the feature; a name that
  is no format or no feature is an error; all 42 core formats make a texture, and so do all BC and ASTC formats on
  a device that asks for their feature.
- `examples/shadow-compare`: a depth texture written in one pass and read in the next through a comparison
  sampler (`textureSampleCompare`), as a shadow map is: `depth32float` and `depth24plus`, the pipeline's own layout
  and an explicit one, a clockwise front face with culling and a viewport, and the shadow pass submitted while the
  main pass is open on another encoder;
- `examples/limits`: a device asked for nothing has WebGPU's default limits; one asked for the adapter's largest
  2D texture makes it, and the default device refuses it; a limit beyond the adapter's or a name that is no limit
  rejects the request; `requestAdapter(undefined)` is accepted;
- `examples/indirect`: `drawIndirect`, `drawIndexedIndirect` and `dispatchWorkgroupsIndirect` read their arguments
  from a buffer at an offset; a destroyed indirect buffer is a validation error;
- `examples/timestamp-writes`: a render pass and a compute pass write when they began and ended into a
  `"timestamp"` query set (`timestampWrites`); resolved, no time is 0 and no pass ends before it begins;
- `examples/pipeline-constants`: a stage's `constants` (compute, vertex and fragment) set the shader's `override`s
  by name, by `@id` and as a boolean; an override with no default and no constant is a validation error;
- `examples/depth-slice`: passes clear and draw into single slices of a 3D texture (`depthSlice`), two of them in one
  pass; a 3D view with no slice, a slice past the depth and a slice on a 2D view are validation errors;
- `examples/zero-counts`: an `instanceCount` or workgroup count of 0 does nothing, and an omitted one is 1.

These seven were added after 0.4.0. All pass on Metal, on Vulkan through MoltenVK and on Direct3D 12 (#16: 0.4.4 on
bgpu alpha.5, AMD Radeon 760M, Windows 11), as does the frame copy in `surface-configure`. None of the seven has run on
Linux or Android.

**On bgpu `0.1.0-alpha.6`** (perry `cd89677e03`): all sixteen console examples and the three window examples pass on Metal
and on Vulkan through MoltenVK. Direct3D 12 last ran on alpha.5, Linux and Android on alpha.3 or earlier.

And in a window:
- `examples/triangle-macos` draws the triangle;
- `examples/surface-configure` prints PASS: a format the window does not offer is a validation error naming the
  ones it does, the surface then gives no frame, and configured with its preferred format it draws; a frame is
  copied out of the surface's texture before it is presented (a surface configured with `COPY_SRC`), on Metal.

Both also pass on Direct3D 12 (see below). They are built with `PERRY_FACTS_FAMILY_LINK=0` for now (PerryTS/perry#16897).

perry builds and links every library `panic=abort`, so the binding's `catch_unwind` guards catch nothing under
perry: a panic in bgpu ends the program. Under `Validation::Full` bgpu reports misuse as validation errors
instead; any panic left is a bgpu bug to report.

**Other backends.** bgpu picks Vulkan on Linux and Android and Direct3D 12 on Windows; the `vulkan` feature picks
Vulkan on any target (in the app's `perry.toml`: `[native-library."@perryts/webgpu"] features = ["vulkan"]`).

- **Vulkan on macOS (MoltenVK):** all nine headless examples print PASS. This found a binding bug Metal hid: a
  pipeline without `multisample` had sample mask 0, which Vulkan honours by drawing nothing.
- **Windows (Direct3D 12):** all nine print PASS on an AMD Radeon 760M under Windows 11, cross-compiled from macOS
  (#7 on the git pin before alpha.3, #8 on alpha.3, which adds `depth32float-stencil8`). The `.exe`s import
  `d3d12.dll`, `dxgi.dll`, system DLLs and `VCRUNTIME140.dll`. That adapter offers neither ETC2 nor ASTC, so
  `features` skips them.
- **Linux (Vulkan):** all nine print PASS, cross-compiled for `linux-aarch64` and run in an Ubuntu 24.04 VM on Mesa's
  lavapipe (Vulkan 1.4). This found a binding hang the Mac hid; see below.
- **Android (Vulkan):** all nine print PASS on the Pixel 8 emulator (Android 15, arm64). An Android program starts
  through perry's app shell, so each example ran inside a small `perry/ui` app; `console.log` goes to logcat under the
  tag `Perry`. The emulator offers no ETC2, so `features` skips it.
- **The hang:** perry-ffi's `with_handle` keeps the handle table's shard locked while its closure runs, and
  `register_handle` writes to the same table. The binding created objects inside the parent's lookup, which hung
  whenever the new id fell in the parent's shard: within a few objects on a 4-core VM, rarely on a many-core Mac. New
  objects are now registered after the lookup returns; perry-ffi is being made safe for this too.
- **Windows in a window (#8):** `triangle-macos` draws the triangle with the expected pixels (centre 255,115,25,
  corner 18,18,23) and `surface-configure` prints PASS, on the same AMD Radeon 760M. Two differences from Metal
  showed. Direct3D 12 lists `bgra8unorm-srgb` first, so `surfaceGetPreferredFormat` no longer returns the first
  format: it prefers `bgra8unorm` or `rgba8unorm`, as `getPreferredCanvasFormat()` does. And Direct3D 12 offers
  `rgba8unorm` for a window, so the example now asks for `r8unorm` as the format no window offers.
- **MoltenVK in a window:** works from bgpu alpha.4 (engine #547): `surface-configure` prints PASS and
  `triangle-macos` shows the same colours as on Metal.
- **Following the view's size:** `surfaceGetViewSize` gives the view's size in device pixels and its scale.
  `examples/surface-resize` configures the surface again when its view changes size, and passes on Metal and MoltenVK
  (scale 2). With `STAY=1`, a window resized to 700x500 points gave 1400x936 pixels (its title bar is 32 points). On
  iOS and Android the call compiles and has not run.
- **Following the view's size on Windows (#16):** passes at scale 1.5, with two fixes that run needed. Up to 0.4.4 the
  binding kept the views made from a presented frame, and Direct3D 12 does not resize a swap chain while one is left:
  every later frame was `Outdated`. The surface now frees a frame's views with the frame (#18), so a view used after
  `surfacePresent` is a validation error. And perry-ui on Windows did not resize the view itself; that needs a perry
  with PerryTS/perry#17118.
- **iOS builds:** bgpu up to alpha.5 does not compile for iOS with `libc` 0.2.190 or newer (`proc_pid_rusage` is
  declared for macOS only there), so 0.4.0 to 0.4.3 of this package do not either. 0.4.4 held `libc` back; alpha.6 has
  the fix. `cargo check` passes for `aarch64-apple-ios` and its simulator; nothing has been linked or run there.
- **Not tried in a window:** Android and iOS. Linux has no window support in the binding.

**Status of the gaps below** (bgpu `0.1.0-alpha.2`): 7 (`destroy()`) closed (#483, #484); 9 (owned passes) closed (#476, #478, #481); 10 (read-only
depth/stencil) closed (#471, #472, #474); 5 (blend constant) closed (#469, #470); 4 (occlusion queries) closed (#467); 6 (stencil) closed (#465); 3 (render pipeline layouts) closed (#464); 8 (MSAA resolve) closed (#462); 1 closed apart from `map_async` waiting for all submitted
work (engine #457); 2 closed (#458, #459: per-device scopes and handler, device loss, `ErrorScope` exported,
scopes carried to workers); 11 closed (#461; #484 a failed pipeline, #485 missing features, #486 surface configuration, #488 format tables,
#490 and #492 texture creation and uncaught errors under `Validation::Full`). The rest are open. The table below is as first written,
against bgpu main `212f248c`.

## Every wgpu call, against bgpu

The 69 exported `js_webgpu_*` functions, grouped. "Same" means the call exists in bgpu with wgpu 29's shape.
"Renamed" is a wgpu 22 → 29 difference, not a bgpu one.

| Exported functions | wgpu calls | bgpu |
|---|---|---|
| `request_adapter` | `Instance::new`, `Instance::request_adapter` | Same. `InstanceDescriptor::new_without_display_handle()`; the result is a `Result` (renamed). `compatible_surface` is ignored on Metal. |
| `adapter_request_device` | `Adapter::request_device` | Same, one argument; `experimental_features` (renamed). |
| `adapter_drop`, `device_destroy` | drop | Drop. **No `Device::destroy` and no device loss** (gap 2). |
| `device_create_buffer` | `Device::create_buffer` | Same, but **`mapped_at_creation: true` is an `assert!` on Metal** (gap 1). |
| `buffer_destroy` | drop | Drop. **No `Buffer::destroy`** (gap 7). |
| `buffer_map_async` | `BufferSlice::map_async` | Exists. **Calls back when all work submitted so far is done, not when the buffer is free; the mode is ignored** (gap 1). |
| `buffer_get_mapped_range` | `BufferSlice::get_mapped_range` | Exists, **read only: `assert!`s `MAP_READ`; no `get_mapped_range_mut`** (gap 1). |
| `buffer_unmap` | `Buffer::unmap` | **A no-op; no mapping states** (gap 1). |
| `device_create_shader_module` | `Device::create_shader_module` | Same. |
| `device_create_bind_group_layout`, `device_create_bind_group`, `device_create_sampler`, `device_create_texture`, `texture_create_view` | `Device::create_*`, `Texture::create_view` | Same (`TextureViewDescriptor::usage`, `MipmapFilterMode`: renamed). |
| `device_create_pipeline_layout` | `Device::create_pipeline_layout` | Same (`&[Option<&BindGroupLayout>]`, `immediate_size`: renamed). |
| `device_create_compute_pipeline`, `…_async`, `compute_pipeline_get_bind_group_layout` | `Device::create_compute_pipeline`, `ComputePipeline::get_bind_group_layout` | Same. Async creation runs the sync call on a worker. |
| `device_create_render_pipeline`, `…_async` | `Device::create_render_pipeline` | Same. Stencil state works on Metal since engine #465. |
| `render_pipeline_get_bind_group_layout` | `RenderPipeline::get_bind_group_layout` | Same (engine #464). A group the shader leaves out is an empty layout; an index past the limit is a validation error. |
| `device_create_command_encoder`, `command_encoder_finish` | `Device::create_command_encoder`, `CommandEncoder::finish` | Same. |
| `command_encoder_begin_compute_pass`, `compute_pass_set_pipeline`, `…_set_bind_group`, `…_set_bind_group_dyn`, `…_dispatch_workgroups`, `…_end` | `CommandEncoder::begin_compute_pass` + `ComputePass::forget_lifetime`, the pass's calls | The calls are the same. `forget_lifetime` is bgpu's owned pass (`into_compute_pass`, engine #476, #481): the pass owns the encoder until `end` gives it back. |
| `command_encoder_begin_render_pass`, `render_pass_end` | `CommandEncoder::begin_render_pass(&RenderPassDescriptor)` + `forget_lifetime` | **bgpu's own shape:** `begin_render(&RenderTargets)` with `ColorTarget` / `DepthTarget`. An owned pass (`into_render_pass`) as for compute. `resolveTarget` maps to `ColorTarget::with_resolve_target` (engine #462). `stencilLoadOp` / `stencilStoreOp` map to `DepthTarget::with_stencil` (engine #465). `depthReadOnly` / `stencilReadOnly` map to `read_only_depth` / `read_only_stencil` (engine #471). `occlusionQuerySet` maps to `begin_render_occluded` (engine #467). |
| `render_pass_set_pipeline`, `…_set_bind_group`, `…_set_bind_group_dyn`, `…_set_vertex_buffer`, `…_set_index_buffer`, `…_draw`, `…_draw_indexed`, `…_set_viewport`, `…_set_scissor_rect` | `RenderPass::*` | Same. |
| `render_pass_set_blend_constant` | `RenderPass::set_blend_constant` | Same (engine #469). The `constant` blend factors work on Metal since engine #470. |
| `render_pass_set_stencil_reference` | `RenderPass::set_stencil_reference` | Same (engine #465). |
| `render_pass_begin_occlusion_query`, `…_end_occlusion_query` | `RenderPass::{begin,end}_occlusion_query` | Same (engine #467). Metal and D3D12 give 0 or non-zero, Vulkan a count. |
| `device_create_query_set`, `query_set_destroy`, `command_encoder_resolve_query_set` | `Device::create_query_set`, `CommandEncoder::resolve_query_set` | Same, occlusion included since engine #467. |
| `command_encoder_copy_buffer_to_buffer`, `…_copy_buffer_to_texture`, `…_copy_texture_to_buffer`, `…_copy_texture_to_texture`, `queue_write_texture` | `CommandEncoder::copy_*`, `Queue::write_texture` | Same (`TexelCopyTextureInfo`, `TexelCopyBufferInfo`, `TexelCopyBufferLayout`: renamed). |
| `queue_submit`, `queue_write_buffer`, `queue_on_submitted_work_done`, `device_poll` | `Queue::submit`, `Queue::write_buffer`, `Queue::on_submitted_work_done`, `Device::poll` | Same (`PollType`: renamed). |
| `device_push_error_scope`, `device_pop_error_scope` | `Device::push_error_scope`, `Device::pop_error_scope` | **Different model:** `push_error_scope` returns a guard popped by value, the guard's type (`ErrorScope`) is not exported, and scopes are per thread. The binding keeps each guard as the closure that pops it (gap 2). |
| `request_surface`, `surface_from_native_view` | `Instance::create_surface_unsafe` | Same (`raw_display_handle` is an `Option`: renamed). |
| `surface_get_view_ptr`, `surface_get_preferred_format` | `Surface::get_capabilities` | Same. bgpu lists `bgra8unorm` before `bgra8unorm-srgb`, so the preferred format is now `bgra8unorm`, as browsers report on macOS. |
| `surface_configure`, `surface_get_current_texture`, `surface_present`, `surface_unconfigure`, `surface_drop` | `Surface::configure`, `Surface::get_current_texture`, `SurfaceTexture::present` | Same (`CurrentSurfaceTexture`: renamed). bgpu answers `Occluded` while the view is not on screen; the binding returns `0`, the retry contract the examples already handle. |

## The gaps, for bgpu

Numbered as RFC 0004 section 6 orders them. None of these is patched in the engine from here.

1. **Buffer mapping.** `mapped_at_creation` asserts on Metal; `map_async` waits for all submitted work and
   ignores the mode; no write mapping; `unmap` does nothing. (RFC 6.1)
2. **Errors and device loss.** An error no scope catches is a `panic!` ("gpu: …"), and Metal has no
   `on_uncaptured_error`. Scopes are thread-local, so errors on a worker thread (the async pipeline calls) are
   never caught by the program's scopes. `ErrorScope` is not exported by name. Only errors of creating objects
   are reported, not of recording. No device-lost signal. (RFC 6.2)
3. **`RenderPipeline::get_bind_group_layout`.** (RFC 6.3) *Closed by engine #464.*
4. **Occlusion queries:** the query type on Metal, and `begin/end_occlusion_query` plus the pass's query set.
   *Closed by engine #467.*
   (RFC 6.7, 8)
5. **`set_blend_constant`.** (RFC 6.7, 8) *Closed by engine #469 and #470.*
6. **Stencil on Metal:** pipelines with stencil state, stencil load/store in `DepthTarget`,
   `set_stencil_reference`. (RFC 6.7, 8) *Closed by engine #465.*
7. **`destroy()` on buffers and textures.** (RFC 6.7)
8. **Not in the RFC's list:**
   - **MSAA resolve targets.** `ColorTarget` has no `resolve_target`, so a multisampled pass cannot resolve.
     *Closed by engine #462.*
   - **Owned passes.** `RenderPass<'encoder>` and `ComputePass<'encoder>` borrow the encoder and have no
     `forget_lifetime` (wgpu ≥ 23). A binding that hands passes to a garbage-collected language must hold them
     apart from the encoder. *Closed by engine #476 and #481 (owned passes).*
   - **Read-only depth/stencil attachments** in `DepthTarget`. *Closed by engine #471.*
   - **`assert!` for misuse.** Out-of-range slices, reading a buffer without `MAP_READ`, a bind-group index
     past the layout, occlusion query sets: each panics. A WebGPU program needs these as errors.

## What the binding does meanwhile

- **Uncaptured errors** go to a handler on each device that reports them on the console, as a browser does.
- **Async pipelines** create the pipeline inside scopes of their own: a validation or internal error rejects the
  promise (a `GPUPipelineError`, as the spec says) and does not reach the program's scopes.
- **Panics.** Every call that reaches bgpu runs inside `guarded`: a panic is caught at the FFI boundary (its
  message is printed), and a creating call returns `0`, the invalid handle. Without it, a panic unwinding out of
  an `extern "C"` function aborts the process.
- **Passes** own the encoder while open (bgpu's owned passes); `end` gives it back. A call on the encoder in
  between is WebGPU's "encoder is locked" validation error (`Device::report_validation_error`, engine #481), and
  the encoder is invalid from then on: its `finish` fails.
