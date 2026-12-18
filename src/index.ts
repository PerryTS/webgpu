/**
 * @perryts/webgpu — native WebGPU bindings for the Perry
 * TypeScript-to-native compiler. Spec-faithful surface backed by
 * `wgpu`: shaders + pipelines authored against the browser API run
 * unmodified under perry.
 *
 * # Surface coverage
 *
 * - **Adapter / Device / Queue**: requestAdapter, adapterRequestDevice,
 *   adapterGetFeatures / adapterGetLimits / deviceGetFeatures /
 *   deviceGetLimits,
 *   adapterDrop, deviceDestroy, devicePoll
 * - **Buffer**: deviceCreateBuffer, bufferDestroy, bufferMapAsync,
 *   bufferGetMappedRange, bufferUnmap
 * - **Shader**: deviceCreateShaderModule (WGSL only)
 * - **Bindings**: deviceCreateBindGroupLayout / Pipeline /BindGroup
 *   (with buffer / sampler / textureView resources, dynamic offsets)
 * - **Pipelines**: compute + render, sync + async, getBindGroupLayout
 * - **Textures**: deviceCreateTexture / textureCreateView / destroy /
 *   deviceCreateSampler — full TextureFormat / TextureViewDimension /
 *   TextureAspect / FilterMode / AddressMode / CompareFunction surface
 * - **Render pass**: full method tower (set-pipeline / set-bind-group
 *   with dynamic offsets / set-vertex-buffer / set-index-buffer / draw
 *   / drawIndexed / set-viewport / set-scissor-rect / set-blend-constant
 *   / set-stencil-reference / occlusion-query begin/end / end)
 * - **Compute pass**: set-pipeline / set-bind-group with dynamic
 *   offsets / dispatch-workgroups / end
 * - **Command encoder**: begin-compute-pass / begin-render-pass /
 *   copy-buffer-to-buffer / copy-buffer-to-texture /
 *   copy-texture-to-buffer / copy-texture-to-texture /
 *   resolve-query-set / finish
 * - **Queue**: submit / writeBuffer / writeTexture /
 *   onSubmittedWorkDone
 * - **QuerySet**: occlusion + timestamp
 * - **Error scopes**: pushErrorScope / popErrorScope
 * - **Surface (on-screen)**: requestSurface / surfaceFromNativeView /
 *   surfaceGetViewPtr / surfaceGetPreferredFormat / surfaceConfigure /
 *   surfaceGetCurrentTexture / surfacePresent / surfaceUnconfigure /
 *   surfaceDrop — swapchain into a perry-ui window
 *
 * # Why a flat functional surface
 *
 * The browser's WebGPU API is class-based (`GPUDevice.createBuffer`,
 * `GPUBuffer.mapAsync`, …). Perry's native-library FFI manifest only
 * supports flat `extern "C"` calls (numbers / strings / handles), so
 * the binding exposes a functional shape: receiver-then-args, with
 * the receiver type encoded in the function name to keep them
 * collision-free in the flat namespace. Same convention as
 * `@perryts/iroh`'s `streamWrite` / `connClose` / `endpointConnections`.
 *
 * Concretely:
 *
 * ```ts
 * // Browser:
 * const buf = device.createBuffer({ size: 1024, usage });
 * await buf.mapAsync(GPUMapMode.READ);
 * // Perry:
 * const buf = deviceCreateBuffer(device, { size: 1024, usage });
 * await bufferMapAsync(buf, GPUMapMode.READ);
 * ```
 *
 * Class wrappers that restore literal spec parity will land once
 * Perry's compiler grows codegen support for class-method dispatch
 * on registered handles (the "property/method tower used for Web
 * Fetch handles" called out in the spec issue).
 *
 * # Why descriptors are typed objects (and become JSON on the seam)
 *
 * Most descriptor objects (`GPUBindGroupLayoutDescriptor`,
 * `GPURenderPipelineDescriptor`, `GPURenderPassDescriptor`, …) are
 * deeply nested. Rather than exploding each into a wide function-arg
 * list, the TS surface accepts the typed descriptor object and the
 * binding hands it across as `JSON.stringify(...)`. The Rust side
 * deserialises with `serde_json`. This keeps the FFI surface small
 * without sacrificing the spec's exact descriptor shape on the TS
 * side — IDE autocomplete still works.
 *
 * # Native only
 *
 * Every export is an ambient declaration with no body. Perry routes each
 * call to the `js_webgpu_*` symbol its name derives from (`requestAdapter`
 * → `js_webgpu_request_adapter`), as declared in `package.json`'s
 * `perry.nativeLibrary.functions` manifest. A body would take precedence
 * over that routing (perry #6715), so there is none, and the package does
 * not run outside a native perry build.
 */

// ═══════════════════════════════════════════════════════════════════
// Branded handle types
// ═══════════════════════════════════════════════════════════════════

/**
 * Opaque handle types — these are NaN-boxed integers under the hood,
 * but the brand prevents you from passing a `GPUDevice` where a
 * `GPUBuffer` is expected. Treat them as black-box values; never
 * inspect or arithmetic on them.
 */
export type GPUAdapter = number & { readonly __webgpuAdapter: unique symbol };
export type GPUDevice = number & { readonly __webgpuDevice: unique symbol };
export type GPUQueue = number & { readonly __webgpuQueue: unique symbol };
export type GPUBuffer = number & { readonly __webgpuBuffer: unique symbol };
export type GPUShaderModule = number & { readonly __webgpuShaderModule: unique symbol };
export type GPUBindGroupLayout = number & { readonly __webgpuBindGroupLayout: unique symbol };
export type GPUPipelineLayout = number & { readonly __webgpuPipelineLayout: unique symbol };
export type GPUBindGroup = number & { readonly __webgpuBindGroup: unique symbol };
export type GPUComputePipeline = number & { readonly __webgpuComputePipeline: unique symbol };
export type GPURenderPipeline = number & { readonly __webgpuRenderPipeline: unique symbol };
export type GPUCommandEncoder = number & { readonly __webgpuCommandEncoder: unique symbol };
export type GPUComputePassEncoder = number & { readonly __webgpuComputePassEncoder: unique symbol };
export type GPURenderPassEncoder = number & { readonly __webgpuRenderPassEncoder: unique symbol };
export type GPUCommandBuffer = number & { readonly __webgpuCommandBuffer: unique symbol };
export type GPUTexture = number & { readonly __webgpuTexture: unique symbol };
export type GPUTextureView = number & { readonly __webgpuTextureView: unique symbol };
export type GPUSampler = number & { readonly __webgpuSampler: unique symbol };
export type GPUQuerySet = number & { readonly __webgpuQuerySet: unique symbol };
/**
 * An on-screen swapchain surface. Stands in for the spec's
 * `GPUCanvasContext` (there's no `<canvas>` element natively) — created
 * with {@link requestSurface}, mounted into a perry-ui window via
 * {@link surfaceGetViewPtr} + `embedNativeView`, then driven with
 * {@link surfaceConfigure} / {@link surfaceGetCurrentTexture} /
 * {@link surfacePresent}.
 */
export type GPUSurface = number & { readonly __webgpuSurface: unique symbol };

// ═══════════════════════════════════════════════════════════════════
// Spec enum constants — runtime values, mirror the W3C spec exactly
// ═══════════════════════════════════════════════════════════════════

/** `GPUBufferUsage` flag values — OR them into `GPUBufferDescriptor.usage`. */
export const GPUBufferUsage = {
  MAP_READ: 0x0001,
  MAP_WRITE: 0x0002,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
  INDIRECT: 0x0100,
  QUERY_RESOLVE: 0x0200,
} as const;

/** `GPUTextureUsage` flag values — OR them into `GPUTextureDescriptor.usage`. */
export const GPUTextureUsage = {
  COPY_SRC: 0x01,
  COPY_DST: 0x02,
  TEXTURE_BINDING: 0x04,
  STORAGE_BINDING: 0x08,
  RENDER_ATTACHMENT: 0x10,
} as const;

/** `GPUShaderStage` flags for `GPUBindGroupLayoutEntry.visibility`. */
export const GPUShaderStage = {
  VERTEX: 0x1,
  FRAGMENT: 0x2,
  COMPUTE: 0x4,
} as const;

/** `GPUMapMode` flags for `bufferMapAsync`. */
export const GPUMapMode = {
  READ: 0x1,
  WRITE: 0x2,
} as const;

/** `GPUColorWrite` flags for `GPUColorTargetState.writeMask`. */
export const GPUColorWrite = {
  RED: 0x1,
  GREEN: 0x2,
  BLUE: 0x4,
  ALPHA: 0x8,
  ALL: 0xF,
} as const;

// ═══════════════════════════════════════════════════════════════════
// Spec string-enum types
// ═══════════════════════════════════════════════════════════════════

export type GPUBufferBindingType = "uniform" | "storage" | "read-only-storage";
export type GPUSamplerBindingType = "filtering" | "non-filtering" | "comparison";
export type GPUTextureSampleType =
  | "float"
  | "unfilterable-float"
  | "depth"
  | "sint"
  | "uint";
export type GPUStorageTextureAccess = "write-only" | "read-only" | "read-write";
export type GPUTextureViewDimension = "1d" | "2d" | "2d-array" | "cube" | "cube-array" | "3d";
export type GPUTextureDimension = "1d" | "2d" | "3d";
export type GPUTextureAspect = "all" | "stencil-only" | "depth-only";
export type GPUErrorFilter = "validation" | "out-of-memory" | "internal";
export type GPUAddressMode = "clamp-to-edge" | "repeat" | "mirror-repeat";
export type GPUFilterMode = "nearest" | "linear";
export type GPUCompareFunction =
  | "never"
  | "less"
  | "equal"
  | "less-equal"
  | "greater"
  | "not-equal"
  | "greater-equal"
  | "always";
export type GPUStencilOperation =
  | "keep"
  | "zero"
  | "replace"
  | "invert"
  | "increment-clamp"
  | "decrement-clamp"
  | "increment-wrap"
  | "decrement-wrap";
export type GPUPrimitiveTopology =
  | "point-list"
  | "line-list"
  | "line-strip"
  | "triangle-list"
  | "triangle-strip";
export type GPUFrontFace = "ccw" | "cw";
export type GPUCullMode = "none" | "front" | "back";
export type GPUIndexFormat = "uint16" | "uint32";
export type GPUVertexStepMode = "vertex" | "instance";
export type GPUVertexFormat =
  | "uint8x2" | "uint8x4" | "sint8x2" | "sint8x4"
  | "unorm8x2" | "unorm8x4" | "snorm8x2" | "snorm8x4"
  | "uint16x2" | "uint16x4" | "sint16x2" | "sint16x4"
  | "unorm16x2" | "unorm16x4" | "snorm16x2" | "snorm16x4"
  | "float16x2" | "float16x4"
  | "float32" | "float32x2" | "float32x3" | "float32x4"
  | "uint32" | "uint32x2" | "uint32x3" | "uint32x4"
  | "sint32" | "sint32x2" | "sint32x3" | "sint32x4";
export type GPULoadOp = "load" | "clear";
export type GPUStoreOp = "store" | "discard";
export type GPUBlendFactor =
  | "zero" | "one"
  | "src" | "one-minus-src" | "src-alpha" | "one-minus-src-alpha"
  | "dst" | "one-minus-dst" | "dst-alpha" | "one-minus-dst-alpha"
  | "src-alpha-saturated"
  | "constant" | "one-minus-constant";
export type GPUBlendOperation = "add" | "subtract" | "reverse-subtract" | "min" | "max";
export type GPUQueryType = "occlusion" | "timestamp";

/**
 * Subset of the spec's `GPUTextureFormat` that the binding maps
 * natively. Anything else falls back to `rgba8unorm` on the Rust
 * side (with a v0.3 plan to surface unknown formats as a hard error
 * via the device error scope).
 */
export type GPUTextureFormat =
  | "r8unorm" | "r8snorm" | "r8uint" | "r8sint"
  | "r16uint" | "r16sint" | "r16float"
  | "rg8unorm" | "rg8snorm" | "rg8uint" | "rg8sint"
  | "r32uint" | "r32sint" | "r32float"
  | "rg16uint" | "rg16sint" | "rg16float"
  | "rgba8unorm" | "rgba8unorm-srgb" | "rgba8snorm" | "rgba8uint" | "rgba8sint"
  | "bgra8unorm" | "bgra8unorm-srgb"
  | "rgb10a2unorm"
  | "rg32uint" | "rg32sint" | "rg32float"
  | "rgba16uint" | "rgba16sint" | "rgba16float"
  | "rgba32uint" | "rgba32sint" | "rgba32float"
  | "depth16unorm" | "depth24plus" | "depth24plus-stencil8" | "depth32float";

// ═══════════════════════════════════════════════════════════════════
// Spec descriptor types
// ═══════════════════════════════════════════════════════════════════

export interface GPUBufferDescriptor {
  label?: string;
  size: number;
  usage: number;
  mappedAtCreation?: boolean;
}

export interface GPUBufferBindingLayout {
  type?: GPUBufferBindingType;
  hasDynamicOffset?: boolean;
  minBindingSize?: number;
}

export interface GPUSamplerBindingLayout {
  type?: GPUSamplerBindingType;
}

export interface GPUTextureBindingLayout {
  sampleType?: GPUTextureSampleType;
  viewDimension?: GPUTextureViewDimension;
  multisampled?: boolean;
}

export interface GPUStorageTextureBindingLayout {
  access?: GPUStorageTextureAccess;
  format: GPUTextureFormat;
  viewDimension?: GPUTextureViewDimension;
}

export interface GPUBindGroupLayoutEntry {
  binding: number;
  visibility: number;
  buffer?: GPUBufferBindingLayout;
  sampler?: GPUSamplerBindingLayout;
  texture?: GPUTextureBindingLayout;
  storageTexture?: GPUStorageTextureBindingLayout;
}

export interface GPUBindGroupLayoutDescriptor {
  label?: string;
  entries: GPUBindGroupLayoutEntry[];
}

export interface GPUPipelineLayoutDescriptor {
  label?: string;
  bindGroupLayouts: GPUBindGroupLayout[];
}

/**
 * `GPUBindGroupEntry.resource` shapes — see the
 * [spec][gpu-binding-resource]. The wire format wraps the bare
 * sampler / textureView number in a single-key object so the parser
 * can disambiguate them from a buffer binding (which is also an
 * object). External textures are deferred until the canvas
 * integration crate exposes them.
 *
 * [gpu-binding-resource]: https://www.w3.org/TR/webgpu/#typedefdef-gpubindingresource
 */
export type GPUBindGroupResource =
  | GPUBufferBinding
  | GPUSampler
  | GPUTextureView
  | GPUBuffer
  | { sampler: GPUSampler }
  | { textureView: GPUTextureView };

export interface GPUBufferBinding {
  buffer: GPUBuffer;
  offset?: number;
  /** `0` means "to the end of the buffer", matching the spec's `undefined` sentinel. */
  size?: number;
}

export interface GPUBindGroupEntry {
  binding: number;
  resource: GPUBindGroupResource;
}

export interface GPUBindGroupDescriptor {
  label?: string;
  layout: GPUBindGroupLayout;
  entries: GPUBindGroupEntry[];
}

export interface GPUProgrammableStage {
  module: GPUShaderModule;
  entryPoint?: string;
  /** Values for the shader's `override`s, by name or by `@id` as a string. */
  constants?: Record<string, number | boolean>;
}

export interface GPUComputePipelineDescriptor {
  label?: string;
  /** `"auto"` per the spec, or an explicit `GPUPipelineLayout`. */
  layout: "auto" | GPUPipelineLayout;
  compute: GPUProgrammableStage;
}

// ─── Render pipeline ──────────────────────────────────────────────

export interface GPUVertexAttribute {
  format: GPUVertexFormat;
  offset: number;
  shaderLocation: number;
}

export interface GPUVertexBufferLayout {
  arrayStride: number;
  stepMode?: GPUVertexStepMode;
  attributes: GPUVertexAttribute[];
}

export interface GPUVertexState extends GPUProgrammableStage {
  buffers?: GPUVertexBufferLayout[];
}

export interface GPUPrimitiveState {
  topology?: GPUPrimitiveTopology;
  stripIndexFormat?: GPUIndexFormat;
  frontFace?: GPUFrontFace;
  cullMode?: GPUCullMode;
}

export interface GPUStencilFaceState {
  compare?: GPUCompareFunction;
  failOp?: GPUStencilOperation;
  depthFailOp?: GPUStencilOperation;
  passOp?: GPUStencilOperation;
}

export interface GPUDepthStencilState {
  format: GPUTextureFormat;
  depthWriteEnabled?: boolean;
  depthCompare?: GPUCompareFunction;
  stencilFront?: GPUStencilFaceState;
  stencilBack?: GPUStencilFaceState;
  stencilReadMask?: number;
  stencilWriteMask?: number;
  depthBias?: number;
  depthBiasSlopeScale?: number;
  depthBiasClamp?: number;
}

export interface GPUMultisampleState {
  count?: number;
  mask?: number;
  alphaToCoverageEnabled?: boolean;
}

export interface GPUBlendComponent {
  srcFactor?: GPUBlendFactor;
  dstFactor?: GPUBlendFactor;
  operation?: GPUBlendOperation;
}

export interface GPUBlendState {
  color: GPUBlendComponent;
  alpha: GPUBlendComponent;
}

export interface GPUColorTargetState {
  format: GPUTextureFormat;
  blend?: GPUBlendState;
  /** Bitmask of `GPUColorWrite.*`. Defaults to `ALL` (0xF) per spec. */
  writeMask?: number;
}

export interface GPUFragmentState extends GPUProgrammableStage {
  targets: (GPUColorTargetState | null)[];
}

export interface GPURenderPipelineDescriptor {
  label?: string;
  layout: "auto" | GPUPipelineLayout;
  vertex: GPUVertexState;
  primitive?: GPUPrimitiveState;
  depthStencil?: GPUDepthStencilState;
  multisample?: GPUMultisampleState;
  fragment?: GPUFragmentState;
}

// ─── Texture / sampler ────────────────────────────────────────────

export interface GPUExtent3D {
  width: number;
  height?: number;
  depthOrArrayLayers?: number;
}

export interface GPUOrigin3D {
  x?: number;
  y?: number;
  z?: number;
}

export interface GPUTextureDescriptor {
  label?: string;
  size: GPUExtent3D;
  mipLevelCount?: number;
  sampleCount?: number;
  dimension?: GPUTextureDimension;
  format: GPUTextureFormat;
  /** Bitmask of `GPUTextureUsage.*`. */
  usage: number;
  viewFormats?: GPUTextureFormat[];
}

export interface GPUTextureViewDescriptor {
  label?: string;
  format?: GPUTextureFormat;
  dimension?: GPUTextureViewDimension;
  aspect?: GPUTextureAspect;
  baseMipLevel?: number;
  /** `0` means "all remaining levels" (the spec's `undefined` sentinel). */
  mipLevelCount?: number;
  baseArrayLayer?: number;
  /** `0` means "all remaining layers". */
  arrayLayerCount?: number;
}

export interface GPUSamplerDescriptor {
  label?: string;
  addressModeU?: GPUAddressMode;
  addressModeV?: GPUAddressMode;
  addressModeW?: GPUAddressMode;
  magFilter?: GPUFilterMode;
  minFilter?: GPUFilterMode;
  mipmapFilter?: GPUFilterMode;
  lodMinClamp?: number;
  lodMaxClamp?: number;
  compare?: GPUCompareFunction;
  maxAnisotropy?: number;
}

// ─── Render pass ──────────────────────────────────────────────────

export interface GPUColor {
  r: number;
  g: number;
  b: number;
  a: number;
}

export interface GPURenderPassColorAttachment {
  view: GPUTextureView;
  /** The slice of a `"3d"` view to draw into: required for one, refused for any other view. */
  depthSlice?: number;
  resolveTarget?: GPUTextureView;
  loadOp?: GPULoadOp;
  storeOp?: GPUStoreOp;
  clearValue?: GPUColor;
}

export interface GPURenderPassDepthStencilAttachment {
  view: GPUTextureView;
  depthClearValue?: number;
  depthLoadOp?: GPULoadOp;
  depthStoreOp?: GPUStoreOp;
  depthReadOnly?: boolean;
  stencilClearValue?: number;
  stencilLoadOp?: GPULoadOp;
  stencilStoreOp?: GPUStoreOp;
  stencilReadOnly?: boolean;
}

export interface GPURenderPassDescriptor {
  label?: string;
  colorAttachments: (GPURenderPassColorAttachment | null)[];
  depthStencilAttachment?: GPURenderPassDepthStencilAttachment;
  occlusionQuerySet?: GPUQuerySet;
  timestampWrites?: GPUPassTimestampWrites;
}

// ─── Query set ────────────────────────────────────────────────────

export interface GPUQuerySetDescriptor {
  label?: string;
  type: GPUQueryType;
  count: number;
}

// ─── Queue.writeTexture + texture copy ops ────────────────────────

export interface GPUImageCopyTexture {
  texture: GPUTexture;
  mipLevel?: number;
  origin?: GPUOrigin3D;
  aspect?: GPUTextureAspect;
}

export interface GPUImageDataLayout {
  offset?: number;
  bytesPerRow?: number;
  rowsPerImage?: number;
}

export interface GPUImageCopyBuffer extends GPUImageDataLayout {
  buffer: GPUBuffer;
}

// ═══════════════════════════════════════════════════════════════════
// Public functional API
//
// Function names are mechanical mappings of the underlying
// `js_webgpu_*` symbol with the prefix stripped:
// `js_webgpu_device_create_buffer` ↔ `deviceCreateBuffer`. Same
// pattern as `@perryts/iroh`'s `streamWrite` / `connClose`.
//
// Bodiless declarations: Perry routes each call to the FFI symbol
// declared in `package.json`'s `perry.nativeLibrary.functions` manifest.
// ═══════════════════════════════════════════════════════════════════

// ─── Adapter / Device / Queue ──────────────────────────────────────

/**
 * Equivalent to the spec's `navigator.gpu.requestAdapter()` — high-perf,
 * fallback allowed. Rejects rather than resolving to `null` if no adapter
 * is available.
 *
 * `compatibleSurface` is a native spec-extra: pass the surface you intend
 * to render to so the adapter is picked compatible with it. On **d3d12 /
 * vulkan** this is required — otherwise `surfaceConfigure` later fails
 * with a "no queue family supports presentation" error. Metal ignores it.
 * The idiomatic native order is therefore surface-first:
 *
 * ```ts
 * const surface = surfaceFromNativeView(viewGetNativeHandle(view));
 * const adapter = await requestAdapter(surface);
 * const { device, queue } = await adapterRequestDevice(adapter);
 * surfaceConfigure(surface, { device, format, width, height });
 * ```
 *
 * Omitting it (`requestAdapter()`) keeps the surfaceless behaviour, which
 * is fine on Metal but not on d3d12/vulkan.
 */
export declare function requestAdapter(compatibleSurface?: GPUSurface | undefined): Promise<GPUAdapter>;

/**
 * Equivalent to the spec's `adapter.requestDevice()`. Resolves with
 * `{ device, queue }` so the queue is available without a second
 * round-trip — browsers expose `device.queue` synchronously after
 * `requestDevice` resolves.
 */
export declare function adapterRequestDevice(
  adapter: GPUAdapter,
  descriptor?: GPUDeviceDescriptor
): Promise<{ device: GPUDevice; queue: GPUQueue }>;

/**
 * `requestAdapter` without the promise, for a program that needs the GPU
 * while its modules load (a top-level `await` holds back only the modules
 * that import the awaiting one; a page's own scripts, which don't, would
 * run before the device is there). Returns JSON: `{"adapter": handle}`, or
 * `{"error": message}` where the promise would reject.
 */
export declare function requestAdapterJson(compatibleSurface?: GPUSurface | undefined): string;

/**
 * `adapterRequestDevice` without the promise (see `requestAdapterJson`).
 * Returns JSON: `{"device": handle, "queue": handle}`, or `{"error":
 * message}` where the promise would reject.
 */
export declare function adapterRequestDeviceJson(adapter: GPUAdapter, descriptor?: GPUDeviceDescriptor): string;

/**
 * The spec's `GPUDeviceDescriptor`, as far as the binding reads it. A
 * required feature the adapter does not have, or a name that is no
 * feature, rejects the request with a TypeError, as the spec says.
 */
export interface GPUDeviceDescriptor {
  label?: string;
  requiredFeatures?: GPUFeatureName[];
  /**
   * The spec's `requiredLimits`, by the spec's names. A limit left out is
   * WebGPU's default (not the adapter's value); one asked for beyond the
   * adapter's, or a name that is no limit, rejects with an OperationError.
   */
  requiredLimits?: Partial<GPUSupportedLimits>;
}

/** What {@link surfaceGetViewSize} returns, once parsed. */
export interface GPUSurfaceViewSize {
  /** Device pixels; 0 until the toolkit has laid the view out. */
  width: number;
  height: number;
  /** Device pixels per layout point (2 on most Macs' own displays); `null` on Android. */
  scale: number | null;
}

/** The spec's `GPUSupportedLimits`. */
export interface GPUSupportedLimits {
  maxTextureDimension1D: number;
  maxTextureDimension2D: number;
  maxTextureDimension3D: number;
  maxTextureArrayLayers: number;
  maxBindGroups: number;
  maxBindingsPerBindGroup: number;
  maxDynamicUniformBuffersPerPipelineLayout: number;
  maxDynamicStorageBuffersPerPipelineLayout: number;
  maxSampledTexturesPerShaderStage: number;
  maxSamplersPerShaderStage: number;
  maxStorageBuffersPerShaderStage: number;
  maxStorageTexturesPerShaderStage: number;
  maxUniformBuffersPerShaderStage: number;
  maxUniformBufferBindingSize: number;
  maxStorageBufferBindingSize: number;
  minUniformBufferOffsetAlignment: number;
  minStorageBufferOffsetAlignment: number;
  maxVertexBuffers: number;
  maxBufferSize: number;
  maxVertexAttributes: number;
  maxVertexBufferArrayStride: number;
  maxInterStageShaderVariables: number;
  maxColorAttachments: number;
  maxColorAttachmentBytesPerSample: number;
  maxComputeWorkgroupStorageSize: number;
  maxComputeInvocationsPerWorkgroup: number;
  maxComputeWorkgroupSizeX: number;
  maxComputeWorkgroupSizeY: number;
  maxComputeWorkgroupSizeZ: number;
  maxComputeWorkgroupsPerDimension: number;
}

/**
 * `adapter.features`, as JSON: `JSON.parse` gives the array of feature
 * names the adapter has, `"core-features-and-limits"` always among them.
 */
export declare function adapterGetFeatures(adapter: GPUAdapter): string;

/**
 * `adapter.limits`, as JSON: `JSON.parse` gives a `GPUSupportedLimits`,
 * the best a device of this adapter can be asked for.
 */
export declare function adapterGetLimits(adapter: GPUAdapter): string;

/** `device.features`, as JSON: the features the device was asked for. */
export declare function deviceGetFeatures(device: GPUDevice): string;

/**
 * `device.limits`, as JSON: the limits the device enforces, which are
 * WebGPU's defaults unless `requiredLimits` raised them.
 */
export declare function deviceGetLimits(device: GPUDevice): string;

export type GPUFeatureName =
  | "depth-clip-control"
  | "depth32float-stencil8"
  | "texture-compression-bc"
  | "texture-compression-etc2"
  | "texture-compression-astc"
  | "timestamp-query"
  | "indirect-first-instance"
  | "shader-f16"
  | "rg11b10ufloat-renderable"
  | "bgra8unorm-storage"
  | "float32-filterable"
  | "dual-source-blending"
  | "core-features-and-limits";

/** Free the adapter handle. Idempotent. */
export declare function adapterDrop(adapter: GPUAdapter): void;

/**
 * `device.destroy()` — waits for submitted work, then loses the device
 * (`deviceLost` settles with reason `"destroyed"`). Later work on it does
 * nothing, without errors, as the spec says. Idempotent. The handle itself
 * is never freed (perry has no collector hook to tell when the last use is
 * gone), so a program should not create and destroy devices in a loop.
 */
export declare function deviceDestroy(device: GPUDevice): void;

/**
 * `device.lost` — settles once the device is lost, with a JSON string
 * `{"reason": "destroyed" | "unknown", "message": string}`.
 */
export declare function deviceLost(device: GPUDevice): Promise<string>;

/**
 * Drive the device's poll loop forward — necessary between
 * `bufferMapAsync` and the ensuing `bufferGetMappedRange` /
 * `bufferUnmap` cycle. Spec-extra; the browser version of this code
 * wouldn't call `poll`.
 */
export declare function devicePoll(device: GPUDevice): void;

// ─── Buffer ────────────────────────────────────────────────────────

/** `device.createBuffer(descriptor)` — synchronous. */
export declare function deviceCreateBuffer(
  device: GPUDevice,
  descriptor: GPUBufferDescriptor
): GPUBuffer;

/** `buffer.destroy()` — release the GPU memory. Idempotent. */
export declare function bufferDestroy(buffer: GPUBuffer): void;

/**
 * `buffer.mapAsync(mode, offset?, size?)` — make the buffer's
 * contents accessible to the host.
 *
 * Resolves once the GPU is done with the buffer. The caller must
 * call `devicePoll(device)` between issuing the `bufferMapAsync` and
 * awaiting it (browsers do this implicitly via the event loop).
 *
 * @param mode   `GPUMapMode.READ` (`1`) or `GPUMapMode.WRITE` (`2`).
 * @param offset Defaults to `0`.
 * @param size   Defaults to `0`, meaning "to the end of the buffer".
 */
export declare function bufferMapAsync(
  buffer: GPUBuffer,
  mode: number,
  offset?: number,
  size?: number
): Promise<void>;

/**
 * `buffer.getMappedRange(offset?, size?)` — copies the mapped bytes
 * into a fresh `Uint8Array`. The browser returns an `ArrayBuffer`
 * aliasing the GPU's staging memory; the binding copies because
 * Perry-runtime buffers are independently GC-managed.
 */
export declare function bufferGetMappedRange(
  buffer: GPUBuffer,
  offset?: number,
  size?: number
): Uint8Array;

/** `buffer.unmap()` — release the host mapping. */
export declare function bufferUnmap(buffer: GPUBuffer): void;

// ─── Shader module ─────────────────────────────────────────────────

/**
 * Not in WebGPU: a WebGL 2 program's vertex and fragment shaders (GLSL ES
 * 3.00, as given to `shaderSource`) translated to WGSL, for a WebGL 2 layer
 * drawn with WebGPU. `JSON.parse` gives a {@link GLSLTranslation}, or
 * `{ error }` with the compiler's message.
 *
 * What the layer must know to use the result:
 * - Uniforms of both stages are in one read-only storage buffer at
 *   binding 0 of group 0, at the offsets listed (a `bool` is stored as an
 *   `i32`). Textures and samplers are at the bindings listed; an array of
 *   samplers is one texture per element.
 * - The vertex shader writes depth in WebGPU's 0..1 and Y upside down, so
 *   that render targets hold rows in WebGL's order: present the default
 *   framebuffer flipped, and swap the front face.
 * - With `points` 1 the vertex shader draws each point as a quad: draw 6
 *   vertices per point, with every attribute stepping per instance, and
 *   write the viewport's size in pixels (two `f32`) at `pointViewportOffset`
 *   in the uniform buffer. The program's own uniforms are at the same
 *   offsets with `points` 0 or 1.
 */
export declare function glslToWgsl(vertex: string, fragment: string, points: number): string;

/** What {@link glslToWgsl} returns, once parsed. */
export interface GLSLTranslation {
  vertex: string;
  fragment: string;
  /** Bytes of the uniform buffer, 0 when there are no uniforms. */
  uniformSize: number;
  /** With `points` 1: where the viewport's size in pixels goes. */
  pointViewportOffset?: number;
  uniforms: Array<{
    /** As `getActiveUniform` names it: `lights[0].color`, `weights[0]`. */
    name: string;
    type: string;
    offset: number;
    /** Elements: more than 1 for an array. */
    count: number;
    /** Bytes from one array element to the next. */
    stride: number;
    /** Bytes from one matrix column to the next. */
    columnStride: number;
  }>;
  /** A matrix takes one location per column, from `location` on. */
  attributes: Array<{ name: string; type: string; location: number }>;
  textures: Array<{ name: string; type: string; textureBinding: number; samplerBinding: number }>;
}

/**
 * `device.createShaderModule({ code })` — WGSL only (matches the
 * browser spec). `code` is the source string; label / sourceMap /
 * compilationHints are spec-optional and the binding ignores them.
 */
export declare function deviceCreateShaderModule(
  device: GPUDevice,
  code: string
): GPUShaderModule;

// ─── Bind groups + pipeline layouts ────────────────────────────────

export declare function deviceCreateBindGroupLayout(
  device: GPUDevice,
  descriptor: GPUBindGroupLayoutDescriptor
): GPUBindGroupLayout;

export declare function deviceCreatePipelineLayout(
  device: GPUDevice,
  descriptor: GPUPipelineLayoutDescriptor
): GPUPipelineLayout;

export declare function deviceCreateBindGroup(
  device: GPUDevice,
  descriptor: GPUBindGroupDescriptor
): GPUBindGroup;

// ─── Compute pipeline ──────────────────────────────────────────────

export declare function deviceCreateComputePipeline(
  device: GPUDevice,
  descriptor: GPUComputePipelineDescriptor
): GPUComputePipeline;

/**
 * `device.createComputePipelineAsync(descriptor)` — same shape as
 * the sync call, but the pipeline build runs off the JS thread.
 */
export declare function deviceCreateComputePipelineAsync(
  device: GPUDevice,
  descriptor: GPUComputePipelineDescriptor
): Promise<GPUComputePipeline>;

/**
 * `pipeline.getBindGroupLayout(index)` for compute pipelines —
 * useful when the pipeline was created with `layout: "auto"`.
 */
export declare function computePipelineGetBindGroupLayout(
  pipeline: GPUComputePipeline,
  index: number
): GPUBindGroupLayout;

// ─── Render pipeline ───────────────────────────────────────────────

export declare function deviceCreateRenderPipeline(
  device: GPUDevice,
  descriptor: GPURenderPipelineDescriptor
): GPURenderPipeline;

/**
 * `device.createRenderPipelineAsync(descriptor)` — same shape as the
 * sync call, but the pipeline build runs off the JS thread.
 */
export declare function deviceCreateRenderPipelineAsync(
  device: GPUDevice,
  descriptor: GPURenderPipelineDescriptor
): Promise<GPURenderPipeline>;

/** `pipeline.getBindGroupLayout(index)` for render pipelines. */
export declare function renderPipelineGetBindGroupLayout(
  pipeline: GPURenderPipeline,
  index: number
): GPUBindGroupLayout;

// ─── Texture / view / sampler ──────────────────────────────────────

export declare function deviceCreateTexture(
  device: GPUDevice,
  descriptor: GPUTextureDescriptor
): GPUTexture;

/**
 * `texture.createView(descriptor?)` — descriptor is optional; pass
 * `{}` (or omit) for a default view of the whole texture.
 */
export declare function textureCreateView(
  texture: GPUTexture,
  descriptor?: GPUTextureViewDescriptor
): GPUTextureView;

/** `texture.destroy()` — idempotent. */
export declare function textureDestroy(texture: GPUTexture): void;

/**
 * `device.createSampler(descriptor?)` — all fields are optional;
 * defaults match the spec (clamp-to-edge, nearest, no compare,
 * anisotropy 1).
 */
export declare function deviceCreateSampler(
  device: GPUDevice,
  descriptor?: GPUSamplerDescriptor
): GPUSampler;

// ─── QuerySet ──────────────────────────────────────────────────────

export declare function deviceCreateQuerySet(
  device: GPUDevice,
  descriptor: GPUQuerySetDescriptor
): GPUQuerySet;

/** `querySet.destroy()` — idempotent. */
export declare function querySetDestroy(querySet: GPUQuerySet): void;

// ─── Command encoder ───────────────────────────────────────────────

/** `device.createCommandEncoder()` — synchronous. */
export declare function deviceCreateCommandEncoder(device: GPUDevice): GPUCommandEncoder;

/** `encoder.beginComputePass(descriptor?)` — synchronous. */
export declare function commandEncoderBeginComputePass(
  encoder: GPUCommandEncoder,
  descriptor?: GPUComputePassDescriptor
): GPUComputePassEncoder;

/** The spec's `GPUComputePassDescriptor`, as far as the binding reads it. */
export interface GPUComputePassDescriptor {
  label?: string;
  timestampWrites?: GPUPassTimestampWrites;
}

/**
 * The spec's `GPURenderPassTimestampWrites` and
 * `GPUComputePassTimestampWrites`: the pass writes the time it began and
 * the time it ended, in nanoseconds, into a `"timestamp"` query set. Needs
 * a device asked for `"timestamp-query"`.
 */
export interface GPUPassTimestampWrites {
  querySet: GPUQuerySet;
  beginningOfPassWriteIndex?: number;
  endOfPassWriteIndex?: number;
}

/** `encoder.beginRenderPass(descriptor)` — synchronous. */
export declare function commandEncoderBeginRenderPass(
  encoder: GPUCommandEncoder,
  descriptor: GPURenderPassDescriptor
): GPURenderPassEncoder;

/**
 * `encoder.copyBufferToBuffer(src, srcOffset, dst, dstOffset, size)`.
 * `size` must be a multiple of 4 per the spec.
 */
export declare function commandEncoderCopyBufferToBuffer(
  encoder: GPUCommandEncoder,
  src: GPUBuffer,
  srcOffset: number,
  dst: GPUBuffer,
  dstOffset: number,
  size: number
): void;

/** `encoder.copyBufferToTexture(source, destination, copySize)`. */
export declare function commandEncoderCopyBufferToTexture(
  encoder: GPUCommandEncoder,
  descriptor: { source: GPUImageCopyBuffer; destination: GPUImageCopyTexture; size: GPUExtent3D }
): void;

/** `encoder.copyTextureToBuffer(source, destination, copySize)`. */
export declare function commandEncoderCopyTextureToBuffer(
  encoder: GPUCommandEncoder,
  descriptor: { source: GPUImageCopyTexture; destination: GPUImageCopyBuffer; size: GPUExtent3D }
): void;

/** `encoder.copyTextureToTexture(source, destination, copySize)`. */
export declare function commandEncoderCopyTextureToTexture(
  encoder: GPUCommandEncoder,
  descriptor: { source: GPUImageCopyTexture; destination: GPUImageCopyTexture; size: GPUExtent3D }
): void;

/**
 * `encoder.resolveQuerySet(querySet, firstQuery, queryCount, destination, destinationOffset)`.
 */
export declare function commandEncoderResolveQuerySet(
  encoder: GPUCommandEncoder,
  querySet: GPUQuerySet,
  firstQuery: number,
  queryCount: number,
  destination: GPUBuffer,
  destinationOffset: number
): void;

/** `encoder.finish()` — consumes the encoder. */
export declare function commandEncoderFinish(encoder: GPUCommandEncoder): GPUCommandBuffer;

// ─── Compute pass ──────────────────────────────────────────────────

/** `pass.setPipeline(pipeline)`. */
export declare function computePassSetPipeline(
  pass: GPUComputePassEncoder,
  pipeline: GPUComputePipeline
): void;

/** `pass.setBindGroup(index, bindGroup)`. */
export declare function computePassSetBindGroup(
  pass: GPUComputePassEncoder,
  index: number,
  bindGroup: GPUBindGroup
): void;

/**
 * `pass.setBindGroup(index, bindGroup, dynamicOffsets)` — variant
 * with the spec's optional `dynamicOffsets` array. Pass it as a
 * `number[]`; the binding JSON-encodes it to keep the FFI surface
 * tractable.
 */
export declare function computePassSetBindGroupDyn(
  pass: GPUComputePassEncoder,
  index: number,
  bindGroup: GPUBindGroup,
  dynamicOffsetsJson: string
): void;

/** `pass.dispatchWorkgroups(x, y?, z?)` — `y` and `z` default to `1`. */
export declare function computePassDispatchWorkgroups(
  pass: GPUComputePassEncoder,
  x: number,
  y?: number,
  z?: number
): void;

/**
 * `pass.dispatchWorkgroupsIndirect(indirectBuffer, indirectOffset)`. The
 * buffer (usage `INDIRECT`) holds three u32 at the offset: the workgroup
 * counts in x, y and z.
 */
export declare function computePassDispatchWorkgroupsIndirect(
  pass: GPUComputePassEncoder,
  indirectBuffer: GPUBuffer,
  indirectOffset: number
): void;

/** `pass.end()` — finalises the pass. */
export declare function computePassEnd(pass: GPUComputePassEncoder): void;

// ─── Render pass ───────────────────────────────────────────────────

/** `pass.setPipeline(pipeline)`. */
export declare function renderPassSetPipeline(
  pass: GPURenderPassEncoder,
  pipeline: GPURenderPipeline
): void;

/** `pass.setBindGroup(index, bindGroup)`. */
export declare function renderPassSetBindGroup(
  pass: GPURenderPassEncoder,
  index: number,
  bindGroup: GPUBindGroup
): void;

/** `pass.setBindGroup(index, bindGroup, dynamicOffsets)`. */
export declare function renderPassSetBindGroupDyn(
  pass: GPURenderPassEncoder,
  index: number,
  bindGroup: GPUBindGroup,
  dynamicOffsetsJson: string
): void;

/**
 * `pass.setVertexBuffer(slot, buffer, offset?, size?)`. `size: 0`
 * means "to the end of the buffer" (the spec's `undefined` sentinel).
 */
export declare function renderPassSetVertexBuffer(
  pass: GPURenderPassEncoder,
  slot: number,
  buffer: GPUBuffer,
  offset?: number,
  size?: number
): void;

/** `pass.setIndexBuffer(buffer, indexFormat, offset?, size?)`. */
export declare function renderPassSetIndexBuffer(
  pass: GPURenderPassEncoder,
  buffer: GPUBuffer,
  indexFormat: GPUIndexFormat,
  offset?: number,
  size?: number
): void;

/** `pass.draw(vertexCount, instanceCount?, firstVertex?, firstInstance?)`. */
export declare function renderPassDraw(
  pass: GPURenderPassEncoder,
  vertexCount: number,
  instanceCount?: number,
  firstVertex?: number,
  firstInstance?: number
): void;

/** `pass.drawIndexed(indexCount, instanceCount?, firstIndex?, baseVertex?, firstInstance?)`. */
export declare function renderPassDrawIndexed(
  pass: GPURenderPassEncoder,
  indexCount: number,
  instanceCount?: number,
  firstIndex?: number,
  baseVertex?: number,
  firstInstance?: number
): void;

/**
 * `pass.drawIndirect(indirectBuffer, indirectOffset)`. The buffer (usage
 * `INDIRECT`) holds four u32 at the offset: vertexCount, instanceCount,
 * firstVertex, firstInstance.
 */
export declare function renderPassDrawIndirect(
  pass: GPURenderPassEncoder,
  indirectBuffer: GPUBuffer,
  indirectOffset: number
): void;

/**
 * `pass.drawIndexedIndirect(indirectBuffer, indirectOffset)`. Five u32 at
 * the offset: indexCount, instanceCount, firstIndex, baseVertex (an i32),
 * firstInstance.
 */
export declare function renderPassDrawIndexedIndirect(
  pass: GPURenderPassEncoder,
  indirectBuffer: GPUBuffer,
  indirectOffset: number
): void;

/** `pass.setViewport(x, y, w, h, minDepth, maxDepth)`. */
export declare function renderPassSetViewport(
  pass: GPURenderPassEncoder,
  x: number,
  y: number,
  w: number,
  h: number,
  minDepth: number,
  maxDepth: number
): void;

/** `pass.setScissorRect(x, y, w, h)`. */
export declare function renderPassSetScissorRect(
  pass: GPURenderPassEncoder,
  x: number,
  y: number,
  w: number,
  h: number
): void;

/** `pass.setBlendConstant({r,g,b,a})` — components in 0..=1 for unorm formats. */
export declare function renderPassSetBlendConstant(
  pass: GPURenderPassEncoder,
  r: number,
  g: number,
  b: number,
  a: number
): void;

/** `pass.setStencilReference(reference)`. */
export declare function renderPassSetStencilReference(
  pass: GPURenderPassEncoder,
  reference: number
): void;

/** `pass.beginOcclusionQuery(queryIndex)`. */
export declare function renderPassBeginOcclusionQuery(
  pass: GPURenderPassEncoder,
  queryIndex: number
): void;

/** `pass.endOcclusionQuery()`. */
export declare function renderPassEndOcclusionQuery(pass: GPURenderPassEncoder): void;

/** `pass.end()` — finalises the pass. */
export declare function renderPassEnd(pass: GPURenderPassEncoder): void;

// ─── Queue ─────────────────────────────────────────────────────────

/** `queue.submit(commandBuffers)`. Each command buffer is consumed. */
export declare function queueSubmit(
  queue: GPUQueue,
  commandBuffersJson: string
): void;

/** `queue.writeBuffer(buffer, bufferOffset, data)`. */
export declare function queueWriteBuffer(
  queue: GPUQueue,
  buffer: GPUBuffer,
  bufferOffset: number,
  data: Uint8Array | Buffer
): void;

/**
 * `queue.writeTexture(destination, data, dataLayout, size)` — the
 * four spec args are packed into one descriptor object and a
 * separate `data` buffer.
 */
export declare function queueWriteTexture(
  queue: GPUQueue,
  descriptor: {
    destination: GPUImageCopyTexture;
    dataLayout: GPUImageDataLayout;
    size: GPUExtent3D;
  },
  data: Uint8Array | Buffer
): void;

/**
 * `queue.onSubmittedWorkDone()` — resolves once every command buffer
 * submitted to the queue *before this call* has finished executing.
 * Implemented via wgpu's `on_submitted_work_done` callback + a poll
 * loop on the queue's parent device.
 */
export declare function queueOnSubmittedWorkDone(queue: GPUQueue): Promise<void>;

// ─── Error scopes ──────────────────────────────────────────────────

/** `device.pushErrorScope(filter)`. */
export declare function devicePushErrorScope(
  device: GPUDevice,
  filter: GPUErrorFilter
): void;

/**
 * `device.popErrorScope()` — resolves with a JSON-encoded
 * `{type, message}` describing the captured error, or the empty
 * string when the scope captured nothing (which the call site can
 * map to `null`, matching the spec).
 */
export declare function devicePopErrorScope(device: GPUDevice): Promise<string>;

// ─── On-screen surface (GPUSurface / GPUCanvasContext) ─────────────

/** `GPUCanvasAlphaMode` — how the swapchain composites with the window. */
export type GPUCanvasAlphaMode =
  | "opaque"
  | "premultiplied"
  | "postmultiplied"
  | "inherit"
  | "auto";

/**
 * Swapchain present mode. Spec-extra (the browser picks this for you);
 * `"fifo"` is vsync and the safe default supported everywhere.
 */
export type GPUPresentMode = "fifo" | "fifo-relaxed" | "immediate" | "mailbox";

/** Descriptor for {@link requestSurface}. */
export interface GPUSurfaceDescriptor {
  /** Initial backing-view size in physical pixels. */
  width: number;
  height: number;
  label?: string;
}

/**
 * `GPUCanvasConfiguration`, extended with the native swapchain knobs the
 * browser infers from the `<canvas>` element. `width`/`height` are
 * required here since there is no element to read them from.
 */
export interface GPUCanvasConfiguration {
  device: GPUDevice;
  format: GPUTextureFormat;
  /** Defaults to `GPUTextureUsage.RENDER_ATTACHMENT`. */
  usage?: number;
  alphaMode?: GPUCanvasAlphaMode;
  width: number;
  height: number;
  /** Spec-extra; defaults to `"fifo"`. */
  presentMode?: GPUPresentMode;
  viewFormats?: GPUTextureFormat[];
}

/**
 * Allocate an on-screen swapchain surface backed by a fresh native view.
 *
 * Currently the view is allocated natively on macOS; on other platforms
 * create the platform view through perry-ui and adopt it with
 * {@link surfaceFromNativeView} instead. Must be called on the main
 * thread.
 *
 * After creating the surface, mount it: `embedNativeView(surfaceGetViewPtr(s))`
 * (from `@perryts/ui`), then `surfaceConfigure(s, …)` and run the render
 * loop.
 */
export declare function requestSurface(descriptor: GPUSurfaceDescriptor): GPUSurface;

/**
 * Wrap a native view the host already created (the inverse of
 * {@link requestSurface}). `viewPtr` is a platform handle: `NSView*`
 * (macOS), `UIView*` (iOS), `HWND` (Windows), or `ANativeWindow*`
 * (Android). The view must be GPU-capable and outlive the surface; we do
 * not take ownership of it.
 */
export declare function surfaceFromNativeView(viewPtr: number): GPUSurface;

/**
 * The native view pointer backing the surface — pass it to
 * `@perryts/ui`'s `embedNativeView()` to mount it in the widget tree.
 */
export declare function surfaceGetViewPtr(surface: GPUSurface): number;

/**
 * The size of the surface's view now, as JSON: `JSON.parse` gives a
 * {@link GPUSurfaceViewSize}, or `null` for no such surface. Call it each
 * frame, and {@link surfaceConfigure} again when it changes, to follow a
 * resize and to draw at the display's full resolution.
 */
export declare function surfaceGetViewSize(surface: GPUSurface): string;

/**
 * The surface's preferred swapchain format for the given adapter —
 * the native analogue of `navigator.gpu.getPreferredCanvasFormat()`.
 * Feed it straight into {@link surfaceConfigure}'s `format`.
 */
export declare function surfaceGetPreferredFormat(
  surface: GPUSurface,
  adapter: GPUAdapter
): GPUTextureFormat;

/** `context.configure(configuration)` — bind device + swapchain format. */
export declare function surfaceConfigure(
  surface: GPUSurface,
  configuration: GPUCanvasConfiguration
): void;

/**
 * `context.getCurrentTexture()` — acquire this frame's swapchain image.
 * The returned texture is usable with {@link textureCreateView} just
 * like a device texture (it is the render-pass color attachment). Call
 * {@link surfacePresent} once the frame's command buffers are submitted.
 */
export declare function surfaceGetCurrentTexture(surface: GPUSurface): GPUTexture;

/**
 * Present the frame acquired by {@link surfaceGetCurrentTexture}.
 * Spec-extra: browsers present implicitly at task end; native wgpu
 * needs this explicit hand-back, so it's the one call a ported render
 * loop must add after `queueSubmit`.
 */
export declare function surfacePresent(surface: GPUSurface): void;

/** `context.unconfigure()` — drop the swapchain (e.g. before a resize). */
export declare function surfaceUnconfigure(surface: GPUSurface): void;

/** Release the surface and, if `requestSurface` created it, its view. Idempotent. */
export declare function surfaceDrop(surface: GPUSurface): void;
