// Headless timestampWrites: a render pass and a compute pass each write
// the time they began and ended into a "timestamp" query set (queries 0, 1
// and 2, 3). Resolved and read back, each is a u64 of nanoseconds: none is
// 0, and no pass ends before it begins. A write index past the set's end is
// a validation error.
//   Without "timestamp-query" on the device, the query set is a validation
//   error (examples/features); an adapter without the feature skips.
import {
  GPUBufferUsage,
  GPUMapMode,
  GPUTextureUsage,
  requestAdapter,
  adapterRequestDevice,
  adapterGetFeatures,
  deviceCreateBuffer,
  deviceCreateTexture,
  textureCreateView,
  deviceCreateQuerySet,
  deviceCreateShaderModule,
  deviceCreateComputePipeline,
  computePipelineGetBindGroupLayout,
  deviceCreateRenderPipeline,
  deviceCreateBindGroup,
  deviceCreateCommandEncoder,
  commandEncoderBeginComputePass,
  computePassSetPipeline,
  computePassSetBindGroup,
  computePassDispatchWorkgroups,
  computePassEnd,
  commandEncoderBeginRenderPass,
  renderPassSetPipeline,
  renderPassDraw,
  renderPassEnd,
  commandEncoderResolveQuerySet,
  commandEncoderCopyBufferToBuffer,
  commandEncoderFinish,
  queueSubmit,
  bufferMapAsync,
  bufferGetMappedRange,
  bufferUnmap,
  devicePushErrorScope,
  devicePopErrorScope,
} from "@perryts/webgpu";

const QUERIES = 4;
const adapter = await requestAdapter();
const features: string[] = JSON.parse(adapterGetFeatures(adapter));
if (features.indexOf("timestamp-query") < 0) {
  console.log("skip: the adapter does not have timestamp-query");
  console.log("PASS");
  process.exit(0);
}
const { device, queue } = await adapterRequestDevice(adapter, { requiredFeatures: ["timestamp-query"] });

const queries = deviceCreateQuerySet(device, { type: "timestamp", count: QUERIES });
const resolved = deviceCreateBuffer(device, {
  size: QUERIES * 8,
  usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
});
const readback = deviceCreateBuffer(device, { size: QUERIES * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

const colour = deviceCreateTexture(device, {
  size: { width: 256, height: 256 },
  format: "rgba8unorm",
  usage: GPUTextureUsage.RENDER_ATTACHMENT,
});
const shader = deviceCreateShaderModule(
  device,
  `
  @vertex fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
    var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(p[i], 0.0, 1.0);
  }
  @fragment fn fs() -> @location(0) vec4f { return vec4f(1.0, 0.5, 0.0, 1.0); }
  @group(0) @binding(0) var<storage, read_write> values: array<u32>;
  @compute @workgroup_size(64)
  fn double(@builtin(global_invocation_id) id: vec3u) { values[id.x] = values[id.x] * 2u; }
`
);
const renderPipeline = deviceCreateRenderPipeline(device, {
  layout: "auto",
  vertex: { module: shader, entryPoint: "vs" },
  fragment: { module: shader, entryPoint: "fs", targets: [{ format: "rgba8unorm" }] },
  primitive: { topology: "triangle-list" },
} as any);
const computePipeline = deviceCreateComputePipeline(device, {
  layout: "auto",
  compute: { module: shader, entryPoint: "double" },
});
const data = deviceCreateBuffer(device, { size: 4096 * 4, usage: GPUBufferUsage.STORAGE });
const group = deviceCreateBindGroup(device, {
  layout: computePipelineGetBindGroupLayout(computePipeline, 0),
  entries: [{ binding: 0, resource: { buffer: data } }],
});

devicePushErrorScope(device, "validation");
const enc = deviceCreateCommandEncoder(device);
const render = commandEncoderBeginRenderPass(enc, {
  colorAttachments: [
    { view: textureCreateView(colour), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } },
  ],
  timestampWrites: { querySet: queries, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
} as any);
renderPassSetPipeline(render, renderPipeline);
renderPassDraw(render, 3);
renderPassEnd(render);

const compute = commandEncoderBeginComputePass(enc, {
  timestampWrites: { querySet: queries, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 },
});
computePassSetPipeline(compute, computePipeline);
computePassSetBindGroup(compute, 0, group);
computePassDispatchWorkgroups(compute, 64);
computePassEnd(compute);

// A pass with no descriptor still begins.
const bare = commandEncoderBeginComputePass(enc);
computePassEnd(bare);

commandEncoderResolveQuerySet(enc, queries, 0, QUERIES, resolved, 0);
commandEncoderCopyBufferToBuffer(enc, resolved, 0, readback, 0, QUERIES * 8);
queueSubmit(queue, JSON.stringify([commandEncoderFinish(enc)]));
const error = await devicePopErrorScope(device);

await bufferMapAsync(readback, GPUMapMode.READ);
const bytes = bufferGetMappedRange(readback);
// Little-endian u64 nanoseconds, as a double (exact below 2^53).
const at: number[] = [];
for (let q = 0; q < QUERIES; q++) {
  const o = q * 8;
  const low = (bytes[o] | (bytes[o + 1] << 8) | (bytes[o + 2] << 16) | (bytes[o + 3] << 24)) >>> 0;
  const high = (bytes[o + 4] | (bytes[o + 5] << 8) | (bytes[o + 6] << 16) | (bytes[o + 7] << 24)) >>> 0;
  at.push(high * 4294967296 + low);
}
bufferUnmap(readback);

let failed = 0;
function check(name: string, ok: boolean, detail: string): void {
  if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${detail}`);
}
check("passes with timestampWrites", error === "", error === "" ? "no error" : error);
check("render pass", at[0] > 0 && at[1] >= at[0], `began ${at[0]}, ended ${at[1]}, ${at[1] - at[0]} ns`);
check("compute pass", at[2] > 0 && at[3] >= at[2], `began ${at[2]}, ended ${at[3]}, ${at[3] - at[2]} ns`);
// The GPU may run the two passes in either order: reported, not checked.
console.log(`     compute began ${at[2] - at[0]} ns after render`);

// An index past the query set's end is refused when the pass begins.
devicePushErrorScope(device, "validation");
const enc2 = deviceCreateCommandEncoder(device);
const past = commandEncoderBeginComputePass(enc2, {
  timestampWrites: { querySet: queries, beginningOfPassWriteIndex: QUERIES },
});
computePassEnd(past);
commandEncoderFinish(enc2);
const refused = await devicePopErrorScope(device);
check("an index past the set is refused", refused.includes("beyond the query set"), refused === "" ? "no error" : refused);
console.log(failed === 0 ? "PASS" : `FAIL (${failed})`);
