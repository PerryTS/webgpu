// Headless read-only depth: a pass that tests against a depth target and
// reads the same texture in its shader, which WebGPU allows only when the
// attachment is depthReadOnly. One depth32float target:
//   Pass 1: depth cleared to 1; a near rectangle (z 0.3) over the left half
//           writes its depth.
//   Pass 2: depthReadOnly, the depth bound as a texture too. A full-screen
//           triangle at z 0.2 (test "less", passes everywhere) writes the
//           depth it reads as red: about 77 (0.3) left, 255 (1.0) right.
//   Pass 3: depth loaded; blue over everything at z 0.6, test "less": only
//           the right half (depth 1) passes, which shows pass 2 wrote no
//           depth.
// A control does pass 2 without depthReadOnly (depth load and store): the
// same texture is then attached and read at once, a validation error.
import {
  GPUBufferUsage,
  GPUMapMode,
  GPUTextureUsage,
  requestAdapter,
  adapterRequestDevice,
  deviceCreateBuffer,
  deviceCreateTexture,
  deviceCreateShaderModule,
  deviceCreateRenderPipeline,
  renderPipelineGetBindGroupLayout,
  deviceCreateBindGroup,
  renderPassSetBindGroup,
  devicePushErrorScope,
  devicePopErrorScope,
  textureCreateView,
  deviceCreateCommandEncoder,
  commandEncoderBeginRenderPass,
  renderPassSetPipeline,
  renderPassDraw,
  renderPassEnd,
  commandEncoderCopyTextureToBuffer,
  commandEncoderFinish,
  queueSubmit,
  bufferMapAsync,
  bufferGetMappedRange,
  bufferUnmap,
} from "@perryts/webgpu";

const SIZE = 64;
const format = "rgba8unorm";
const depthFormat = "depth32float";

const adapter = await requestAdapter();
const { device, queue } = await adapterRequestDevice(adapter);

const colour = deviceCreateTexture(device, {
  size: { width: SIZE, height: SIZE },
  format,
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
});
const depth = deviceCreateTexture(device, {
  size: { width: SIZE, height: SIZE },
  format: depthFormat,
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
});
const colourView = textureCreateView(colour);
const depthView = textureCreateView(depth);

const shader = deviceCreateShaderModule(
  device,
  `
  @vertex
  fn near_left(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
    var p = array<vec2f, 6>(
      vec2f(-1.0, -1.0), vec2f(0.0, -1.0), vec2f(0.0, 1.0),
      vec2f(-1.0, -1.0), vec2f(0.0, 1.0), vec2f(-1.0, 1.0),
    );
    return vec4f(p[i], 0.3, 1.0);
  }
  fn full(i : u32, z : f32) -> vec4f {
    var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(p[i], z, 1.0);
  }
  @vertex fn full_near(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f { return full(i, 0.2); }
  @vertex fn full_far(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f { return full(i, 0.6); }
  @group(0) @binding(0) var depth_in : texture_depth_2d;
  @fragment fn black() -> @location(0) vec4f { return vec4f(0.0, 0.0, 0.0, 1.0); }
  @fragment fn read_depth(@builtin(position) at : vec4f) -> @location(0) vec4f {
    let d = textureLoad(depth_in, vec2i(at.xy), 0);
    return vec4f(d, 0.0, 0.0, 1.0);
  }
  @fragment fn blue() -> @location(0) vec4f { return vec4f(0.0, 0.0, 1.0, 1.0); }
`
);
function pipeline(vs: string, fs: string, writeDepth: boolean, writeMask = 0xf) {
  return deviceCreateRenderPipeline(device, {
    layout: "auto",
    vertex: { module: shader, entryPoint: vs },
    fragment: { module: shader, entryPoint: fs, targets: [{ format, writeMask }] },
    primitive: { topology: "triangle-list" },
    depthStencil: { format: depthFormat, depthWriteEnabled: writeDepth, depthCompare: "less" },
  } as any);
}

const readback = deviceCreateBuffer(device, {
  size: SIZE * SIZE * 4,
  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});

const reading = pipeline("full_near", "read_depth", false);
const group = deviceCreateBindGroup(device, {
  layout: renderPipelineGetBindGroupLayout(reading, 0),
  entries: [{ binding: 0, resource: depthView }],
});

// The control first, on an encoder of its own that is never submitted.
devicePushErrorScope(device, "validation");
const control = deviceCreateCommandEncoder(device);
const writable = commandEncoderBeginRenderPass(control, {
  colorAttachments: [{ view: colourView, loadOp: "load", storeOp: "store" }],
  depthStencilAttachment: { view: depthView, depthLoadOp: "load", depthStoreOp: "store" },
});
renderPassSetPipeline(writable, reading);
renderPassSetBindGroup(writable, 0, group);
renderPassDraw(writable, 3);
renderPassEnd(writable);
commandEncoderFinish(control);
const controlError = await devicePopErrorScope(device);

devicePushErrorScope(device, "validation");
const enc = deviceCreateCommandEncoder(device);

const first = commandEncoderBeginRenderPass(enc, {
  colorAttachments: [
    { view: colourView, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } },
  ],
  depthStencilAttachment: { view: depthView, depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
});
renderPassSetPipeline(first, pipeline("near_left", "black", true));
renderPassDraw(first, 6);
renderPassEnd(first);

// Read-only: no depth load or store op, as WebGPU requires.
const second = commandEncoderBeginRenderPass(enc, {
  colorAttachments: [{ view: colourView, loadOp: "load", storeOp: "store" }],
  depthStencilAttachment: { view: depthView, depthReadOnly: true },
});
renderPassSetPipeline(second, reading);
renderPassSetBindGroup(second, 0, group);
renderPassDraw(second, 3);
renderPassEnd(second);

const third = commandEncoderBeginRenderPass(enc, {
  colorAttachments: [{ view: colourView, loadOp: "load", storeOp: "store" }],
  depthStencilAttachment: { view: depthView, depthLoadOp: "load", depthStoreOp: "store" },
});
// Blue only (write mask), so the red pass 2 wrote stays.
renderPassSetPipeline(third, pipeline("full_far", "blue", false, 0x4));
renderPassDraw(third, 3);
renderPassEnd(third);

commandEncoderCopyTextureToBuffer(enc, {
  source: { texture: colour },
  destination: { buffer: readback, bytesPerRow: SIZE * 4 },
  size: { width: SIZE, height: SIZE },
});
queueSubmit(queue, JSON.stringify([commandEncoderFinish(enc)]));
const readOnlyError = await devicePopErrorScope(device);

await bufferMapAsync(readback, GPUMapMode.READ);
const px = bufferGetMappedRange(readback);
// Left: red about 77 (depth 0.3 read in pass 2), no blue (pass 3 hidden).
// Right: red 255 (depth 1.0), blue 255 (pass 3 passed: depth still 1).
let left = 0;
let right = 0;
for (let y = 0; y < SIZE; y++) {
  for (let x = 0; x < SIZE; x++) {
    const i = (y * SIZE + x) * 4;
    const r = px[i];
    const b = px[i + 2];
    if (x < SIZE / 2 && r >= 75 && r <= 79 && b === 0) left++;
    if (x >= SIZE / 2 && r === 255 && b === 255) right++;
  }
}
const mid = (SIZE / 2) * SIZE;
const sample = [px[(mid + 8) * 4], px[(mid + 56) * 4], px[(mid + 56) * 4 + 2]];
bufferUnmap(readback);

const half = (SIZE * SIZE) / 2;
console.log(`control (attached writable and read): ${controlError === "" ? "no error" : "validation error"}`);
console.log(`read-only passes: ${readOnlyError === "" ? "no error" : readOnlyError}`);
console.log(`left ${left}/${half}, right ${right}/${half}; red left ${sample[0]}, red right ${sample[1]}, blue right ${sample[2]}`);
const ok = controlError !== "" && readOnlyError === "" && left === half && right === half;
console.log(ok ? "PASS" : "FAIL");
