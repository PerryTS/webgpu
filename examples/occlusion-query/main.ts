// Headless occlusion queries. An occluder near the camera covers the
// left half of the target. Then four queries:
//   0: a shape behind the occluder, on the left  -> 0 (hidden)
//   1: a shape in front of the occluder          -> non-zero
//   2: no draw at all                            -> 0
//   3: a shape behind, on the uncovered right    -> non-zero
// Results are resolved into a buffer and read back. Some backends count
// samples, others only say 0 or non-zero, so only that is checked.
import {
  GPUBufferUsage,
  GPUMapMode,
  GPUTextureUsage,
  requestAdapter,
  adapterRequestDevice,
  deviceCreateBuffer,
  deviceCreateTexture,
  deviceCreateQuerySet,
  deviceCreateShaderModule,
  deviceCreateRenderPipeline,
  textureCreateView,
  deviceCreateCommandEncoder,
  commandEncoderBeginRenderPass,
  renderPassSetPipeline,
  renderPassDraw,
  renderPassBeginOcclusionQuery,
  renderPassEndOcclusionQuery,
  renderPassEnd,
  commandEncoderResolveQuerySet,
  commandEncoderCopyBufferToBuffer,
  commandEncoderFinish,
  queueSubmit,
  bufferMapAsync,
  bufferGetMappedRange,
  bufferUnmap,
} from "@perryts/webgpu";

const SIZE = 64;
const format = "rgba8unorm";
const depthFormat = "depth32float";
const QUERIES = 4;

const adapter = await requestAdapter();
const { device, queue } = await adapterRequestDevice(adapter);

const colour = deviceCreateTexture(device, {
  size: { width: SIZE, height: SIZE },
  format,
  usage: GPUTextureUsage.RENDER_ATTACHMENT,
});
const depth = deviceCreateTexture(device, {
  size: { width: SIZE, height: SIZE },
  format: depthFormat,
  usage: GPUTextureUsage.RENDER_ATTACHMENT,
});
const queries = deviceCreateQuerySet(device, { type: "occlusion", count: QUERIES });

// Each entry point draws a rectangle (two triangles) at one depth.
function rect(name: string, x0: number, x1: number, z: number): string {
  return `
  @vertex
  fn ${name}(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
    var p = array<vec2f, 6>(
      vec2f(${x0}, -1.0), vec2f(${x1}, -1.0), vec2f(${x1}, 1.0),
      vec2f(${x0}, -1.0), vec2f(${x1}, 1.0), vec2f(${x0}, 1.0),
    );
    return vec4f(p[i], ${z}, 1.0);
  }`;
}
const shader = deviceCreateShaderModule(
  device,
  rect("occluder", -1.0, 0.0, 0.5) +
    rect("left_behind", -0.9, -0.1, 0.8) +
    rect("left_front", -0.9, -0.1, 0.2) +
    rect("right_behind", 0.1, 0.9, 0.8) +
    `
  @fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }`
);
function pipeline(vs: string) {
  return deviceCreateRenderPipeline(device, {
    layout: "auto",
    vertex: { module: shader, entryPoint: vs },
    fragment: { module: shader, entryPoint: "fs", targets: [{ format }] },
    primitive: { topology: "triangle-list" },
    depthStencil: { format: depthFormat, depthWriteEnabled: true, depthCompare: "less" },
  } as any);
}

const resolved = deviceCreateBuffer(device, {
  size: QUERIES * 8,
  usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
});
const readback = deviceCreateBuffer(device, {
  size: QUERIES * 8,
  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});

const enc = deviceCreateCommandEncoder(device);
const pass = commandEncoderBeginRenderPass(enc, {
  colorAttachments: [
    { view: textureCreateView(colour), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } },
  ],
  depthStencilAttachment: {
    view: textureCreateView(depth),
    depthClearValue: 1,
    depthLoadOp: "clear",
    depthStoreOp: "store",
  },
  occlusionQuerySet: queries,
} as any);
renderPassSetPipeline(pass, pipeline("occluder"));
renderPassDraw(pass, 6);

renderPassBeginOcclusionQuery(pass, 0);
renderPassSetPipeline(pass, pipeline("left_behind"));
renderPassDraw(pass, 6);
renderPassEndOcclusionQuery(pass);

renderPassBeginOcclusionQuery(pass, 1);
renderPassSetPipeline(pass, pipeline("left_front"));
renderPassDraw(pass, 6);
renderPassEndOcclusionQuery(pass);

renderPassBeginOcclusionQuery(pass, 2);
renderPassEndOcclusionQuery(pass);

renderPassBeginOcclusionQuery(pass, 3);
renderPassSetPipeline(pass, pipeline("right_behind"));
renderPassDraw(pass, 6);
renderPassEndOcclusionQuery(pass);
renderPassEnd(pass);

commandEncoderResolveQuerySet(enc, queries, 0, QUERIES, resolved, 0);
commandEncoderCopyBufferToBuffer(enc, resolved, 0, readback, 0, QUERIES * 8);
queueSubmit(queue, JSON.stringify([commandEncoderFinish(enc)]));

await bufferMapAsync(readback, GPUMapMode.READ);
const bytes = bufferGetMappedRange(readback);
// Each result is a little-endian u64; non-zero is all that is checked.
const visible: boolean[] = [];
const shown: string[] = [];
for (let q = 0; q < QUERIES; q++) {
  let low = 0;
  let any = false;
  for (let b = 0; b < 8; b++) {
    const v = bytes[q * 8 + b];
    if (v !== 0) any = true;
    if (b < 4) low += v * Math.pow(256, b);
  }
  visible.push(any);
  shown.push(`${q}=${low}`);
}
bufferUnmap(readback);

console.log(`occlusion results: ${shown.join(" ")}`);
const want = [false, true, false, true];
let ok = true;
for (let q = 0; q < QUERIES; q++) if (visible[q] !== want[q]) ok = false;
console.log(ok ? "PASS" : "FAIL");
