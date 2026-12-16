// Headless indirect draws and dispatches: the arguments come from a
// buffer, read when the pass runs.
//   Compute: dispatchWorkgroupsIndirect with (2, 1, 1) at offset 12 of the
//            buffer doubles the first 128 of 192 numbers (64 per group).
//   Render:  the left half by drawIndirect (6 vertices at offset 16), the
//            right half by drawIndexedIndirect (6 indices, the buffer's
//            second record). Left is red, right is green.
//   A destroyed indirect buffer is a validation error.
import {
  GPUBufferUsage,
  GPUMapMode,
  GPUTextureUsage,
  requestAdapter,
  adapterRequestDevice,
  deviceCreateBuffer,
  bufferDestroy,
  deviceCreateTexture,
  textureCreateView,
  deviceCreateShaderModule,
  deviceCreateComputePipeline,
  computePipelineGetBindGroupLayout,
  deviceCreateRenderPipeline,
  deviceCreateBindGroup,
  deviceCreateCommandEncoder,
  commandEncoderBeginComputePass,
  computePassSetPipeline,
  computePassSetBindGroup,
  computePassDispatchWorkgroupsIndirect,
  computePassEnd,
  commandEncoderBeginRenderPass,
  renderPassSetPipeline,
  renderPassSetVertexBuffer,
  renderPassSetIndexBuffer,
  renderPassDrawIndirect,
  renderPassDrawIndexedIndirect,
  renderPassEnd,
  commandEncoderCopyBufferToBuffer,
  commandEncoderCopyTextureToBuffer,
  commandEncoderFinish,
  queueWriteBuffer,
  queueSubmit,
  bufferMapAsync,
  bufferGetMappedRange,
  bufferUnmap,
  devicePushErrorScope,
  devicePopErrorScope,
} from "@perryts/webgpu";

const SIZE = 64;
const COUNT = 192;

function u32s(values: number[]): Uint8Array {
  const out = new Uint8Array(values.length * 4);
  for (let i = 0; i < values.length; i++) {
    const v = values[i] >>> 0;
    out[i * 4] = v & 0xff;
    out[i * 4 + 1] = (v >>> 8) & 0xff;
    out[i * 4 + 2] = (v >>> 16) & 0xff;
    out[i * 4 + 3] = (v >>> 24) & 0xff;
  }
  return out;
}
function f32s(values: number[]): Uint8Array {
  return new Uint8Array(new Float32Array(values).buffer);
}

const adapter = await requestAdapter();
const { device, queue } = await adapterRequestDevice(adapter);
let failed = 0;
function check(name: string, ok: boolean, detail: string): void {
  if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${detail}`);
}

// ── Compute ─────────────────────────────────────────────────────────
const numbers: number[] = [];
for (let i = 0; i < COUNT; i++) numbers.push(i + 1);
const data = deviceCreateBuffer(device, {
  size: COUNT * 4,
  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
});
queueWriteBuffer(queue, data, 0, u32s(numbers));
// Three unused u32, then the workgroup counts.
const dispatchArgs = deviceCreateBuffer(device, { size: 24, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
queueWriteBuffer(queue, dispatchArgs, 0, u32s([9, 9, 9, 2, 1, 1]));
const dataOut = deviceCreateBuffer(device, { size: COUNT * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

const computeShader = deviceCreateShaderModule(
  device,
  `
  @group(0) @binding(0) var<storage, read_write> values: array<u32>;
  @compute @workgroup_size(64)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    values[id.x] = values[id.x] * 2u;
  }
`
);
const computePipeline = deviceCreateComputePipeline(device, {
  layout: "auto",
  compute: { module: computeShader, entryPoint: "main" },
});
const computeGroup = deviceCreateBindGroup(device, {
  layout: computePipelineGetBindGroupLayout(computePipeline, 0),
  entries: [{ binding: 0, resource: { buffer: data } }],
});

// ── Render ──────────────────────────────────────────────────────────
// Four corners of each half; the left half as six vertices, the right as
// four vertices and six indices.
const vertices = deviceCreateBuffer(device, { size: 10 * 8, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
queueWriteBuffer(
  queue,
  vertices,
  0,
  f32s([
    -1, -1, 0, -1, 0, 1, -1, -1, 0, 1, -1, 1, // left, 6 vertices
    0, -1, 1, -1, 1, 1, 0, 1, // right, 4 corners
  ])
);
const indices = deviceCreateBuffer(device, { size: 12, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
queueWriteBuffer(queue, indices, 0, new Uint8Array(new Uint16Array([0, 1, 2, 0, 2, 3]).buffer));
// Four unused u32; a draw record (6 vertices, 1 instance, first 0, 0);
// an indexed record (6 indices, 1 instance, first 0, base vertex 6, 0).
const drawArgs = deviceCreateBuffer(device, { size: 16 + 16 + 20, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
queueWriteBuffer(queue, drawArgs, 0, u32s([7, 7, 7, 7, 6, 1, 0, 0, 6, 1, 0, 6, 0]));

const colour = deviceCreateTexture(device, {
  size: { width: SIZE, height: SIZE },
  format: "rgba8unorm",
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
});
const pixelsOut = deviceCreateBuffer(device, { size: SIZE * SIZE * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const renderShader = deviceCreateShaderModule(
  device,
  `
  @vertex fn vs(@location(0) p : vec2f) -> @builtin(position) vec4f { return vec4f(p, 0.0, 1.0); }
  @fragment fn red() -> @location(0) vec4f { return vec4f(1.0, 0.0, 0.0, 1.0); }
  @fragment fn green() -> @location(0) vec4f { return vec4f(0.0, 1.0, 0.0, 1.0); }
`
);
function pipeline(fs: string) {
  return deviceCreateRenderPipeline(device, {
    layout: "auto",
    vertex: {
      module: renderShader,
      entryPoint: "vs",
      buffers: [{ arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x2" }] }],
    },
    fragment: { module: renderShader, entryPoint: fs, targets: [{ format: "rgba8unorm" }] },
    primitive: { topology: "triangle-list" },
  } as any);
}

devicePushErrorScope(device, "validation");
const enc = deviceCreateCommandEncoder(device);
const compute = commandEncoderBeginComputePass(enc);
computePassSetPipeline(compute, computePipeline);
computePassSetBindGroup(compute, 0, computeGroup);
computePassDispatchWorkgroupsIndirect(compute, dispatchArgs, 12);
computePassEnd(compute);
commandEncoderCopyBufferToBuffer(enc, data, 0, dataOut, 0, COUNT * 4);

const pass = commandEncoderBeginRenderPass(enc, {
  colorAttachments: [
    { view: textureCreateView(colour), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 1, a: 1 } },
  ],
});
renderPassSetVertexBuffer(pass, 0, vertices);
renderPassSetPipeline(pass, pipeline("red"));
renderPassDrawIndirect(pass, drawArgs, 16);
renderPassSetIndexBuffer(pass, indices, "uint16");
renderPassSetPipeline(pass, pipeline("green"));
renderPassDrawIndexedIndirect(pass, drawArgs, 32);
renderPassEnd(pass);
commandEncoderCopyTextureToBuffer(enc, {
  source: { texture: colour },
  destination: { buffer: pixelsOut, bytesPerRow: SIZE * 4 },
  size: { width: SIZE, height: SIZE },
});
queueSubmit(queue, JSON.stringify([commandEncoderFinish(enc)]));
const error = await devicePopErrorScope(device);
check("indirect passes", error === "", error === "" ? "no error" : error);

await bufferMapAsync(dataOut, GPUMapMode.READ);
const got = bufferGetMappedRange(dataOut);
let doubled = 0;
let kept = 0;
for (let i = 0; i < COUNT; i++) {
  const v = got[i * 4] | (got[i * 4 + 1] << 8);
  if (i < 128 && v === (i + 1) * 2) doubled++;
  if (i >= 128 && v === i + 1) kept++;
}
bufferUnmap(dataOut);
check("dispatchWorkgroupsIndirect (2, 1, 1)", doubled === 128 && kept === 64, `${doubled}/128 doubled, ${kept}/64 left alone`);

await bufferMapAsync(pixelsOut, GPUMapMode.READ);
const px = bufferGetMappedRange(pixelsOut);
let left = 0;
let right = 0;
for (let y = 0; y < SIZE; y++) {
  for (let x = 0; x < SIZE; x++) {
    const i = (y * SIZE + x) * 4;
    if (x < SIZE / 2 && px[i] === 255 && px[i + 1] === 0 && px[i + 2] === 0) left++;
    if (x >= SIZE / 2 && px[i] === 0 && px[i + 1] === 255 && px[i + 2] === 0) right++;
  }
}
bufferUnmap(pixelsOut);
const half = (SIZE * SIZE) / 2;
check("drawIndirect, left half red", left === half, `${left}/${half}`);
check("drawIndexedIndirect, right half green", right === half, `${right}/${half}`);

// An offset below 0 is refused, not read as 0.
devicePushErrorScope(device, "validation");
const minus = deviceCreateCommandEncoder(device);
const minusPass = commandEncoderBeginRenderPass(minus, {
  colorAttachments: [{ view: textureCreateView(colour), loadOp: "load", storeOp: "store" }],
});
renderPassSetVertexBuffer(minusPass, 0, vertices);
renderPassSetPipeline(minusPass, pipeline("red"));
renderPassDrawIndirect(minusPass, drawArgs, -16);
renderPassEnd(minusPass);
commandEncoderFinish(minus);
const negative = await devicePopErrorScope(device);
check("drawIndirect at offset -16", negative.includes("indirectOffset"), negative === "" ? "no error" : negative);

// A destroyed indirect buffer.
bufferDestroy(drawArgs);
devicePushErrorScope(device, "validation");
const late = deviceCreateCommandEncoder(device);
const latePass = commandEncoderBeginRenderPass(late, {
  colorAttachments: [{ view: textureCreateView(colour), loadOp: "load", storeOp: "store" }],
});
renderPassSetVertexBuffer(latePass, 0, vertices);
renderPassSetPipeline(latePass, pipeline("red"));
renderPassDrawIndirect(latePass, drawArgs, 16);
renderPassEnd(latePass);
commandEncoderFinish(late);
const destroyed = await devicePopErrorScope(device);
check("drawIndirect from a destroyed buffer", destroyed !== "", destroyed === "" ? "no error" : destroyed);

console.log(failed === 0 ? "PASS" : `FAIL (${failed})`);
