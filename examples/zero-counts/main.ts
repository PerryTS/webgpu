// Headless counts: an instanceCount or workgroup count of 0 does nothing,
// and an omitted one is 1.
//   draw and drawIndexed each cover a 64x64 target with instanceCount 0,
//   omitted, undefined and 1; dispatchWorkgroups counts its groups
//   with y and z omitted, 0 and 2.
import {
  GPUBufferUsage,
  GPUMapMode,
  GPUTextureUsage,
  requestAdapter,
  adapterRequestDevice,
  deviceCreateBuffer,
  deviceCreateTexture,
  textureCreateView,
  deviceCreateShaderModule,
  deviceCreateRenderPipeline,
  deviceCreateComputePipeline,
  computePipelineGetBindGroupLayout,
  deviceCreateBindGroup,
  deviceCreateCommandEncoder,
  commandEncoderBeginRenderPass,
  renderPassSetPipeline,
  renderPassSetIndexBuffer,
  renderPassDraw,
  renderPassDrawIndexed,
  renderPassEnd,
  commandEncoderBeginComputePass,
  computePassSetPipeline,
  computePassSetBindGroup,
  computePassDispatchWorkgroups,
  computePassEnd,
  commandEncoderCopyTextureToBuffer,
  commandEncoderCopyBufferToBuffer,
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
const adapter = await requestAdapter();
const { device, queue } = await adapterRequestDevice(adapter);

let failed = 0;
function check(name: string, ok: boolean, detail: string): void {
  if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${detail}`);
}

const shader = deviceCreateShaderModule(
  device,
  `
  @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
  }
  @fragment fn fs() -> @location(0) vec4f { return vec4f(1.0, 0.0, 0.0, 1.0); }
`
);
const pipeline = deviceCreateRenderPipeline(device, {
  layout: "auto",
  vertex: { module: shader, entryPoint: "vs" },
  fragment: { module: shader, entryPoint: "fs", targets: [{ format: "rgba8unorm" }] },
  primitive: { topology: "triangle-list" },
});
const colour = deviceCreateTexture(device, {
  size: { width: SIZE, height: SIZE },
  format: "rgba8unorm",
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
});
const pixels = deviceCreateBuffer(device, { size: SIZE * SIZE * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const indices = deviceCreateBuffer(device, { size: 8, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
queueWriteBuffer(queue, indices, 0, new Uint8Array([0, 0, 1, 0, 2, 0, 0, 0]));

// Runs one draw over a black target; how many pixels it made red.
async function drawn(draw: (pass: any) => void): Promise<string> {
  devicePushErrorScope(device, "validation");
  const enc = deviceCreateCommandEncoder(device);
  const pass = commandEncoderBeginRenderPass(enc, {
    colorAttachments: [{ view: textureCreateView(colour), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
  });
  renderPassSetPipeline(pass, pipeline);
  renderPassSetIndexBuffer(pass, indices, "uint16");
  draw(pass);
  renderPassEnd(pass);
  commandEncoderCopyTextureToBuffer(enc, {
    source: { texture: colour },
    destination: { buffer: pixels, bytesPerRow: SIZE * 4 },
    size: { width: SIZE, height: SIZE },
  });
  queueSubmit(queue, JSON.stringify([commandEncoderFinish(enc)]));
  const error = await devicePopErrorScope(device);
  if (error !== "") return error;
  await bufferMapAsync(pixels, GPUMapMode.READ);
  const px = bufferGetMappedRange(pixels);
  let red = 0;
  for (let i = 0; i < SIZE * SIZE; i++) if (px[i * 4] === 255) red++;
  bufferUnmap(pixels);
  return `${red} red`;
}
const full = `${SIZE * SIZE} red`;
// Counts as a program has them: from JSON and from an array, not literals.
const counts: { none: number; one: number } = JSON.parse('{"none":0,"one":1}');
const list = [0, 1, 2];

const d0 = await drawn((p) => renderPassDraw(p, 3, 0));
check("draw, 0 instances", d0 === "0 red", d0);
const dj0 = await drawn((p) => renderPassDraw(p, 3, counts.none));
check("draw, 0 from JSON", dj0 === "0 red", dj0);
const dl0 = await drawn((p) => renderPassDraw(p, 3, list[0]));
check("draw, 0 from an array", dl0 === "0 red", dl0);
const dd = await drawn((p) => renderPassDraw(p, 3));
check("draw, instances omitted", dd === full, dd);
const du = await drawn((p) => renderPassDraw(p, 3, undefined, 0));
check("draw, instances undefined", du === full, du);
const d1 = await drawn((p) => renderPassDraw(p, 3, counts.one));
check("draw, 1 from JSON", d1 === full, d1);
const i0 = await drawn((p) => renderPassDrawIndexed(p, 3, 0));
check("drawIndexed, 0 instances", i0 === "0 red", i0);
const id = await drawn((p) => renderPassDrawIndexed(p, 3));
check("drawIndexed, instances omitted", id === full, id);
const i2 = await drawn((p) => renderPassDrawIndexed(p, 3, list[2]));
check("drawIndexed, 2 from an array", i2 === full, i2);

// ── Compute ─────────────────────────────────────────────────────────
const total = deviceCreateBuffer(device, { size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
const totalOut = deviceCreateBuffer(device, { size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const counter = deviceCreateComputePipeline(device, {
  layout: "auto",
  compute: {
    module: deviceCreateShaderModule(
      device,
      `
  @group(0) @binding(0) var<storage, read_write> total: atomic<u32>;
  @compute @workgroup_size(1) fn main() { atomicAdd(&total, 1u); }
`
    ),
  },
});
const group = deviceCreateBindGroup(device, {
  layout: computePipelineGetBindGroupLayout(counter, 0),
  entries: [{ binding: 0, resource: { buffer: total } }],
});
async function groups(dispatch: (pass: any) => void): Promise<number> {
  queueWriteBuffer(queue, total, 0, new Uint8Array(4));
  const enc = deviceCreateCommandEncoder(device);
  const pass = commandEncoderBeginComputePass(enc);
  computePassSetPipeline(pass, counter);
  computePassSetBindGroup(pass, 0, group);
  dispatch(pass);
  computePassEnd(pass);
  commandEncoderCopyBufferToBuffer(enc, total, 0, totalOut, 0, 4);
  queueSubmit(queue, JSON.stringify([commandEncoderFinish(enc)]));
  await bufferMapAsync(totalOut, GPUMapMode.READ);
  const n = bufferGetMappedRange(totalOut)[0];
  bufferUnmap(totalOut);
  return n;
}
const c3 = await groups((p) => computePassDispatchWorkgroups(p, 3));
check("dispatch (3)", c3 === 3, `${c3} groups`);
const c32 = await groups((p) => computePassDispatchWorkgroups(p, 3, list[2]));
check("dispatch (3, 2)", c32 === 6, `${c32} groups`);
const c322 = await groups((p) => computePassDispatchWorkgroups(p, 3, 2, 2));
check("dispatch (3, 2, 2)", c322 === 12, `${c322} groups`);
const cx0 = await groups((p) => computePassDispatchWorkgroups(p, 0));
check("dispatch (0)", cx0 === 0, `${cx0} groups`);
const cy0 = await groups((p) => computePassDispatchWorkgroups(p, 3, 0));
check("dispatch (3, 0)", cy0 === 0, `${cy0} groups`);
const cz0 = await groups((p) => computePassDispatchWorkgroups(p, 3, 1, counts.none));
check("dispatch (3, 1, 0)", cz0 === 0, `${cz0} groups`);

console.log(failed === 0 ? "PASS" : `FAIL (${failed})`);
