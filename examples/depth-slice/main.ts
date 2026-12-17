// Headless depthSlice: a render pass draws into one slice of a 3D texture.
//   One pass clears slices 0 and 2 of a 4-slice texture as two attachments;
//   a second draws a red left half into slice 1. Slice 3 is never drawn to
//   and reads back as 0. All four slices are copied out and counted.
//   A 3D view with no slice, a slice past the depth, and a slice on a 2D
//   view are validation errors.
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
  devicePushErrorScope,
  devicePopErrorScope,
} from "@perryts/webgpu";

const SIZE = 64;
const DEPTH = 4;
const LAYER = SIZE * SIZE * 4;

const adapter = await requestAdapter();
const { device, queue } = await adapterRequestDevice(adapter);

let failed = 0;
function check(name: string, ok: boolean, detail: string): void {
  if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${detail}`);
}

const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC;
const volume = deviceCreateTexture(device, {
  size: { width: SIZE, height: SIZE, depthOrArrayLayers: DEPTH },
  dimension: "3d",
  format: "rgba8unorm",
  usage,
});
const view = textureCreateView(volume);
const flat = textureCreateView(deviceCreateTexture(device, { size: { width: SIZE, height: SIZE }, format: "rgba8unorm", usage }));
const readback = deviceCreateBuffer(device, { size: LAYER * DEPTH, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

const shader = deviceCreateShaderModule(
  device,
  `
  @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = array<vec2f, 6>(vec2f(-1, -1), vec2f(0, -1), vec2f(0, 1), vec2f(-1, -1), vec2f(0, 1), vec2f(-1, 1));
    return vec4f(p[i], 0.0, 1.0);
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

const green = { r: 0, g: 1, b: 0, a: 1 };
const blue = { r: 0, g: 0, b: 1, a: 1 };
devicePushErrorScope(device, "validation");
const enc = deviceCreateCommandEncoder(device);
const clears = commandEncoderBeginRenderPass(enc, {
  colorAttachments: [
    { view, depthSlice: 0, loadOp: "clear", storeOp: "store", clearValue: green },
    { view, depthSlice: 2, loadOp: "clear", storeOp: "store", clearValue: blue },
  ],
});
renderPassEnd(clears);
const draws = commandEncoderBeginRenderPass(enc, {
  colorAttachments: [{ view, depthSlice: 1, loadOp: "clear", storeOp: "store", clearValue: blue }],
});
renderPassSetPipeline(draws, pipeline);
renderPassDraw(draws, 6);
renderPassEnd(draws);
commandEncoderCopyTextureToBuffer(enc, {
  source: { texture: volume },
  destination: { buffer: readback, bytesPerRow: SIZE * 4, rowsPerImage: SIZE },
  size: { width: SIZE, height: SIZE, depthOrArrayLayers: DEPTH },
});
queueSubmit(queue, JSON.stringify([commandEncoderFinish(enc)]));
const error = await devicePopErrorScope(device);
check("passes into slices 0, 2 and 1", error === "", error === "" ? "no error" : error);

await bufferMapAsync(readback, GPUMapMode.READ);
const px = bufferGetMappedRange(readback);
// How many of a slice's pixels in columns [from, to) have this colour.
function count(slice: number, from: number, to: number, r: number, g: number, b: number, a: number): number {
  let n = 0;
  for (let y = 0; y < SIZE; y++) {
    for (let x = from; x < to; x++) {
      const i = slice * LAYER + (y * SIZE + x) * 4;
      if (px[i] === r && px[i + 1] === g && px[i + 2] === b && px[i + 3] === a) n++;
    }
  }
  return n;
}
const all = SIZE * SIZE;
const half = all / 2;
const s0 = count(0, 0, SIZE, 0, 255, 0, 255);
const s1l = count(1, 0, SIZE / 2, 255, 0, 0, 255);
const s1r = count(1, SIZE / 2, SIZE, 0, 0, 255, 255);
const s2 = count(2, 0, SIZE, 0, 0, 255, 255);
const s3 = count(3, 0, SIZE, 0, 0, 0, 0);
bufferUnmap(readback);
check("slice 0 green", s0 === all, `${s0}/${all}`);
check("slice 1 red on blue", s1l === half && s1r === half, `left ${s1l}/${half}, right ${s1r}/${half}`);
check("slice 2 blue", s2 === all, `${s2}/${all}`);
check("slice 3 never drawn to", s3 === all, `${s3}/${all} are 0`);

async function refusal(attachment: any): Promise<string> {
  devicePushErrorScope(device, "validation");
  const e = deviceCreateCommandEncoder(device);
  const pass = commandEncoderBeginRenderPass(e, { colorAttachments: [{ ...attachment, loadOp: "clear", storeOp: "store" }] });
  renderPassEnd(pass);
  commandEncoderFinish(e);
  return await devicePopErrorScope(device);
}
const none = await refusal({ view });
check("a 3D view with no slice", none !== "", none === "" ? "no error" : none);
const past = await refusal({ view, depthSlice: DEPTH });
check("a slice past the depth", past !== "", past === "" ? "no error" : past);
const on2d = await refusal({ view: flat, depthSlice: 0 });
check("a slice on a 2D view", on2d !== "", on2d === "" ? "no error" : on2d);
const odd = await refusal({ view, depthSlice: -1 });
check("a negative slice", odd !== "", odd === "" ? "no error" : odd);

console.log(failed === 0 ? "PASS" : `FAIL (${failed})`);
