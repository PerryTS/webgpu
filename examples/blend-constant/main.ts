// Headless blend constant. The pipeline blends as source * constant (the
// destination is dropped), and draws white over the whole target.
//   Pass 1, left half:  setBlendConstant(0.25, 0.5, 0.75)  -> 64, 128, 191
//   Pass 2, right half: no setBlendConstant -> the constant is 0 at the
//                       start of each pass, as WebGPU says -> 0, 0, 0
// The target starts grey (128), so a draw that did not happen shows.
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
  textureCreateView,
  deviceCreateCommandEncoder,
  commandEncoderBeginRenderPass,
  renderPassSetPipeline,
  renderPassSetBlendConstant,
  renderPassSetScissorRect,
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
const HALF = SIZE / 2;
const format = "rgba8unorm";

const adapter = await requestAdapter();
const { device, queue } = await adapterRequestDevice(adapter);

const colour = deviceCreateTexture(device, {
  size: { width: SIZE, height: SIZE },
  format,
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
});
const view = textureCreateView(colour);

const shader = deviceCreateShaderModule(
  device,
  `
  @vertex
  fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
    var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(p[i], 0.0, 1.0);
  }
  @fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }
`
);
const byConstant = { srcFactor: "constant", dstFactor: "zero", operation: "add" };
const pipeline = deviceCreateRenderPipeline(device, {
  layout: "auto",
  vertex: { module: shader, entryPoint: "vs" },
  fragment: {
    module: shader,
    entryPoint: "fs",
    targets: [{ format, blend: { color: byConstant, alpha: byConstant } }],
  },
  primitive: { topology: "triangle-list" },
} as any);

const readback = deviceCreateBuffer(device, {
  size: SIZE * SIZE * 4,
  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});

const enc = deviceCreateCommandEncoder(device);
const first = commandEncoderBeginRenderPass(enc, {
  colorAttachments: [
    { view, loadOp: "clear", storeOp: "store", clearValue: { r: 0.5, g: 0.5, b: 0.5, a: 1 } },
  ],
});
renderPassSetPipeline(first, pipeline);
renderPassSetBlendConstant(first, 0.25, 0.5, 0.75, 1.0);
renderPassSetScissorRect(first, 0, 0, HALF, SIZE);
renderPassDraw(first, 3);
renderPassEnd(first);

const second = commandEncoderBeginRenderPass(enc, {
  colorAttachments: [{ view, loadOp: "load", storeOp: "store" }],
});
renderPassSetPipeline(second, pipeline);
renderPassSetScissorRect(second, HALF, 0, HALF, SIZE);
renderPassDraw(second, 3);
renderPassEnd(second);

commandEncoderCopyTextureToBuffer(enc, {
  source: { texture: colour },
  destination: { buffer: readback, bytesPerRow: SIZE * 4 },
  size: { width: SIZE, height: SIZE },
});
queueSubmit(queue, JSON.stringify([commandEncoderFinish(enc)]));

await bufferMapAsync(readback, GPUMapMode.READ);
const px = bufferGetMappedRange(readback);
function at(x: number, y: number): number[] {
  const i = (y * SIZE + x) * 4;
  return [px[i], px[i + 1], px[i + 2]];
}
// Allow one step of rounding.
function near(got: number[], want: number[]): boolean {
  for (let c = 0; c < 3; c++) if (Math.abs(got[c] - want[c]) > 1) return false;
  return true;
}
let leftOk = 0;
let rightOk = 0;
for (let y = 0; y < SIZE; y++) {
  for (let x = 0; x < SIZE; x++) {
    if (x < HALF && near(at(x, y), [64, 128, 191])) leftOk++;
    if (x >= HALF && near(at(x, y), [0, 0, 0])) rightOk++;
  }
}
const left = at(HALF / 2, HALF);
const right = at(HALF + HALF / 2, HALF);
bufferUnmap(readback);

const half = SIZE * HALF;
console.log(`left (constant set): ${left.join(",")}, ${leftOk}/${half}; right (constant reset): ${right.join(",")}, ${rightOk}/${half}`);
console.log(leftOk === half && rightOk === half ? "PASS" : "FAIL");
