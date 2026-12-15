// Headless stencil mask, in two passes over a depth24plus-stencil8
// target. The first writes 1 into the stencil over the left half and
// stores it. The second loads it, sets the stencil reference to 1 and
// draws a white triangle over everything with the stencil test "equal":
// only the left half turns white.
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
  renderPassSetStencilReference,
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
const stencilFormat = "depth24plus-stencil8";

const adapter = await requestAdapter();
const { device, queue } = await adapterRequestDevice(adapter);

const colour = deviceCreateTexture(device, {
  size: { width: SIZE, height: SIZE },
  format,
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
});
const stencil = deviceCreateTexture(device, {
  size: { width: SIZE, height: SIZE },
  format: stencilFormat,
  usage: GPUTextureUsage.RENDER_ATTACHMENT,
});
const colourView = textureCreateView(colour);
const stencilView = textureCreateView(stencil);

const shader = deviceCreateShaderModule(
  device,
  `
  // The left half of clip space, as two triangles.
  @vertex
  fn vs_mask(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
    var p = array<vec2f, 6>(
      vec2f(-1.0, -1.0), vec2f(0.0, -1.0), vec2f(0.0, 1.0),
      vec2f(-1.0, -1.0), vec2f(0.0, 1.0), vec2f(-1.0, 1.0),
    );
    return vec4f(p[i], 0.0, 1.0);
  }
  // One triangle over all of clip space.
  @vertex
  fn vs_full(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
    var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(p[i], 0.0, 1.0);
  }
  @fragment fn fs_black() -> @location(0) vec4f { return vec4f(0.0, 0.0, 0.0, 1.0); }
  @fragment fn fs_white() -> @location(0) vec4f { return vec4f(1.0, 1.0, 1.0, 1.0); }
`
);

function pipeline(vs: string, fs: string, compare: string, passOp: string) {
  const face = { compare, failOp: "keep", depthFailOp: "keep", passOp };
  return deviceCreateRenderPipeline(device, {
    layout: "auto",
    vertex: { module: shader, entryPoint: vs },
    fragment: { module: shader, entryPoint: fs, targets: [{ format }] },
    primitive: { topology: "triangle-list" },
    depthStencil: {
      format: stencilFormat,
      depthWriteEnabled: false,
      depthCompare: "always",
      stencilFront: face,
      stencilBack: face,
    },
  } as any);
}
// Writes the reference (1) wherever it draws.
const writeMask = pipeline("vs_mask", "fs_black", "always", "replace");
// Draws only where the stencil equals the reference (1).
const throughMask = pipeline("vs_full", "fs_white", "equal", "keep");

const readback = deviceCreateBuffer(device, {
  size: SIZE * SIZE * 4,
  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});

const enc = deviceCreateCommandEncoder(device);
// Pass 1: clear the stencil to 0, write 1 over the left half, store it.
const first = commandEncoderBeginRenderPass(enc, {
  colorAttachments: [
    { view: colourView, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } },
  ],
  depthStencilAttachment: {
    view: stencilView,
    depthClearValue: 1,
    depthLoadOp: "clear",
    depthStoreOp: "store",
    stencilClearValue: 0,
    stencilLoadOp: "clear",
    stencilStoreOp: "store",
  },
});
renderPassSetPipeline(first, writeMask);
renderPassSetStencilReference(first, 1);
renderPassDraw(first, 6);
renderPassEnd(first);
// Pass 2: load the stencil, draw white where it equals 1.
const second = commandEncoderBeginRenderPass(enc, {
  colorAttachments: [{ view: colourView, loadOp: "load", storeOp: "store" }],
  depthStencilAttachment: {
    view: stencilView,
    depthLoadOp: "load",
    depthStoreOp: "store",
    stencilLoadOp: "load",
    stencilStoreOp: "discard",
  },
});
renderPassSetPipeline(second, throughMask);
renderPassSetStencilReference(second, 1);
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
let leftWhite = 0;
let rightBlack = 0;
for (let y = 0; y < SIZE; y++) {
  for (let x = 0; x < SIZE; x++) {
    const r = px[(y * SIZE + x) * 4];
    if (x < SIZE / 2 && r === 255) leftWhite++;
    if (x >= SIZE / 2 && r === 0) rightBlack++;
  }
}
bufferUnmap(readback);

const half = (SIZE * SIZE) / 2;
console.log(`left half white: ${leftWhite}/${half}, right half black: ${rightBlack}/${half}`);
console.log(leftWhite === half && rightBlack === half ? "PASS" : "FAIL");
