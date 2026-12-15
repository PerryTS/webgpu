// Headless MSAA: draw a triangle at 4 samples a pixel, resolve it into a
// one-sample texture (colorAttachments[].resolveTarget), copy that to a
// buffer and read it back. Inside the triangle the pixels are its colour,
// outside they are the clear colour, and along the slanted edges some
// are in between: that only happens when the samples were resolved.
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
  renderPassDraw,
  renderPassEnd,
  commandEncoderCopyTextureToBuffer,
  commandEncoderFinish,
  queueSubmit,
  bufferMapAsync,
  bufferGetMappedRange,
  bufferUnmap,
} from "@perryts/webgpu";

const SIZE = 64; // 64 * 4 bytes = 256, the row alignment a copy needs
const format = "rgba8unorm";

const adapter = await requestAdapter();
const { device, queue } = await adapterRequestDevice(adapter);

const msaa = deviceCreateTexture(device, {
  size: { width: SIZE, height: SIZE },
  sampleCount: 4,
  format,
  usage: GPUTextureUsage.RENDER_ATTACHMENT,
});
const resolved = deviceCreateTexture(device, {
  size: { width: SIZE, height: SIZE },
  format,
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
});

const shader = deviceCreateShaderModule(
  device,
  `
  @vertex
  fn vs_main(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
    var p = array<vec2f, 3>(vec2f(0.0, 0.8), vec2f(-0.8, -0.8), vec2f(0.8, -0.8));
    return vec4f(p[i], 0.0, 1.0);
  }
  @fragment
  fn fs_main() -> @location(0) vec4f { return vec4f(1.0, 1.0, 1.0, 1.0); }
`
);
const pipeline = deviceCreateRenderPipeline(device, {
  layout: "auto",
  vertex: { module: shader, entryPoint: "vs_main" },
  fragment: { module: shader, entryPoint: "fs_main", targets: [{ format }] },
  primitive: { topology: "triangle-list" },
  multisample: { count: 4 },
});

const readback = deviceCreateBuffer(device, {
  size: SIZE * SIZE * 4,
  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});

const enc = deviceCreateCommandEncoder(device);
const pass = commandEncoderBeginRenderPass(enc, {
  colorAttachments: [
    {
      view: textureCreateView(msaa),
      resolveTarget: textureCreateView(resolved),
      loadOp: "clear",
      storeOp: "discard",
      clearValue: { r: 0, g: 0, b: 0, a: 1 },
    },
  ],
});
renderPassSetPipeline(pass, pipeline);
renderPassDraw(pass, 3);
renderPassEnd(pass);
commandEncoderCopyTextureToBuffer(enc, {
  source: { texture: resolved },
  destination: { buffer: readback, bytesPerRow: SIZE * 4 },
  size: { width: SIZE, height: SIZE },
});
queueSubmit(queue, JSON.stringify([commandEncoderFinish(enc)]));

await bufferMapAsync(readback, GPUMapMode.READ);
const px = bufferGetMappedRange(readback);
let full = 0;
let empty = 0;
let partial = 0;
for (let i = 0; i < SIZE * SIZE; i++) {
  const r = px[i * 4];
  if (r === 255) full++;
  else if (r === 0) empty++;
  else partial++;
}
const centre = px[((SIZE / 2) * SIZE + SIZE / 2) * 4];
const corner = px[0];
bufferUnmap(readback);

console.log(`resolved ${SIZE}x${SIZE}: ${full} full, ${empty} empty, ${partial} partial; centre ${centre}, corner ${corner}`);
const ok = centre === 255 && corner === 0 && full > 0 && empty > 0 && partial > 0;
console.log(ok ? "PASS" : "FAIL");
