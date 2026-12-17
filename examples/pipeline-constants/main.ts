// Headless pipeline constants: a stage's `constants` give values to the
// shader's `override`s, by name or by `@id`. One compute shader computes
// value * factor + add (+ 100 when `on`), run with its defaults, with all
// three overrides set, and in a pipeline that leaves an override without a
// default unset (a validation error). A render pipeline sets one override
// in its vertex stage (how wide the quad is) and two in its fragment stage
// (the colour).
import {
  GPUBufferUsage,
  GPUMapMode,
  requestAdapter,
  adapterRequestDevice,
  deviceCreateBuffer,
  deviceCreateShaderModule,
  deviceCreateComputePipeline,
  computePipelineGetBindGroupLayout,
  deviceCreateBindGroup,
  deviceCreateCommandEncoder,
  commandEncoderBeginComputePass,
  computePassSetPipeline,
  computePassSetBindGroup,
  computePassDispatchWorkgroups,
  computePassEnd,
  commandEncoderCopyBufferToBuffer,
  commandEncoderFinish,
  queueWriteBuffer,
  queueSubmit,
  bufferMapAsync,
  bufferGetMappedRange,
  bufferUnmap,
  devicePushErrorScope,
  devicePopErrorScope,
  GPUTextureUsage,
  deviceCreateTexture,
  textureCreateView,
  deviceCreateRenderPipeline,
  commandEncoderBeginRenderPass,
  renderPassSetPipeline,
  renderPassDraw,
  renderPassEnd,
  commandEncoderCopyTextureToBuffer,
} from "@perryts/webgpu";

const COUNT = 64;
const BYTES = COUNT * 4;

const adapter = await requestAdapter();
const { device, queue } = await adapterRequestDevice(adapter);

const input = new Uint8Array(BYTES);
for (let i = 0; i < COUNT; i++) input[i * 4] = i;

const data = deviceCreateBuffer(device, {
  size: BYTES,
  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
});
const readback = deviceCreateBuffer(device, {
  size: BYTES,
  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});

const shader = deviceCreateShaderModule(
  device,
  `
  override factor: u32 = 2u;
  @id(7) override add: u32 = 0u;
  override on: bool = false;
  @group(0) @binding(0) var<storage, read_write> values: array<u32>;
  @compute @workgroup_size(64)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    var v = values[id.x] * factor + add;
    if (on) { v = v + 100u; }
    values[id.x] = v;
  }
`
);

let failed = 0;
function check(name: string, ok: boolean, detail: string): void {
  if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${detail}`);
}

// Runs the shader over 0..63 with these constants; how many of the 64
// results equal expected(i).
async function run(constants: Record<string, number | boolean> | undefined, expected: (i: number) => number): Promise<string> {
  devicePushErrorScope(device, "validation");
  queueWriteBuffer(queue, data, 0, input);
  const pipeline = deviceCreateComputePipeline(device, {
    layout: "auto",
    compute: constants === undefined ? { module: shader } : { module: shader, constants },
  });
  const group = deviceCreateBindGroup(device, {
    layout: computePipelineGetBindGroupLayout(pipeline, 0),
    entries: [{ binding: 0, resource: { buffer: data } }],
  });
  const enc = deviceCreateCommandEncoder(device);
  const pass = commandEncoderBeginComputePass(enc);
  computePassSetPipeline(pass, pipeline);
  computePassSetBindGroup(pass, 0, group);
  computePassDispatchWorkgroups(pass, 1);
  computePassEnd(pass);
  commandEncoderCopyBufferToBuffer(enc, data, 0, readback, 0, BYTES);
  queueSubmit(queue, JSON.stringify([commandEncoderFinish(enc)]));
  const error = await devicePopErrorScope(device);
  if (error !== "") return error;
  await bufferMapAsync(readback, GPUMapMode.READ);
  const out = bufferGetMappedRange(readback);
  let right = 0;
  for (let i = 0; i < COUNT; i++) {
    const v = out[i * 4] | (out[i * 4 + 1] << 8) | (out[i * 4 + 2] << 16);
    if (v === expected(i)) right++;
  }
  bufferUnmap(readback);
  return `${right}/${COUNT}`;
}

const defaults = await run(undefined, (i) => i * 2);
check("no constants: the shader's defaults", defaults === "64/64", defaults);
const byName = await run({ factor: 3 }, (i) => i * 3);
check("a constant by name", byName === "64/64", byName);
const all = await run({ factor: 3, "7": 5, on: true }, (i) => i * 3 + 5 + 100);
check("by name, by @id, and a boolean", all === "64/64", all);
const off = await run({ factor: 4, on: false }, (i) => i * 4);
check("a boolean set false", off === "64/64", off);

// A render pipeline: the vertex stage's `width` says how much of the
// target a quad covers from the left; the fragment stage's `red` and
// `green` say its colour. Defaults would give a full-width red quad; the
// constants give a half-width green one on the blue clear colour.
const SIZE = 64;
const drawShader = deviceCreateShaderModule(
  device,
  `
  override width: f32 = 1.0;
  override red: bool = true;
  override green: f32 = 0.0;
  @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let corners = array<vec2f, 6>(vec2f(0, 0), vec2f(1, 0), vec2f(1, 1), vec2f(0, 0), vec2f(1, 1), vec2f(0, 1));
    let c = corners[i];
    return vec4f(-1.0 + 2.0 * width * c.x, -1.0 + 2.0 * c.y, 0.0, 1.0);
  }
  @fragment fn fs() -> @location(0) vec4f {
    return vec4f(select(0.0, 1.0, red), green, 0.0, 1.0);
  }
`
);
const colour = deviceCreateTexture(device, {
  size: { width: SIZE, height: SIZE },
  format: "rgba8unorm",
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
});
const pixelsOut = deviceCreateBuffer(device, { size: SIZE * SIZE * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
devicePushErrorScope(device, "validation");
const drawPipeline = deviceCreateRenderPipeline(device, {
  layout: "auto",
  vertex: { module: drawShader, entryPoint: "vs", constants: { width: 0.5 } },
  fragment: { module: drawShader, entryPoint: "fs", constants: { red: false, green: 1 }, targets: [{ format: "rgba8unorm" }] },
  primitive: { topology: "triangle-list" },
});
const drawEnc = deviceCreateCommandEncoder(device);
const drawPass = commandEncoderBeginRenderPass(drawEnc, {
  colorAttachments: [
    { view: textureCreateView(colour), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 1, a: 1 } },
  ],
});
renderPassSetPipeline(drawPass, drawPipeline);
renderPassDraw(drawPass, 6);
renderPassEnd(drawPass);
commandEncoderCopyTextureToBuffer(drawEnc, {
  source: { texture: colour },
  destination: { buffer: pixelsOut, bytesPerRow: SIZE * 4 },
  size: { width: SIZE, height: SIZE },
});
queueSubmit(queue, JSON.stringify([commandEncoderFinish(drawEnc)]));
const drawError = await devicePopErrorScope(device);
check("render pipeline with constants", drawError === "", drawError === "" ? "no error" : drawError);
await bufferMapAsync(pixelsOut, GPUMapMode.READ);
const px = bufferGetMappedRange(pixelsOut);
let left = 0;
let right = 0;
for (let y = 0; y < SIZE; y++) {
  for (let x = 0; x < SIZE; x++) {
    const i = (y * SIZE + x) * 4;
    if (x < SIZE / 2 && px[i] === 0 && px[i + 1] === 255 && px[i + 2] === 0) left++;
    if (x >= SIZE / 2 && px[i] === 0 && px[i + 1] === 0 && px[i + 2] === 255) right++;
  }
}
bufferUnmap(pixelsOut);
const half = (SIZE * SIZE) / 2;
check("vertex constant: the quad is half as wide", right === half, `${right}/${half} right of it still the clear colour`);
check("fragment constants: the quad is green", left === half, `${left}/${half}`);

// An override without a default must be given a value.
const needy = deviceCreateShaderModule(
  device,
  `
  override count: u32;
  @group(0) @binding(0) var<storage, read_write> values: array<u32>;
  @compute @workgroup_size(64)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    values[id.x] = count;
  }
`
);
devicePushErrorScope(device, "validation");
deviceCreateComputePipeline(device, { layout: "auto", compute: { module: needy } });
const unset = await devicePopErrorScope(device);
check("an override with no default and no constant", unset !== "", unset === "" ? "no error" : unset);

// A constant that is no finite number is refused, not replaced by the
// shader's default; an undefined one counts as absent.
async function refusal(constants: any): Promise<string> {
  devicePushErrorScope(device, "validation");
  deviceCreateComputePipeline(device, { layout: "auto", compute: { module: shader, constants } });
  return await devicePopErrorScope(device);
}
const nan = await refusal({ factor: NaN });
check("a NaN constant", nan.includes("factor"), nan === "" ? "no error" : nan);
const infinite = await refusal({ factor: Infinity });
check("an infinite constant", infinite.includes("factor"), infinite === "" ? "no error" : infinite);
const absent = await run({ factor: undefined, "7": 1 } as any, (i) => i * 2 + 1);
check("an undefined constant", absent === "64/64", absent);

console.log(failed === 0 ? "PASS" : `FAIL (${failed})`);
