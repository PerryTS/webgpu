// Headless pipeline constants: a stage's `constants` give values to the
// shader's `override`s, by name or by `@id`. One compute shader computes
// value * factor + add (+ 100 when `on`), run with its defaults, with all
// three overrides set, and in a pipeline that leaves an override without a
// default unset (a validation error).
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

console.log(failed === 0 ? "PASS" : `FAIL (${failed})`);
