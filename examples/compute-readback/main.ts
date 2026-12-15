// Headless compute: double 64 numbers on the GPU and read them back.
// Exercises a compute pass, a copy, a MAP_READ buffer's mapAsync /
// getMappedRange / unmap, and a buffer mapped at creation.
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
} from "@perryts/webgpu";

const COUNT = 64;
const BYTES = COUNT * 4;

const adapter = await requestAdapter();
const { device, queue } = await adapterRequestDevice(adapter);

// Input: 0, 1, 2, … as little-endian u32.
const input = new Uint8Array(BYTES);
for (let i = 0; i < COUNT; i++) {
  input[i * 4] = i & 0xff;
  input[i * 4 + 1] = (i >> 8) & 0xff;
}

const data = deviceCreateBuffer(device, {
  size: BYTES,
  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
});
const readback = deviceCreateBuffer(device, {
  size: BYTES,
  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});
queueWriteBuffer(queue, data, 0, input);

const shader = deviceCreateShaderModule(
  device,
  `
  @group(0) @binding(0) var<storage, read_write> values: array<u32>;
  @compute @workgroup_size(64)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    values[id.x] = values[id.x] * 2u;
  }
`
);
const pipeline = deviceCreateComputePipeline(device, {
  layout: "auto",
  compute: { module: shader },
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

await bufferMapAsync(readback, GPUMapMode.READ);
const out = bufferGetMappedRange(readback);
let wrong = 0;
for (let i = 0; i < COUNT; i++) {
  const v = out[i * 4] | (out[i * 4 + 1] << 8) | (out[i * 4 + 2] << 16);
  if (v !== i * 2) wrong++;
}
bufferUnmap(readback);
console.log(`compute readback: ${COUNT - wrong}/${COUNT} correct (last = ${out[(COUNT - 1) * 4] | (out[(COUNT - 1) * 4 + 1] << 8)})`);

// A buffer mapped at creation: creating it must not fail, and the
// GPU-visible copy of its (zeroed) contents must read back.
const atCreation = deviceCreateBuffer(device, {
  size: 16,
  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  mappedAtCreation: true,
});
console.log(`mappedAtCreation: handle ${atCreation}`);
const first = bufferGetMappedRange(atCreation);
console.log(`mappedAtCreation: ${first.length} bytes mapped`);
bufferUnmap(atCreation);
console.log(wrong === 0 && (atCreation as number) !== 0 ? "PASS" : "FAIL");
