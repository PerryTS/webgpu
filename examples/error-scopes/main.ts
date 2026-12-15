// Headless error handling: each case says what WebGPU expects and what
// came back. Exercises error scopes on the JS thread, scopes carried to
// an async pipeline's worker, misuse reported as a validation error, and
// an error no scope catches (reported on the console; the program goes on),
// and async pipeline creation rejecting on a bad shader.
//
// Build with PERRY_FACTS_FAMILY_LINK=0 for now: this program never makes a
// typed array itself (only getMappedRange does, natively), so perry's
// whole-program analysis leaves the typed-array runtime out and the call
// aborts (PerryTS/perry#16897).
import {
  GPUBufferUsage,
  requestAdapter,
  adapterRequestDevice,
  deviceCreateBuffer,
  deviceCreateShaderModule,
  deviceCreateComputePipeline,
  deviceCreateComputePipelineAsync,
  devicePushErrorScope,
  devicePopErrorScope,
  bufferGetMappedRange,
  deviceCreateRenderPipeline,
  renderPipelineGetBindGroupLayout,
  deviceCreateBindGroup,
  deviceCreateCommandEncoder,
  computePassSetPipeline,
  computePassDispatchWorkgroups,
  queueSubmit,
  commandEncoderBeginComputePass,
  computePassEnd,
  commandEncoderCopyBufferToBuffer,
  commandEncoderFinish,
} from "@perryts/webgpu";

const adapter = await requestAdapter();
const { device, queue } = await adapterRequestDevice(adapter);

let failed = 0;
function check(name: string, popped: string, wantError: boolean): void {
  const got = popped !== "";
  const ok = got === wantError;
  if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${got ? popped : "no error"}`);
}

const GOOD = `@compute @workgroup_size(1) fn main() {}`;
const BAD = `@compute @workgroup_size(1) fn main() { let x: u32 = 1.5; }`;

// 1. No error inside a scope.
devicePushErrorScope(device, "validation");
deviceCreateShaderModule(device, GOOD);
check("good shader", await devicePopErrorScope(device), false);

// 2. A bad shader, caught by the scope.
devicePushErrorScope(device, "validation");
const bad = deviceCreateShaderModule(device, BAD);
deviceCreateComputePipeline(device, { layout: "auto", compute: { module: bad } });
check("bad shader", await devicePopErrorScope(device), true);

// 3. The same through createComputePipelineAsync: as the spec says, the
//    promise rejects (a GPUPipelineError) and the scope stays empty.
devicePushErrorScope(device, "validation");
let rejected = "";
try {
  await deviceCreateComputePipelineAsync(device, { layout: "auto", compute: { module: bad } });
} catch (e) {
  rejected = String(e);
}
check("bad shader, async: scope", await devicePopErrorScope(device), false);
if (rejected === "") failed++;
console.log(`${rejected ? "ok  " : "FAIL"} bad shader, async: promise ${rejected ? "rejected" : "resolved"}`);

// 3b. A good async pipeline resolves.
let good = 0;
try {
  good = (await deviceCreateComputePipelineAsync(device, {
    layout: "auto",
    compute: { module: deviceCreateShaderModule(device, GOOD) },
  })) as number;
} catch (e) {
  console.log(`     ${e}`);
}
if (good === 0) failed++;
console.log(`${good ? "ok  " : "FAIL"} good shader, async: ${good ? "resolved" : "rejected"}`);

// 4. Misuse: reading a buffer that is not mapped is a validation error.
const unmapped = deviceCreateBuffer(device, {
  size: 16,
  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
});
devicePushErrorScope(device, "validation");
bufferGetMappedRange(unmapped);
check("getMappedRange when not mapped", await devicePopErrorScope(device), true);

// 4b. A render pipeline's automatic layout: a group the shader leaves out
//     is an empty layout, an index past the limit (4) is a validation error.
const quad = deviceCreateShaderModule(
  device,
  `@vertex fn vs() -> @builtin(position) vec4f { return vec4f(0.0); }
   @fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }`
);
const rp = deviceCreateRenderPipeline(device, {
  layout: "auto",
  vertex: { module: quad, entryPoint: "vs" },
  fragment: { module: quad, entryPoint: "fs", targets: [{ format: "rgba8unorm" }] },
});
devicePushErrorScope(device, "validation");
const unused = renderPipelineGetBindGroupLayout(rp, 1);
check("render getBindGroupLayout(1), unused", await devicePopErrorScope(device), false);
// Compared as a number: after a top-level await, perry reads a native i64
// return as falsy even when it is not 0 (PerryTS/perry#16896).
const hasLayout = (unused as number) !== 0;
if (!hasLayout) failed++;
console.log(`${hasLayout ? "ok  " : "FAIL"} render getBindGroupLayout(1): ${hasLayout ? "a layout" : "no layout"}`);
devicePushErrorScope(device, "validation");
renderPipelineGetBindGroupLayout(rp, 4);
check("render getBindGroupLayout(4), past the limit", await devicePopErrorScope(device), true);

// 4b'. A bind group whose resource is no GPU object is a validation error.
devicePushErrorScope(device, "validation");
deviceCreateBindGroup(device, {
  layout: renderPipelineGetBindGroupLayout(rp, 0),
  entries: [{ binding: 0, resource: 987654 as any }],
});
check("bind group with no such resource", await devicePopErrorScope(device), true);

// 4c. WebGPU locks the encoder while a pass is open: a copy on it then
//     is a validation error, and the encoder is invalid from then on, so
//     its finish is one too and gives no command buffer.
const src = deviceCreateBuffer(device, { size: 16, usage: GPUBufferUsage.COPY_SRC });
const dst = deviceCreateBuffer(device, { size: 16, usage: GPUBufferUsage.COPY_DST });
const locked = deviceCreateCommandEncoder(device);
const open = commandEncoderBeginComputePass(locked);
devicePushErrorScope(device, "validation");
commandEncoderCopyBufferToBuffer(locked, src, 0, dst, 0, 16);
check("copy on a locked encoder", await devicePopErrorScope(device), true);
computePassEnd(open);
devicePushErrorScope(device, "validation");
const finished = commandEncoderFinish(locked);
check("finish after the encoder was misused", await devicePopErrorScope(device), true);
if ((finished as unknown as number) !== 0) failed++;

// 4d. The same calls in order are fine.
const fine = deviceCreateCommandEncoder(device);
devicePushErrorScope(device, "validation");
computePassEnd(commandEncoderBeginComputePass(fine));
commandEncoderCopyBufferToBuffer(fine, src, 0, dst, 0, 16);
const buffer = commandEncoderFinish(fine);
check("pass, then copy, then finish", await devicePopErrorScope(device), false);
if ((buffer as unknown as number) === 0) failed++;

// 4e. A pipeline that failed to build, set in a pass: a validation error,
//     and the command buffer is refused at submit (bgpu #484).
devicePushErrorScope(device, "validation");
const failedPipeline = deviceCreateComputePipeline(device, { layout: "auto", compute: { module: bad } });
await devicePopErrorScope(device);
devicePushErrorScope(device, "validation");
const withFailed = deviceCreateCommandEncoder(device);
const failedPass = commandEncoderBeginComputePass(withFailed);
computePassSetPipeline(failedPass, failedPipeline);
computePassDispatchWorkgroups(failedPass, 1);
computePassEnd(failedPass);
queueSubmit(queue, JSON.stringify([commandEncoderFinish(withFailed)]));
check("set a pipeline that failed to build", await devicePopErrorScope(device), true);

// 5. An error no scope catches: reported on the console, and we go on.
deviceCreateComputePipeline(device, { layout: "auto", compute: { module: bad } });
console.log("     (still running after an uncaptured error)");

console.log(failed === 0 ? "PASS" : `FAIL (${failed})`);
