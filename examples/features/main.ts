// Headless optional features. On a device made without a feature, using
// it is a validation error and the program goes on; a device asked for
// the feature uses it without one. A format name that is no WebGPU
// format is a validation error too, not a silent substitute.
import {
  GPUBufferUsage,
  GPUTextureUsage,
  requestAdapter,
  adapterRequestDevice,
  deviceCreateTexture,
  deviceCreateQuerySet,
  deviceCreateShaderModule,
  deviceCreateRenderPipeline,
  deviceCreateCommandEncoder,
  commandEncoderBeginRenderPass,
  renderPassSetPipeline,
  renderPassDraw,
  renderPassEnd,
  commandEncoderFinish,
  textureCreateView,
  queueSubmit,
  devicePushErrorScope,
  devicePopErrorScope,
} from "@perryts/webgpu";

let failed = 0;
function check(name: string, popped: string, wantError: boolean, mustName: string): void {
  const got = popped !== "";
  const ok = got === wantError && (mustName === "" || popped.indexOf(mustName) >= 0);
  if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${got ? popped : "no error"}`);
}

const adapter = await requestAdapter();
const { device, queue } = await adapterRequestDevice(adapter);

// 1. Compressed and depth32float-stencil8 textures without their features.
devicePushErrorScope(device, "validation");
deviceCreateTexture(device, {
  size: { width: 4, height: 4 },
  format: "bc1-rgba-unorm",
  usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
});
check("bc1 texture without texture-compression-bc", await devicePopErrorScope(device), true, "TEXTURE_COMPRESSION_BC");

devicePushErrorScope(device, "validation");
deviceCreateTexture(device, {
  size: { width: 4, height: 4 },
  format: "depth32float-stencil8",
  usage: GPUTextureUsage.RENDER_ATTACHMENT,
});
check("depth32float-stencil8 without its feature", await devicePopErrorScope(device), true, "DEPTH32FLOAT_STENCIL8");

// 2. A timestamp query set without timestamp-query.
devicePushErrorScope(device, "validation");
deviceCreateQuerySet(device, { type: "timestamp", count: 2 });
check("timestamp query set without timestamp-query", await devicePopErrorScope(device), true, "TIMESTAMP_QUERY");

// 3. unclippedDepth without depth-clip-control: an error at creation, and
//    the pipeline is unbuilt, so setting it is an error too.
const shader = deviceCreateShaderModule(device, `
  @vertex fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
    var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(p[i], 0.5, 1.0);
  }
  @fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }`);
devicePushErrorScope(device, "validation");
const unclipped = deviceCreateRenderPipeline(device, {
  layout: "auto",
  vertex: { module: shader, entryPoint: "vs" },
  fragment: { module: shader, entryPoint: "fs", targets: [{ format: "rgba8unorm" }] },
  primitive: { topology: "triangle-list", unclippedDepth: true },
} as any);
check("unclippedDepth without depth-clip-control", await devicePopErrorScope(device), true, "DEPTH_CLIP_CONTROL");

const target = deviceCreateTexture(device, {
  size: { width: 4, height: 4 },
  format: "rgba8unorm",
  usage: GPUTextureUsage.RENDER_ATTACHMENT,
});
devicePushErrorScope(device, "validation");
const enc = deviceCreateCommandEncoder(device);
const pass = commandEncoderBeginRenderPass(enc, {
  colorAttachments: [{ view: textureCreateView(target), loadOp: "clear", storeOp: "store" }],
});
renderPassSetPipeline(pass, unclipped);
renderPassDraw(pass, 3);
renderPassEnd(pass);
queueSubmit(queue, JSON.stringify([commandEncoderFinish(enc)]));
check("set the unclipped pipeline", await devicePopErrorScope(device), true, "set_pipeline");

// 4. A name that is no format.
devicePushErrorScope(device, "validation");
deviceCreateTexture(device, {
  size: { width: 4, height: 4 },
  format: "rgba9unorm",
  usage: GPUTextureUsage.TEXTURE_BINDING,
} as any);
check("texture with no such format", await devicePopErrorScope(device), true, "rgba9unorm");

devicePushErrorScope(device, "validation");
textureCreateView(target, { format: "rgba9unorm" } as any);
check("view with no such format", await devicePopErrorScope(device), true, "rgba9unorm");

// 5. requestDevice: a name that is no feature rejects.
let rejected = "";
try {
  await adapterRequestDevice(adapter, { requiredFeatures: ["no-such-feature" as any] });
} catch (e) {
  rejected = String(e);
}
if (rejected === "") failed++;
console.log(`${rejected !== "" ? "ok  " : "FAIL"} requestDevice with no such feature: ${rejected !== "" ? rejected : "resolved"}`);

// 6. A device asked for texture-compression-bc uses it without an error.
let bc: any = null;
try {
  bc = await adapterRequestDevice(adapter, { requiredFeatures: ["texture-compression-bc"] });
} catch (e) {
  console.log(`skip bc device: ${String(e)}`);
}
if (bc !== null) {
  devicePushErrorScope(bc.device, "validation");
  deviceCreateTexture(bc.device, {
    size: { width: 4, height: 4 },
    format: "bc1-rgba-unorm",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  check("bc1 texture on a device with texture-compression-bc", await devicePopErrorScope(bc.device), false, "");
}

console.log(failed === 0 ? "PASS" : `FAIL (${failed})`);
