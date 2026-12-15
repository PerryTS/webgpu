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

// 6. Every core format makes a texture without any feature.
const CORE = [
  "r8unorm", "r8snorm", "r8uint", "r8sint", "r16uint", "r16sint", "r16float",
  "rg8unorm", "rg8snorm", "rg8uint", "rg8sint", "r32uint", "r32sint", "r32float",
  "rg16uint", "rg16sint", "rg16float", "rgba8unorm", "rgba8unorm-srgb", "rgba8snorm",
  "rgba8uint", "rgba8sint", "bgra8unorm", "bgra8unorm-srgb", "rgb9e5ufloat",
  "rgb10a2uint", "rgb10a2unorm", "rg11b10ufloat", "rg32uint", "rg32sint", "rg32float",
  "rgba16uint", "rgba16sint", "rgba16float", "rgba32uint", "rgba32sint", "rgba32float",
  "stencil8", "depth16unorm", "depth24plus", "depth24plus-stencil8", "depth32float",
];
function sweep(dev: any, formats: string[], what: string): Promise<void> {
  return (async () => {
    let bad = 0;
    for (const format of formats) {
      devicePushErrorScope(dev, "validation");
      deviceCreateTexture(dev, {
        size: { width: 4, height: 4 },
        format,
        usage: GPUTextureUsage.TEXTURE_BINDING,
      } as any);
      const popped = await devicePopErrorScope(dev);
      if (popped !== "") {
        bad++;
        console.log(`FAIL ${format}: ${popped}`);
      }
    }
    if (bad > 0) failed++;
    console.log(`${bad === 0 ? "ok  " : "FAIL"} ${what}: ${formats.length - bad}/${formats.length} without an error`);
  })();
}
await sweep(device, CORE, "core formats");

// 7. A device asked for a compression feature makes all of its formats.
const ASTC_BLOCKS = ["4x4", "5x4", "5x5", "6x5", "6x6", "8x5", "8x6", "8x8", "10x5", "10x6", "10x8", "10x10", "12x10", "12x12"];
const astc: string[] = [];
for (const b of ASTC_BLOCKS) {
  astc.push(`astc-${b}-unorm`);
  astc.push(`astc-${b}-unorm-srgb`);
}
const COMPRESSED: [string, string[]][] = [
  ["texture-compression-bc", [
    "bc1-rgba-unorm", "bc1-rgba-unorm-srgb", "bc2-rgba-unorm", "bc2-rgba-unorm-srgb",
    "bc3-rgba-unorm", "bc3-rgba-unorm-srgb", "bc4-r-unorm", "bc4-r-snorm", "bc5-rg-unorm",
    "bc5-rg-snorm", "bc6h-rgb-ufloat", "bc6h-rgb-float", "bc7-rgba-unorm", "bc7-rgba-unorm-srgb",
  ]],
  ["texture-compression-etc2", [
    "etc2-rgb8unorm", "etc2-rgb8unorm-srgb", "etc2-rgb8a1unorm", "etc2-rgb8a1unorm-srgb",
    "etc2-rgba8unorm", "etc2-rgba8unorm-srgb", "eac-r11unorm", "eac-r11snorm",
    "eac-rg11unorm", "eac-rg11snorm",
  ]],
  ["texture-compression-astc", astc],
];
for (const [feature, formats] of COMPRESSED) {
  let withFeature: any = null;
  try {
    withFeature = await adapterRequestDevice(adapter, { requiredFeatures: [feature as any] });
  } catch (e) {
    console.log(`skip ${feature}: ${String(e)}`);
  }
  if (withFeature !== null) await sweep(withFeature.device, formats, `${feature} formats`);
}

// 8. depth32float-stencil8 with its feature.
let d32s8: any = null;
try {
  d32s8 = await adapterRequestDevice(adapter, { requiredFeatures: ["depth32float-stencil8"] });
} catch (e) {
  console.log(`skip depth32float-stencil8: ${String(e)}`);
}
if (d32s8 !== null) await sweep(d32s8.device, ["depth32float-stencil8"], "depth32float-stencil8 with its feature");

console.log(failed === 0 ? "PASS" : `FAIL (${failed})`);
