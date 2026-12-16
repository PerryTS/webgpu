// Headless shadow-map sampling: a depth texture written in one pass and
// read in the next through a comparison sampler (textureSampleCompare), as
// a shadow map is.
//   Pass 1: depth cleared to 1; a near rectangle (z 0.3) over the left half
//           writes its depth. No colour target.
//   Pass 2: a full-screen triangle compares 0.5 against the stored depth
//           with "less-equal": 0.5 <= 0.3 fails on the left (0), 0.5 < 1 passes on
//           the right (255).
// Run twice: with the pipeline's own ("auto") layout, and with an explicit
// layout (sampleType "depth", sampler type "comparison"), once for each of
// depth32float and depth24plus.
import {
  GPUBufferUsage,
  GPUMapMode,
  GPUShaderStage,
  GPUTextureUsage,
  requestAdapter,
  adapterRequestDevice,
  deviceCreateBuffer,
  deviceCreateTexture,
  deviceCreateSampler,
  deviceCreateShaderModule,
  deviceCreateBindGroupLayout,
  deviceCreatePipelineLayout,
  deviceCreateRenderPipeline,
  renderPipelineGetBindGroupLayout,
  deviceCreateBindGroup,
  renderPassSetBindGroup,
  devicePushErrorScope,
  devicePopErrorScope,
  textureCreateView,
  deviceCreateCommandEncoder,
  commandEncoderBeginRenderPass,
  renderPassSetPipeline,
  renderPassSetViewport,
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

const adapter = await requestAdapter();
const { device, queue } = await adapterRequestDevice(adapter);

const shader = deviceCreateShaderModule(
  device,
  `
  @vertex
  fn near_left(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
    var p = array<vec2f, 6>(
      vec2f(-1.0, -1.0), vec2f(0.0, -1.0), vec2f(0.0, 1.0),
      vec2f(-1.0, -1.0), vec2f(0.0, 1.0), vec2f(-1.0, 1.0),
    );
    return vec4f(p[i], 0.3, 1.0);
  }
  // The same rectangle wound clockwise, for a pipeline whose front face is "cw".
  @vertex
  fn near_left_cw(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
    var p = array<vec2f, 6>(
      vec2f(-1.0, -1.0), vec2f(0.0, 1.0), vec2f(0.0, -1.0),
      vec2f(-1.0, -1.0), vec2f(-1.0, 1.0), vec2f(0.0, 1.0),
    );
    return vec4f(p[i], 0.3, 1.0);
  }
  @vertex
  fn full(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
    var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(p[i], 0.0, 1.0);
  }
  @group(0) @binding(0) var shadow_map : texture_depth_2d;
  @group(0) @binding(1) var shadow_sampler : sampler_comparison;
  @fragment fn lit(@builtin(position) at : vec4f) -> @location(0) vec4f {
    let uv = at.xy / ${SIZE}.0;
    let s = textureSampleCompare(shadow_map, shadow_sampler, uv, 0.5);
    return vec4f(s, s, s, 1.0);
  }
`
);

let failed = 0;
// cw: the shadow pipeline culls back faces with front face "cw", and its
// pass sets a viewport, as three.js does. interleaved: the shadow pass is
// recorded and submitted on a second encoder while the main pass is open.
async function run(name: string, depthFormat: string, explicit: boolean, cw = false, interleaved = false): Promise<void> {
  devicePushErrorScope(device, "validation");
  const colour = deviceCreateTexture(device, {
    size: { width: SIZE, height: SIZE },
    format,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const depth = deviceCreateTexture(device, {
    size: { width: SIZE, height: SIZE },
    format: depthFormat as any,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  const depthView = textureCreateView(depth);

  const writing = deviceCreateRenderPipeline(device, {
    layout: "auto",
    vertex: { module: shader, entryPoint: cw ? "near_left_cw" : "near_left" },
    primitive: cw ? { topology: "triangle-list", frontFace: "cw", cullMode: "back" } : { topology: "triangle-list" },
    depthStencil: { format: depthFormat, depthWriteEnabled: true, depthCompare: "less-equal" },
  } as any);

  let groupLayout;
  let layout: any = "auto";
  if (explicit) {
    groupLayout = deviceCreateBindGroupLayout(device, {
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "depth" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "comparison" } },
      ],
    } as any);
    layout = deviceCreatePipelineLayout(device, { bindGroupLayouts: [groupLayout] });
  }
  const reading = deviceCreateRenderPipeline(device, {
    layout,
    vertex: { module: shader, entryPoint: "full" },
    fragment: { module: shader, entryPoint: "lit", targets: [{ format }] },
    primitive: { topology: "triangle-list" },
  } as any);
  const readback = deviceCreateBuffer(device, {
    size: SIZE * SIZE * 4,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });

  const enc = deviceCreateCommandEncoder(device);
  const shadowEnc = interleaved ? deviceCreateCommandEncoder(device) : enc;
  const mainTargets = {
    colorAttachments: [
      { view: textureCreateView(colour), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 1, a: 1 } },
    ],
  } as any;
  let second: any;
  if (interleaved) second = commandEncoderBeginRenderPass(enc, mainTargets);

  const first = commandEncoderBeginRenderPass(shadowEnc, {
    colorAttachments: [],
    depthStencilAttachment: { view: depthView, depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
  });
  renderPassSetPipeline(first, writing);
  // The whole target, given explicitly: a viewport that arrives wrong draws nothing.
  if (cw) renderPassSetViewport(first, 0, 0, SIZE, SIZE, 0, 1);
  renderPassDraw(first, 6);
  renderPassEnd(first);
  if (interleaved) queueSubmit(queue, JSON.stringify([commandEncoderFinish(shadowEnc)]));

  if (!interleaved) second = commandEncoderBeginRenderPass(enc, mainTargets);
  // A view of its own for sampling, made after the shadow pass.
  const group = deviceCreateBindGroup(device, {
    layout: explicit ? groupLayout : renderPipelineGetBindGroupLayout(reading, 0),
    entries: [
      { binding: 0, resource: textureCreateView(depth, { dimension: "2d", aspect: "all" } as any) },
      { binding: 1, resource: deviceCreateSampler(device, { compare: "less-equal", magFilter: "linear", minFilter: "linear" }) },
    ],
  } as any);
  renderPassSetPipeline(second, reading);
  renderPassSetBindGroup(second, 0, group);
  renderPassDraw(second, 3);
  renderPassEnd(second);

  commandEncoderCopyTextureToBuffer(enc, {
    source: { texture: colour },
    destination: { buffer: readback, bytesPerRow: SIZE * 4 },
    size: { width: SIZE, height: SIZE },
  });
  queueSubmit(queue, JSON.stringify([commandEncoderFinish(enc)]));
  const error = await devicePopErrorScope(device);

  await bufferMapAsync(readback, GPUMapMode.READ);
  const px = bufferGetMappedRange(readback);
  // Columns next to the edge are left out: a linear comparison blends there.
  let left = 0;
  let right = 0;
  let counted = 0;
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      if (x >= SIZE / 2 - 1 && x <= SIZE / 2) continue;
      const i = (y * SIZE + x) * 4;
      if (x < SIZE / 2) {
        counted++;
        if (px[i] === 0 && px[i + 2] === 0) left++;
      } else if (px[i] === 255 && px[i + 2] === 255) right++;
    }
  }
  const mid = (SIZE / 2) * SIZE;
  const sample = [px[(mid + 8) * 4], px[(mid + 56) * 4]];
  bufferUnmap(readback);
  const ok = error === "" && left === counted && right === counted;
  if (!ok) failed++;
  console.log(
    `${ok ? "ok  " : "FAIL"} ${name}: shadowed left ${left}/${counted} (value ${sample[0]}), lit right ${right}/${counted} (value ${sample[1]})${error === "" ? "" : "; " + error}`
  );
}

await run("depth32float, auto layout", "depth32float", false);
await run("depth32float, explicit layout", "depth32float", true);
await run("depth24plus, auto layout", "depth24plus", false);
await run("depth24plus, explicit layout", "depth24plus", true);
await run("depth24plus, front face cw, culled, viewport", "depth24plus", true, true);
await run("depth24plus, shadow pass submitted inside the main pass", "depth24plus", true, true, true);
await run("depth32float, shadow pass submitted inside the main pass", "depth32float", false, false, true);
console.log(failed === 0 ? "PASS" : `FAIL (${failed})`);
