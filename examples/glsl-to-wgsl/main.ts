// WebGL 2 shaders (GLSL ES 3.00) drawn with WebGPU through glslToWgsl.
// The translated program follows WebGL's conventions:
//   - a triangle over the lower left half lands in the rows WebGL puts at the
//     bottom (rows are kept in WebGL's order: row 0 at the bottom);
//   - depth -1..1 maps to 0..1: a draw at z = -0.5 is in front of one at
//     z = 0.5 (untranslated, WebGPU would clip it);
//   - the front face is swapped with the rows: culling back faces keeps
//     WebGL's front faces;
//   - uniforms (a vec4 and a bool) sit at the offsets it reports;
//   - an 8-pixel point is drawn as a quad, with gl_PointCoord from its top
//     left (0, 0) to its bottom right (1, 1).
import {
  GPUBufferUsage,
  GPUMapMode,
  GPUTextureUsage,
  requestAdapter,
  adapterRequestDevice,
  deviceCreateBuffer,
  deviceCreateTexture,
  deviceCreateSampler,
  deviceCreateShaderModule,
  deviceCreateRenderPipeline,
  renderPipelineGetBindGroupLayout,
  deviceCreateBindGroup,
  textureCreateView,
  deviceCreateCommandEncoder,
  commandEncoderBeginRenderPass,
  renderPassSetPipeline,
  renderPassSetBindGroup,
  renderPassSetVertexBuffer,
  renderPassDraw,
  renderPassEnd,
  commandEncoderCopyTextureToBuffer,
  commandEncoderFinish,
  queueWriteBuffer,
  queueWriteTexture,
  queueSubmit,
  bufferMapAsync,
  bufferGetMappedRange,
  bufferUnmap,
  devicePushErrorScope,
  devicePopErrorScope,
  glslToWgsl,
} from "@perryts/webgpu";

const SIZE = 64;
let failed = 0;
function check(name: string, ok: boolean, detail: string): void {
  if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${detail}`);
}

const VS = `#version 300 es
precision highp float;
in vec2 position;
uniform float depth;
uniform float size;
void main() {
  gl_PointSize = size;
  gl_Position = vec4(position, depth, 1.0);
}`;
const FS = `#version 300 es
precision mediump float;
uniform vec4 tint;
uniform bool usePointCoord;
uniform sampler2D map;
out vec4 color;
void main() {
  color = usePointCoord ? vec4(gl_PointCoord, 0.0, 1.0) : texture(map, vec2(0.5)) * tint;
}`;

const adapter = await requestAdapter();
const { device, queue } = await adapterRequestDevice(adapter);
devicePushErrorScope(device, "validation");

const tri = JSON.parse(glslToWgsl(VS, FS, 0));
const pts = JSON.parse(glslToWgsl(VS, FS, 1));
check("translated", tri.error === undefined && pts.error === undefined, tri.error ?? pts.error ?? "both");
const offset = (t: any, name: string): number => t.uniforms.find((u: any) => u.name === name).offset;

const format = "rgba8unorm";
const target = deviceCreateTexture(device, {
  size: { width: SIZE, height: SIZE },
  format,
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
});
const depthTex = deviceCreateTexture(device, {
  size: { width: SIZE, height: SIZE },
  format: "depth24plus",
  usage: GPUTextureUsage.RENDER_ATTACHMENT,
});
const white = deviceCreateTexture(device, {
  size: { width: 1, height: 1 },
  format,
  usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
});
queueWriteTexture(
  queue,
  { destination: { texture: white }, dataLayout: { bytesPerRow: 4 }, size: { width: 1, height: 1 } },
  new Uint8Array([255, 255, 255, 255])
);
const sampler = deviceCreateSampler(device, {});

function pipeline(t: any, points: boolean): any {
  const vs = deviceCreateShaderModule(device, t.vertex);
  const fs = deviceCreateShaderModule(device, t.fragment);
  const location = t.attributes.find((a: any) => a.name === "position").location;
  return deviceCreateRenderPipeline(device, {
    layout: "auto",
    vertex: {
      module: vs,
      entryPoint: "main",
      buffers: [{ arrayStride: 8, stepMode: points ? "instance" : "vertex", attributes: [{ format: "float32x2", offset: 0, shaderLocation: location }] }],
    },
    fragment: { module: fs, entryPoint: "main", targets: [{ format }] },
    primitive: { topology: "triangle-list", frontFace: "cw", cullMode: "back" },
    depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
  } as any);
}

// One uniform buffer per draw, laid out as the translation says.
function uniforms(t: any, values: { depth: number; size: number; tint: number[]; usePointCoord: boolean }, viewport: boolean): any {
  const data = new Float32Array(t.uniformSize / 4);
  const ints = new Int32Array(data.buffer);
  if (viewport) {
    data[t.pointViewportOffset / 4] = SIZE;
    data[t.pointViewportOffset / 4 + 1] = SIZE;
  }
  data[offset(t, "depth") / 4] = values.depth;
  data[offset(t, "size") / 4] = values.size;
  for (let i = 0; i < 4; i++) data[offset(t, "tint") / 4 + i] = values.tint[i];
  ints[offset(t, "usePointCoord") / 4] = values.usePointCoord ? 1 : 0;
  const buf = deviceCreateBuffer(device, { size: t.uniformSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  queueWriteBuffer(queue, buf, 0, new Uint8Array(data.buffer));
  return buf;
}

function bindings(t: any, pipe: any, buf: any): any {
  const map = t.textures.find((x: any) => x.name === "map");
  return deviceCreateBindGroup(device, {
    layout: renderPipelineGetBindGroupLayout(pipe, 0),
    entries: [
      { binding: 0, resource: { buffer: buf } },
      { binding: map.textureBinding, resource: textureCreateView(white) },
      { binding: map.samplerBinding, resource: sampler },
    ],
  });
}

function vertices(list: number[]): any {
  const b = deviceCreateBuffer(device, { size: list.length * 4, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  queueWriteBuffer(queue, b, 0, new Uint8Array(new Float32Array(list).buffer));
  return b;
}

const triPipe = pipeline(tri, false);
const ptsPipe = pipeline(pts, true);
// Counter-clockwise in WebGL: its front face. The lower left half.
const lowerLeft = vertices([-1, -1, 1, -1, -1, 1]);
// A clockwise copy: a back face, culled.
const backFace = vertices([-1, -1, -1, 1, 1, -1]);
// The right half, over the lower left triangle's corner.
const rightHalf = vertices([0, -1, 1, -1, 0, 1, 0, 1, 1, -1, 1, 1]);
// One point in the upper right quarter, centred on pixel (48, 48) counting from the bottom.
const point = vertices([0.5, 0.5]);

const red = uniforms(tri, { depth: 0.5, size: 1, tint: [1, 0, 0, 1], usePointCoord: false }, false);
const green = uniforms(tri, { depth: -0.5, size: 1, tint: [0, 1, 0, 1], usePointCoord: false }, false);
const blue = uniforms(tri, { depth: 0.9, size: 1, tint: [0, 0, 1, 1], usePointCoord: false }, false);
const sprite = uniforms(pts, { depth: -0.9, size: 8, tint: [0, 0, 0, 1], usePointCoord: true }, true);

const enc = deviceCreateCommandEncoder(device);
const pass = commandEncoderBeginRenderPass(enc, {
  colorAttachments: [{ view: textureCreateView(target), loadOp: "clear", storeOp: "store", clearValue: { r: 0.25, g: 0.25, b: 0.25, a: 1 } }],
  depthStencilAttachment: { view: textureCreateView(depthTex), depthLoadOp: "clear", depthStoreOp: "store", depthClearValue: 1 },
});
renderPassSetPipeline(pass, triPipe);
// Red lower left at z 0.5, green right half in front at z -0.5, then a blue back face that must be culled.
renderPassSetBindGroup(pass, 0, bindings(tri, triPipe, red));
renderPassSetVertexBuffer(pass, 0, lowerLeft);
renderPassDraw(pass, 3);
renderPassSetBindGroup(pass, 0, bindings(tri, triPipe, green));
renderPassSetVertexBuffer(pass, 0, rightHalf);
renderPassDraw(pass, 6);
renderPassSetBindGroup(pass, 0, bindings(tri, triPipe, blue));
renderPassSetVertexBuffer(pass, 0, backFace);
renderPassDraw(pass, 3);
renderPassSetPipeline(pass, ptsPipe);
renderPassSetBindGroup(pass, 0, bindings(pts, ptsPipe, sprite));
renderPassSetVertexBuffer(pass, 0, point);
renderPassDraw(pass, 6, 1);
renderPassEnd(pass);

const readback = deviceCreateBuffer(device, { size: SIZE * SIZE * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
commandEncoderCopyTextureToBuffer(enc, {
  source: { texture: target },
  destination: { buffer: readback, bytesPerRow: SIZE * 4 },
  size: { width: SIZE, height: SIZE },
});
queueSubmit(queue, JSON.stringify([commandEncoderFinish(enc)]));
await bufferMapAsync(readback, GPUMapMode.READ);
const px = bufferGetMappedRange(readback);
// x from the left, y from the bottom, as WebGL counts: rows are in WebGL's order.
function at(x: number, y: number): string {
  const i = (y * SIZE + x) * 4;
  return `${px[i]},${px[i + 1]},${px[i + 2]}`;
}
check("lower left is red (rows in WebGL's order)", at(4, 4) === "255,0,0", at(4, 4));
check("upper left is clear", at(4, 59) === "64,64,64", at(4, 59));
check("green at z -0.5 is in front of red at z 0.5", at(40, 4) === "0,255,0", at(40, 4));
check("the back face is culled (no blue)", !at(10, 40).endsWith(",255"), at(10, 40));
const tl = at(45, 51).split(",").map(Number);
const br = at(51, 45).split(",").map(Number);
check("point's top left has gl_PointCoord near (0, 0)", tl[0] < 80 && tl[1] < 80, at(45, 51));
check("point's bottom right has gl_PointCoord near (1, 1)", br[0] > 175 && br[1] > 175, at(51, 45));
bufferUnmap(readback);

const error = await devicePopErrorScope(device);
check("no validation error", error === "", error === "" ? "none" : error);
console.log(failed === 0 ? "PASS" : `FAIL (${failed})`);
