// Headless destroy(). WebGPU: a destroyed buffer or texture stays an
// object, its memory goes once earlier work is done, any later use is a
// validation error, and a command buffer recorded with it before the
// destroy is refused at submit (nothing of that batch runs).
import {
  GPUBufferUsage,
  GPUMapMode,
  GPUTextureUsage,
  requestAdapter,
  adapterRequestDevice,
  deviceCreateBuffer,
  deviceCreateTexture,
  deviceCreateCommandEncoder,
  commandEncoderCopyBufferToBuffer,
  commandEncoderCopyTextureToBuffer,
  commandEncoderFinish,
  queueSubmit,
  queueWriteBuffer,
  bufferMapAsync,
  bufferGetMappedRange,
  bufferUnmap,
  bufferDestroy,
  textureDestroy,
  deviceDestroy,
  deviceLost,
  textureCreateView,
  deviceCreateQuerySet,
  querySetDestroy,
  commandEncoderResolveQuerySet,
  commandEncoderBeginRenderPass,
  renderPassEnd,
  devicePushErrorScope,
  devicePopErrorScope,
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

const SIZE = 16;
const data = new Uint8Array(SIZE);
for (let i = 0; i < SIZE; i++) data[i] = i + 1;

function source() {
  const b = deviceCreateBuffer(device, { size: SIZE, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  queueWriteBuffer(queue, b, 0, data);
  return b;
}
function readback() {
  return deviceCreateBuffer(device, { size: SIZE, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
}
async function firstByte(b: any): Promise<number> {
  await bufferMapAsync(b, GPUMapMode.READ);
  const v = bufferGetMappedRange(b)[0];
  bufferUnmap(b);
  return v;
}
function copy(src: any, dst: any): number {
  const enc = deviceCreateCommandEncoder(device);
  commandEncoderCopyBufferToBuffer(enc, src, 0, dst, 0, SIZE);
  return commandEncoderFinish(enc) as unknown as number;
}

// 1. Control: the copy arrives.
{
  const src = source();
  const dst = readback();
  devicePushErrorScope(device, "validation");
  queueSubmit(queue, JSON.stringify([copy(src, dst)]));
  check("copy, submit", await devicePopErrorScope(device), false);
  const v = await firstByte(dst);
  if (v !== 1) failed++;
  console.log(`${v === 1 ? "ok  " : "FAIL"} the copy arrived: first byte ${v}`);
}

// 2. Record a copy, destroy its source, submit: refused, nothing runs.
{
  const src = source();
  const dst = readback();
  const recorded = copy(src, dst);
  bufferDestroy(src);
  devicePushErrorScope(device, "validation");
  queueSubmit(queue, JSON.stringify([recorded]));
  check("submit after the source was destroyed", await devicePopErrorScope(device), true);
  const v = await firstByte(dst);
  if (v !== 0) failed++;
  console.log(`${v === 0 ? "ok  " : "FAIL"} nothing was submitted: first byte ${v}`);
}

// 3. A copy naming a destroyed buffer: a recording error, so its command
//    buffer is refused.
{
  const src = source();
  const dst = readback();
  bufferDestroy(src);
  devicePushErrorScope(device, "validation");
  queueSubmit(queue, JSON.stringify([copy(src, dst)]));
  check("copy from a destroyed buffer", await devicePopErrorScope(device), true);
}

// 4. Writing a destroyed buffer.
{
  const b = source();
  bufferDestroy(b);
  devicePushErrorScope(device, "validation");
  queueWriteBuffer(queue, b, 0, data);
  check("writeBuffer to a destroyed buffer", await devicePopErrorScope(device), true);
}

// 5. A destroyed texture in a copy.
{
  const tex = deviceCreateTexture(device, {
    size: { width: 4, height: 4 },
    format: "rgba8unorm",
    usage: GPUTextureUsage.COPY_SRC,
  });
  const dst = deviceCreateBuffer(device, { size: 256 * 4, usage: GPUBufferUsage.COPY_DST });
  textureDestroy(tex);
  devicePushErrorScope(device, "validation");
  const enc = deviceCreateCommandEncoder(device);
  commandEncoderCopyTextureToBuffer(enc, {
    source: { texture: tex },
    destination: { buffer: dst, bytesPerRow: 256 },
    size: { width: 4, height: 4 },
  });
  queueSubmit(queue, JSON.stringify([commandEncoderFinish(enc)]));
  check("copy from a destroyed texture", await devicePopErrorScope(device), true);
}

// 6. A destroyed query set: resolving it, or a render pass counting into
//    it, is a validation error, and the encoder gives no command buffer.
{
  const qs = deviceCreateQuerySet(device, { type: "occlusion", count: 1 });
  const dst = deviceCreateBuffer(device, { size: 256, usage: GPUBufferUsage.QUERY_RESOLVE });
  querySetDestroy(qs);
  devicePushErrorScope(device, "validation");
  const enc = deviceCreateCommandEncoder(device);
  commandEncoderResolveQuerySet(enc, qs, 0, 1, dst, 0);
  const cb = commandEncoderFinish(enc) as unknown as number;
  check("resolve a destroyed query set", await devicePopErrorScope(device), true);
  if (cb !== 0) failed++;

  const target = deviceCreateTexture(device, {
    size: { width: 4, height: 4 },
    format: "rgba8unorm",
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  devicePushErrorScope(device, "validation");
  const enc2 = deviceCreateCommandEncoder(device);
  const pass = commandEncoderBeginRenderPass(enc2, {
    colorAttachments: [{ view: textureCreateView(target), loadOp: "clear", storeOp: "store" }],
    occlusionQuerySet: qs,
  });
  renderPassEnd(pass);
  const cb2 = commandEncoderFinish(enc2) as unknown as number;
  check("render pass counting into a destroyed query set", await devicePopErrorScope(device), true);
  if (cb2 !== 0) failed++;
}

// 7. A render pass counting into a handle that is no query set at all.
{
  const target = deviceCreateTexture(device, {
    size: { width: 4, height: 4 },
    format: "rgba8unorm",
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  devicePushErrorScope(device, "validation");
  const enc = deviceCreateCommandEncoder(device);
  const pass = commandEncoderBeginRenderPass(enc, {
    colorAttachments: [{ view: textureCreateView(target), loadOp: "clear", storeOp: "store" }],
    occlusionQuerySet: 987654 as any,
  });
  renderPassEnd(pass);
  const cb = commandEncoderFinish(enc) as unknown as number;
  check("render pass with no such query set", await devicePopErrorScope(device), true);
  if (cb !== 0) failed++;
}

// 8. destroy() twice is fine.
{
  const b = source();
  devicePushErrorScope(device, "validation");
  bufferDestroy(b);
  bufferDestroy(b);
  check("destroy twice", await devicePopErrorScope(device), false);
}

// 9. device.destroy(): lost with reason "destroyed", and later work on the
//    device does nothing, without errors.
{
  const other = await adapterRequestDevice(adapter);
  const lost = deviceLost(other.device);
  const b = deviceCreateBuffer(other.device, { size: SIZE, usage: GPUBufferUsage.COPY_DST });
  queueWriteBuffer(other.queue, b, 0, data);
  deviceDestroy(other.device);
  const info = await lost;
  const destroyed = info.indexOf('"reason":"destroyed"') >= 0;
  if (!destroyed) failed++;
  console.log(`${destroyed ? "ok  " : "FAIL"} device lost after destroy: ${info}`);

  const again = await deviceLost(other.device);
  if (again !== info) failed++;
  console.log(`${again === info ? "ok  " : "FAIL"} device lost asked again: ${again}`);

  devicePushErrorScope(other.device, "validation");
  const late = deviceCreateBuffer(other.device, { size: SIZE, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  queueWriteBuffer(other.queue, late, 0, data);
  const enc = deviceCreateCommandEncoder(other.device);
  commandEncoderCopyBufferToBuffer(enc, late, 0, late, 0, 0);
  queueSubmit(other.queue, JSON.stringify([commandEncoderFinish(enc)]));
  check("work on a destroyed device", await devicePopErrorScope(other.device), false);
}

console.log(failed === 0 ? "PASS" : `FAIL (${failed})`);
