// On-screen surface configuration (macOS). A window offers a few formats;
// configuring it with another is a validation error, the surface stays
// unconfigured and gives no frame, and the program goes on. Configured
// again with the preferred format, it draws.
//
// Prints PASS or FAIL, then closes itself.

import { App, BloomView, bloomViewGetNativeHandle, onFrame } from "perry/ui";
import {
  requestAdapter,
  adapterRequestDevice,
  surfaceFromNativeView,
  surfaceGetPreferredFormat,
  surfaceConfigure,
  surfaceGetCurrentTexture,
  surfacePresent,
  textureCreateView,
  deviceCreateCommandEncoder,
  commandEncoderBeginRenderPass,
  renderPassEnd,
  commandEncoderFinish,
  queueSubmit,
  devicePushErrorScope,
  devicePopErrorScope,
  GPUBufferUsage,
  GPUMapMode,
  GPUTextureUsage,
  deviceCreateBuffer,
  commandEncoderCopyTextureToBuffer,
  bufferMapAsync,
  bufferGetMappedRange,
  bufferUnmap,
} from "@perryts/webgpu";

const WIDTH = 320;
const HEIGHT = 240;

const view = BloomView(WIDTH, HEIGHT);
const surface = surfaceFromNativeView(bloomViewGetNativeHandle(view));
const adapter = await requestAdapter(surface);
const { device, queue } = await adapterRequestDevice(adapter);
const preferred = surfaceGetPreferredFormat(surface, adapter);

let failed = 0;
function check(name: string, ok: boolean, detail: string): void {
  if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${detail}`);
}

// 1. A format the window does not offer. Which formats a window offers
// depends on the backend (Direct3D 12 offers rgba8unorm, Metal does not);
// no backend offers a single-channel swapchain.
devicePushErrorScope(device, "validation");
surfaceConfigure(surface, { device, format: "r8unorm", width: WIDTH, height: HEIGHT });
const refused = await devicePopErrorScope(device);
check("configure with r8unorm", refused !== "", refused !== "" ? refused : "no error");

// The surface stayed unconfigured, so it gives no frame.
const none = surfaceGetCurrentTexture(surface);
check("frame from the unconfigured surface", (none as number) === 0, `handle ${none as number}`);

// 2. A name that is no format.
devicePushErrorScope(device, "validation");
surfaceConfigure(surface, { device, format: "rgba9unorm" as any, width: WIDTH, height: HEIGHT });
const unknown = await devicePopErrorScope(device);
check("configure with no such format", unknown !== "", unknown !== "" ? unknown : "no error");

// 3. The preferred format, then frames.
devicePushErrorScope(device, "validation");
surfaceConfigure(surface, {
  device,
  format: preferred,
  width: WIDTH,
  height: HEIGHT,
  // COPY_SRC, so a frame can be copied out before it is presented.
  usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
});
const accepted = await devicePopErrorScope(device);
check(`configure with ${preferred}`, accepted === "", accepted !== "" ? accepted : "no error");

let frames = 0;
let attempts = 0;
// Frame 5 is copied out of the surface's texture before it is presented.
const copied = deviceCreateBuffer(device, { size: WIDTH * HEIGHT * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
let copyError = "not copied";
async function finish(): Promise<void> {
  check("frames drawn", frames >= 3, `${frames}`);
  if (frames >= 5) copyError = await devicePopErrorScope(device);
  check("copy from the frame", copyError === "", copyError === "" ? "no error" : copyError);
  if (copyError === "") {
    await bufferMapAsync(copied, GPUMapMode.READ);
    const px = bufferGetMappedRange(copied);
    // The clear colour 0.1, 0.6, 0.2: about 26, 153, 51, in the format's order.
    const i = ((HEIGHT / 2) * WIDTH + WIDTH / 2) * 4;
    const red = preferred.indexOf("bgra") === 0 ? px[i + 2] : px[i];
    const blue = preferred.indexOf("bgra") === 0 ? px[i] : px[i + 2];
    const ok = Math.abs(red - 26) <= 1 && Math.abs(px[i + 1] - 153) <= 1 && Math.abs(blue - 51) <= 1;
    check("the copied frame's centre", ok, `${red},${px[i + 1]},${blue} (the clear colour is about 26,153,51)`);
    bufferUnmap(copied);
  }
  console.log(failed === 0 ? "PASS" : `FAIL (${failed})`);
  process.exit(failed === 0 ? 0 : 1);
}
function drawFrame(): void {
  attempts++;
  const tex = surfaceGetCurrentTexture(surface);
  if ((tex as number) === 0) {
    if (attempts < 600) onFrame(drawFrame);
    else finish();
    return;
  }
  const enc = deviceCreateCommandEncoder(device);
  const pass = commandEncoderBeginRenderPass(enc, {
    colorAttachments: [
      { view: textureCreateView(tex), loadOp: "clear", storeOp: "store", clearValue: { r: 0.1, g: 0.6, b: 0.2, a: 1 } },
    ],
  });
  renderPassEnd(pass);
  if (frames === 4) {
    devicePushErrorScope(device, "validation");
    commandEncoderCopyTextureToBuffer(enc, {
      source: { texture: tex },
      destination: { buffer: copied, bytesPerRow: WIDTH * 4 },
      size: { width: WIDTH, height: HEIGHT },
    } as any);
  }
  queueSubmit(queue, JSON.stringify([commandEncoderFinish(enc)]));
  surfacePresent(surface);
  frames++;
  if (frames < 10) onFrame(drawFrame);
  else finish();
}
onFrame(drawFrame);

App({ title: "Surface configure", width: WIDTH, height: HEIGHT, body: view });
