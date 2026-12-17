// A surface that follows its view. Each frame reads the view's size in
// device pixels (surfaceGetViewSize) and configures the surface again when
// it has changed, as a page does with its canvas. After 10 frames the
// program makes the view smaller itself.
//
// Run with STAY=1 to keep the window open and resize it by hand: the view
// fills the window, and every new size is printed.
//
// Prints PASS or FAIL, then closes itself.

import {
  App,
  BloomView,
  Spacer,
  VStack,
  bloomViewGetNativeHandle,
  onFrame,
  widgetMatchParentHeight,
  widgetMatchParentWidth,
  widgetSetHeight,
  widgetSetWidth,
} from "perry/ui";
import {
  requestAdapter,
  adapterRequestDevice,
  surfaceFromNativeView,
  surfaceGetPreferredFormat,
  surfaceGetViewSize,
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
} from "@perryts/webgpu";

const WIDTH = 400;
const HEIGHT = 300;
const SMALL_WIDTH = 300;
const SMALL_HEIGHT = 200;
const stay = process.env.STAY === "1";

let failed = 0;
function check(name: string, ok: boolean, detail: string): void {
  if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${detail}`);
}

const view = BloomView(WIDTH, HEIGHT);
// The spacer takes the room the view gives up; alone, the view would be
// stretched to the window again.
const body = VStack(0, stay ? [view] : [view, Spacer()]);
if (stay) {
  widgetMatchParentWidth(view);
  widgetMatchParentHeight(view);
}
const surface = surfaceFromNativeView(bloomViewGetNativeHandle(view));
const adapter = await requestAdapter(surface);
const { device, queue } = await adapterRequestDevice(adapter);
const format = surfaceGetPreferredFormat(surface, adapter);

check("no such surface", surfaceGetViewSize(0 as any) === "null", surfaceGetViewSize(0 as any));

let width = 0;
let height = 0;
let scale = 0;
let frames = 0;
let attempts = 0;
// The sizes the surface was configured with, in order.
const sizes: string[] = [];

async function finish(): Promise<void> {
  const error = await devicePopErrorScope(device);
  check("no validation error", error === "", error === "" ? "none" : error);
  check("frames drawn", frames >= 30, frames === 0 ? "0: was the window covered by others? A hidden window gives no frames" : `${frames}`);
  check("scale", scale >= 1, `${scale}`);
  const first = `${Math.round(WIDTH * scale)}x${Math.round(HEIGHT * scale)}`;
  const last = `${Math.round(SMALL_WIDTH * scale)}x${Math.round(SMALL_HEIGHT * scale)}`;
  check("first size", sizes[0] === first, `${sizes[0]}, expected ${first}`);
  check("last size", sizes[sizes.length - 1] === last, `${sizes[sizes.length - 1]}, expected ${last}`);
  console.log(failed === 0 ? "PASS" : `FAIL (${failed})`);
  process.exit(failed === 0 ? 0 : 1);
}

function drawFrame(): void {
  attempts++;
  if (!stay && (frames >= 40 || attempts > 600)) {
    finish();
    return;
  }
  onFrame(drawFrame);

  const size = JSON.parse(surfaceGetViewSize(surface));
  if (size === null || size.width === 0 || size.height === 0) return; // not laid out yet
  if (size.width !== width || size.height !== height) {
    width = size.width;
    height = size.height;
    scale = size.scale;
    surfaceConfigure(surface, { device, format, width, height });
    sizes.push(`${width}x${height}`);
    if (stay) console.log(`configured ${width}x${height}, scale ${scale}`);
  }
  const tex = surfaceGetCurrentTexture(surface);
  if ((tex as number) === 0) return; // not on screen yet
  const enc = deviceCreateCommandEncoder(device);
  const pass = commandEncoderBeginRenderPass(enc, {
    colorAttachments: [
      { view: textureCreateView(tex), loadOp: "clear", storeOp: "store", clearValue: { r: 0.1, g: 0.6, b: 0.2, a: 1 } },
    ],
  });
  renderPassEnd(pass);
  queueSubmit(queue, JSON.stringify([commandEncoderFinish(enc)]));
  surfacePresent(surface);
  frames++;
  if (frames === 10 && !stay) {
    widgetSetWidth(view, SMALL_WIDTH);
    widgetSetHeight(view, SMALL_HEIGHT);
  }
}
devicePushErrorScope(device, "validation");
onFrame(drawFrame);

App({ title: "Surface resize", width: WIDTH, height: HEIGHT, body });
