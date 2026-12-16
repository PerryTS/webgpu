// Headless limits and features: what an adapter offers, and what a device
// is given.
//   - A device asked for nothing has WebGPU's default limits (a 2D texture
//     up to 8192), whatever the adapter could do.
//   - A device asked for the adapter's own maxTextureDimension2D has it,
//     and makes a texture that large side; the default device refuses it.
//   - A limit beyond the adapter's, or a name that is no limit, rejects.
//   - Both have "core-features-and-limits"; a device has the features it
//     asked for and no others.
import {
  GPUTextureUsage,
  requestAdapter,
  adapterRequestDevice,
  adapterGetFeatures,
  adapterGetLimits,
  deviceGetFeatures,
  deviceGetLimits,
  deviceCreateTexture,
  devicePushErrorScope,
  devicePopErrorScope,
} from "@perryts/webgpu";

let failed = 0;
function check(name: string, ok: boolean, detail: string): void {
  if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${detail}`);
}
async function rejects(descriptor: any): Promise<string> {
  try {
    await adapterRequestDevice(adapter, descriptor);
    return "";
  } catch (e) {
    return String(e);
  }
}

// `undefined` for the options, as a program written for the browser passes.
const adapter = await requestAdapter(undefined);
const adapterLimits = JSON.parse(adapterGetLimits(adapter));
const adapterFeatures: string[] = JSON.parse(adapterGetFeatures(adapter));
check("adapter limits", Object.keys(adapterLimits).length === 30, `${Object.keys(adapterLimits).length} limits, maxTextureDimension2D ${adapterLimits.maxTextureDimension2D}`);
check("adapter features", adapterFeatures.indexOf("core-features-and-limits") >= 0, adapterFeatures.join(", "));

// 1. The default device.
const plain = await adapterRequestDevice(adapter);
const plainLimits = JSON.parse(deviceGetLimits(plain.device));
check(
  "default device limits",
  plainLimits.maxTextureDimension2D === Math.min(8192, adapterLimits.maxTextureDimension2D) &&
    plainLimits.maxUniformBufferBindingSize === 65536 &&
    plainLimits.maxComputeWorkgroupsPerDimension === 65535,
  `maxTextureDimension2D ${plainLimits.maxTextureDimension2D}, maxUniformBufferBindingSize ${plainLimits.maxUniformBufferBindingSize}, maxComputeWorkgroupsPerDimension ${plainLimits.maxComputeWorkgroupsPerDimension}`
);
const plainFeatures: string[] = JSON.parse(deviceGetFeatures(plain.device));
check("default device features", plainFeatures.length === 1 && plainFeatures[0] === "core-features-and-limits", plainFeatures.join(", "));

// 2. A device with the adapter's largest 2D texture, and one feature.
const wanted = adapterFeatures.filter((f) => f !== "core-features-and-limits").slice(0, 1);
const big = await adapterRequestDevice(adapter, {
  requiredFeatures: wanted.concat(["core-features-and-limits"]) as any,
  requiredLimits: { maxTextureDimension2D: adapterLimits.maxTextureDimension2D, maxBindGroups: 1 },
});
const bigLimits = JSON.parse(deviceGetLimits(big.device));
check(
  "raised limit",
  bigLimits.maxTextureDimension2D === adapterLimits.maxTextureDimension2D && bigLimits.maxBindGroups === plainLimits.maxBindGroups,
  `maxTextureDimension2D ${bigLimits.maxTextureDimension2D}; maxBindGroups asked 1, given ${bigLimits.maxBindGroups}`
);
const bigFeatures: string[] = JSON.parse(deviceGetFeatures(big.device));
check("asked features", bigFeatures.length === 1 + wanted.length && wanted.every((f) => bigFeatures.indexOf(f) >= 0), bigFeatures.join(", "));

if (adapterLimits.maxTextureDimension2D > plainLimits.maxTextureDimension2D) {
  const side = adapterLimits.maxTextureDimension2D;
  const wide = { size: { width: side, height: 4 }, format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING } as any;
  devicePushErrorScope(big.device, "validation");
  deviceCreateTexture(big.device, wide);
  const made = await devicePopErrorScope(big.device);
  check(`texture ${side} wide on the raised device`, made === "", made === "" ? "no error" : made);
  devicePushErrorScope(plain.device, "validation");
  deviceCreateTexture(plain.device, wide);
  const refused = await devicePopErrorScope(plain.device);
  check(`texture ${side} wide on the default device`, refused !== "", refused === "" ? "no error" : refused);
} else {
  console.log("skip texture beyond the default: the adapter's limit is the default");
}

// 3. Requests that reject.
const beyond = await rejects({ requiredLimits: { maxTextureDimension2D: adapterLimits.maxTextureDimension2D * 2 } });
check("a limit beyond the adapter's", beyond.indexOf("OperationError") >= 0, beyond === "" ? "resolved" : beyond);
const smaller = await rejects({ requiredLimits: { minUniformBufferOffsetAlignment: 1 } });
check("an alignment below the adapter's", adapterLimits.minUniformBufferOffsetAlignment === 1 || smaller.indexOf("OperationError") >= 0, smaller === "" ? "resolved" : smaller);
const unknown = await rejects({ requiredLimits: { maxTeapots: 3 } });
check("a name that is no limit", unknown.indexOf("maxTeapots") >= 0, unknown === "" ? "resolved" : unknown);
const absent = await rejects({ requiredLimits: { maxTeapots: undefined, maxBindGroups: undefined } });
check("undefined limits", absent === "", absent === "" ? "resolved" : absent);
const mixed = await rejects({ requiredLimits: { aTeapot: null, maxTeapots: 3 } });
check("an unknown name after a null one", mixed.indexOf("maxTeapots") >= 0, mixed === "" ? "resolved" : mixed);

console.log(failed === 0 ? "PASS" : `FAIL (${failed})`);
