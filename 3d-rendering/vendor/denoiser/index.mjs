import { Denoiser as Denoiser$1 } from './core.mjs';
export { DEFAULT_TZA_URL, DenoiserInputError, DenoiserUnsupportedError, HIT_SOURCE, TiledEngine, determineModel, halfToFloat, parseTZA } from './core.mjs';
import { AutoRuntime } from './auto.mjs';
import './wgsl.mjs';
import './webnn.mjs';

// `denoiser` — the batteries-included entry: @pmndrs/denoiser-core with
// AutoRuntime as the default network runtime (WebNN fp16 for base/large models
// when available, hand-written WGSL otherwise — see ./auto.ts). The ORT runtime
// lives in `denoiser/ort` (pass `runtime: new OrtRuntime(...)`), so this entry
// never loads onnxruntime-web.
/**
 * Browser OIDN denoiser running fully on WebGPU. Defaults to `AutoRuntime`;
 * pass `runtime` to choose (`denoiser/ort`, `/wgsl`, `/webnn`, `/kernels`).
 *
 * ```ts
 * const denoiser = await Denoiser.create({ precision: 'fp16' });
 * const img = await denoiser.denoise(noisyImage);                    // ImageData
 * const tex = await denoiser.denoiseTextures({ color, hdr: true });  // GPUTexture
 * ```
 */
class Denoiser extends Denoiser$1 {
    static create(opts = {}) {
        return super.create(opts);
    }
    static defaultRuntime(opts) {
        return new AutoRuntime({ tzaUrl: opts.tzaUrl, device: opts.device });
    }
}

export { AutoRuntime, Denoiser };
//# sourceMappingURL=index.mjs.map
