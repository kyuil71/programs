import { WgslRuntime } from './wgsl.mjs';
import { WebnnRuntime } from './webnn.mjs';
import './core.mjs';

class AutoRuntime {
    opts;
    name = 'auto';
    /** The runtime that served the most recent load(), e.g. `webnn-gpu` or `wgsl`. */
    lastChoice;
    device;
    wgsl;
    webnn;
    webnnUsable;
    constructor(opts = {}) {
        this.opts = opts;
    }
    /** Which runtime `model` would run on (without loading it). */
    async choose(model) {
        const wantsWebnn = this.opts.webnn !== false
            && model.precision === 'fp16' // WebNN fp32 is no faster than WGSL fp32
            && !model.name.endsWith('_small'); // WGSL is as fast or faster on small models
        return wantsWebnn && (await this.webnnAvailable()) ? 'webnn' : 'wgsl';
    }
    async load(model, hints) {
        const device = await (this.device ??= this.opts.device ? Promise.resolve(this.opts.device) : requestMaxDevice());
        const tzaUrl = this.opts.tzaUrl;
        let runtime;
        if ((await this.choose(model)) === 'webnn') {
            runtime = this.webnn ??= new WebnnRuntime({ tzaUrl, device, deviceType: this.opts.webnn || 'gpu' });
        }
        else {
            runtime = this.wgsl ??= new WgslRuntime({ ...this.opts.wgsl, tzaUrl, device });
        }
        this.lastChoice = runtime.name;
        return runtime.load(model, hints);
    }
    /** WebNN is exposed AND can create a context of the wanted type (flags can expose it half-way). */
    webnnAvailable() {
        this.webnnUsable ??= (async () => {
            if (!WebnnRuntime.isAvailable())
                return false;
            try {
                const ml = navigator.ml;
                const ctx = await ml.createContext({ deviceType: this.opts.webnn || 'gpu' });
                ctx.destroy();
                return true;
            }
            catch {
                return false;
            }
        })();
        return this.webnnUsable;
    }
}
async function requestMaxDevice() {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter)
        throw new Error('AutoRuntime: WebGPU adapter unavailable');
    const requiredLimits = {};
    const proto = Object.getPrototypeOf(adapter.limits);
    for (const name of Object.getOwnPropertyNames(proto)) {
        const v = adapter.limits[name];
        if (typeof v === 'number')
            requiredLimits[name] = v;
    }
    return adapter.requestDevice({
        requiredFeatures: [...adapter.features],
        requiredLimits,
        label: 'denoiser-auto',
    });
}

export { AutoRuntime };
//# sourceMappingURL=auto.mjs.map
