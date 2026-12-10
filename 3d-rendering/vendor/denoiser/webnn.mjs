import { DEFAULT_TZA_URL, parseTZA } from './core.mjs';
import { buildGraph } from './wgsl.mjs';

function getML() {
    return globalThis.navigator?.ml;
}
function newGraphBuilder(ctx) {
    const Ctor = globalThis.MLGraphBuilder;
    if (!Ctor)
        throw new Error('WebnnRuntime: MLGraphBuilder unavailable');
    return new Ctor(ctx);
}

const F16 = globalThis.Float16Array;
/** OIHW -> OHWI */
function toOhwi(src, [o, i, h, w]) {
    const dst = new Float32Array(src.length);
    for (let a = 0; a < o; a++)
        for (let b = 0; b < i; b++)
            for (let y = 0; y < h; y++)
                for (let x = 0; x < w; x++) {
                    dst[((a * h + y) * w + x) * i + b] = src[((a * i + b) * h + y) * w + x];
                }
    return dst;
}
async function buildOidnGraph(ctx, weights, opts) {
    const t0 = performance.now();
    const g = buildGraph(weights);
    const nhwc = opts.layout === 'nhwc';
    const dataType = opts.precision === 'fp16' ? 'float16' : 'float32';
    if (dataType === 'float16' && !F16)
        throw new Error('WebnnRuntime: fp16 needs Float16Array');
    const cast = (a) => (dataType === 'float16' ? new F16(a) : a);
    const b = newGraphBuilder(ctx);
    const { batch: B, width: W, height: H } = opts;
    const inShape = [B, g.inChannels, H, W];
    const input = b.input('input', { dataType, shape: inShape });
    const inner = nhwc ? b.transpose(input, { permutation: [0, 2, 3, 1] }) : input;
    const cAxis = nhwc ? 3 : 1;
    const spatial = nhwc ? [1, 2] : [2, 3];
    const tensors = [];
    const read = (s) => {
        if (s.kind === 'input')
            return inner;
        const t = tensors[s.id];
        return s.up ? b.resample2d(t, { mode: 'nearest-neighbor', scales: [2, 2], axes: spatial }) : t;
    };
    let out;
    for (const op of g.ops) {
        let x = read(op.src1);
        if (op.src2)
            x = b.concat([x, read(op.src2)], cAxis);
        const w = weights.get(`${op.name}.weight`);
        const bias = weights.get(`${op.name}.bias`);
        const filter = b.constant({ dataType, shape: nhwc ? [w.shape[0], 3, 3, w.shape[1]] : w.shape }, cast(nhwc ? toOhwi(w.data, w.shape) : w.data));
        let y = b.conv2d(x, filter, {
            padding: [1, 1, 1, 1],
            bias: b.constant({ dataType, shape: [bias.data.length] }, cast(bias.data)),
            inputLayout: nhwc ? 'nhwc' : 'nchw',
            filterLayout: nhwc ? 'ohwi' : 'oihw',
        });
        if (op.relu)
            y = b.clamp(y, { minValue: 0, maxValue: 6 });
        if (op.pool)
            y = b.maxPool2d(y, { windowDimensions: [2, 2], strides: [2, 2], layout: nhwc ? 'nhwc' : 'nchw' });
        if (op.dst >= 0)
            tensors[op.dst] = y;
        else
            out = y;
    }
    if (!out)
        throw new Error('WebnnRuntime: graph has no output');
    if (nhwc)
        out = b.transpose(out, { permutation: [0, 3, 1, 2] });
    const graph = await b.build({ output: out });
    return { graph, inChannels: g.inChannels, dataType, inShape, outShape: [B, 3, H, W], buildMs: performance.now() - t0 };
}

class WebnnRuntime {
    opts;
    name;
    device;
    context;
    /** Graph build (construct + compile) ms of the most recent bind(). */
    lastBuildMs;
    constructor(opts = {}) {
        this.opts = opts;
        this.name = `webnn-${opts.deviceType ?? 'gpu'}`;
    }
    static isAvailable() {
        return !!getML() && typeof globalThis.MLGraphBuilder === 'function';
    }
    async load(model, _hints) {
        const ml = getML();
        if (!ml)
            throw new Error('WebnnRuntime: WebNN unavailable (navigator.ml); Chrome needs --enable-features=WebMachineLearningNeuralNetwork');
        this.device ??= this.opts.device ? Promise.resolve(this.opts.device) : requestMaxDevice();
        this.context ??= ml.createContext({ deviceType: this.opts.deviceType ?? 'gpu' });
        const [device, ctx] = await Promise.all([this.device, this.context]);
        const res = await fetch(`${this.opts.tzaUrl ?? DEFAULT_TZA_URL}/${model.name}.tza`);
        if (!res.ok)
            throw new Error(`WebnnRuntime: failed to load ${model.name}.tza (${res.status})`);
        const weights = parseTZA(await res.arrayBuffer());
        const first = weights.get('enc_conv0.weight') ?? weights.get('enc_conv1a.weight');
        if (!first)
            throw new Error('WebnnRuntime: unrecognized OIDN weights');
        if (first.shape[1] !== model.channels) {
            throw new Error(`WebnnRuntime: ${model.name} takes ${first.shape[1]} channels, engine expects ${model.channels}`);
        }
        const f16 = model.precision === 'fp16';
        const want = this.opts.interop ?? 'auto';
        const canExport = typeof ctx.createExportableTensor === 'function' && typeof ctx.exportToGPU === 'function';
        if (want === true && (!canExport || !f16)) {
            throw new Error('WebnnRuntime: interop needs createExportableTensor/exportToGPU and an fp16 model');
        }
        const interop = want !== false && canExport && f16;
        const session = new WebnnSession(device, ctx, weights, model, interop, this.opts.layout ?? 'nchw', (ms) => { this.lastBuildMs = ms; });
        return session;
    }
    /** Release the WebNN context and (if runtime-owned) the device. Call on teardown. */
    async destroy() {
        if (this.context)
            (await this.context).destroy();
        if (this.device && !this.opts.device)
            (await this.device).destroy();
        this.context = undefined;
        this.device = undefined;
    }
}
class WebnnSession {
    device;
    ctx;
    weights;
    model;
    interop;
    layout;
    onBuild;
    graphs = new Map();
    live = new Set();
    constructor(device, ctx, weights, model, interop, layout, onBuild) {
        this.device = device;
        this.ctx = ctx;
        this.weights = weights;
        this.model = model;
        this.interop = interop;
        this.layout = layout;
        this.onBuild = onBuild;
    }
    /** Start building the graph for a geometry (cached). */
    prepare(g) {
        const key = `${g.batch}|${g.tileW}x${g.tileH}`;
        let p = this.graphs.get(key);
        if (!p) {
            p = buildOidnGraph(this.ctx, this.weights, {
                precision: this.model.precision, batch: g.batch, width: g.tileW, height: g.tileH, layout: this.layout,
            });
            p.then((b) => this.onBuild(b.buildMs), () => this.graphs.delete(key));
            this.graphs.set(key, p);
        }
        return p;
    }
    async bind(geometry) {
        const built = await this.prepare(geometry);
        let binding;
        if (this.interop && exportable(built.inShape) && exportable(built.outShape)) {
            // Chrome/CoreML refuses exportable tensors past some size ("Tensor size is
            // too large" for e.g. [8, 9, 256, 256] fp16 while [1, 3, 1088, 1920] works):
            // those geometries take the host path.
            binding = await InteropBinding.create(this.device, this.ctx, built, geometry).catch(() => undefined);
        }
        binding ??= await ReadbackBinding.create(this.device, this.ctx, built, geometry);
        this.live.add(binding);
        const release = binding.release.bind(binding);
        binding.release = () => { this.live.delete(binding); release(); };
        return binding;
    }
    release() {
        for (const b of [...this.live])
            b.release();
        for (const p of this.graphs.values())
            p.then((b) => b.graph.destroy(), () => { });
        this.graphs.clear();
    }
}
/**
 * Chrome (macOS) backs exportable tensors with a 2D surface of
 * (product of all dims but the last) x (last dim), each at most 16384 — probed:
 * [1,1,16384,16] ok, [1,1,16385,16] / [8,9,256,256] / [1,9,2048,1024] "Tensor size is too large".
 */
const exportable = (shape) => shape[shape.length - 1] <= 16384 && shape.slice(0, -1).reduce((a, b) => a * b, 1) <= 16384;
// a function so importing this module doesn't touch WebGPU globals
const IO_USAGE = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
function ioBuffers(device, built) {
    const bpe = built.dataType === 'float16' ? 2 : 4;
    const bytes = (s) => Math.ceil((s.reduce((a, b) => a * b, 1) * bpe) / 4) * 4;
    return {
        input: device.createBuffer({ size: bytes(built.inShape), usage: IO_USAGE(), label: 'webnn-input' }),
        output: device.createBuffer({ size: bytes(built.outShape), usage: IO_USAGE(), label: 'webnn-output' }),
    };
}
/** fp16: exportable MLTensors, GPU-side copies to/from the engine's buffers. */
class InteropBinding {
    geometry;
    input;
    output;
    device;
    ctx;
    built;
    inT;
    outT;
    /** GPU-side IO (tensor export) — false on the host-copy path. */
    interop = true;
    constructor(geometry, input, output, device, ctx, built, inT, outT) {
        this.geometry = geometry;
        this.input = input;
        this.output = output;
        this.device = device;
        this.ctx = ctx;
        this.built = built;
        this.inT = inT;
        this.outT = outT;
    }
    static async create(device, ctx, built, geometry) {
        const made = await Promise.allSettled([
            ctx.createExportableTensor({ dataType: built.dataType, shape: built.inShape }, device),
            ctx.createExportableTensor({ dataType: built.dataType, shape: built.outShape }, device),
        ]);
        if (made.some((r) => r.status === 'rejected')) {
            for (const r of made)
                if (r.status === 'fulfilled')
                    r.value.destroy();
            throw made.find((r) => r.status === 'rejected').reason;
        }
        const [inT, outT] = made.map((r) => r.value);
        const { input, output } = ioBuffers(device, built);
        return new InteropBinding(geometry, input, output, device, ctx, built, inT, outT);
    }
    async run() {
        const { device, ctx } = this;
        const inBuf = await ctx.exportToGPU(this.inT);
        let enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(this.input, 0, inBuf, 0, Math.min(inBuf.size, this.input.size));
        device.queue.submit([enc.finish()]);
        inBuf.destroy(); // back to WebNN (after the queued copy)
        ctx.dispatch(this.built.graph, { input: this.inT }, { output: this.outT });
        const outBuf = await ctx.exportToGPU(this.outT);
        enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(outBuf, 0, this.output, 0, Math.min(outBuf.size, this.output.size));
        device.queue.submit([enc.finish()]);
        outBuf.destroy();
    }
    release() {
        this.inT.destroy();
        this.outT.destroy();
        this.input.destroy();
        this.output.destroy();
    }
}
/** Host round trip: readback binding.input -> writeTensor; readTensor -> writeBuffer. */
class ReadbackBinding {
    geometry;
    input;
    output;
    device;
    ctx;
    built;
    inT;
    outT;
    staging;
    interop = false;
    constructor(geometry, input, output, device, ctx, built, inT, outT, staging) {
        this.geometry = geometry;
        this.input = input;
        this.output = output;
        this.device = device;
        this.ctx = ctx;
        this.built = built;
        this.inT = inT;
        this.outT = outT;
        this.staging = staging;
    }
    static async create(device, ctx, built, geometry) {
        const [inT, outT] = await Promise.all([
            ctx.createTensor({ dataType: built.dataType, shape: built.inShape, writable: true }),
            ctx.createTensor({ dataType: built.dataType, shape: built.outShape, readable: true }),
        ]);
        const { input, output } = ioBuffers(device, built);
        const staging = device.createBuffer({ size: input.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        return new ReadbackBinding(geometry, input, output, device, ctx, built, inT, outT, staging);
    }
    async run() {
        const { device, ctx } = this;
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(this.input, 0, this.staging, 0, this.input.size);
        device.queue.submit([enc.finish()]);
        await this.staging.mapAsync(GPUMapMode.READ);
        ctx.writeTensor(this.inT, this.staging.getMappedRange());
        this.staging.unmap();
        ctx.dispatch(this.built.graph, { input: this.inT }, { output: this.outT });
        const data = await ctx.readTensor(this.outT);
        device.queue.writeBuffer(this.output, 0, data);
    }
    release() {
        this.inT.destroy();
        this.outT.destroy();
        this.input.destroy();
        this.output.destroy();
        this.staging.destroy();
    }
}
async function requestMaxDevice() {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter)
        throw new Error('WebnnRuntime: WebGPU adapter unavailable');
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
        label: 'denoiser-webnn',
    });
}

export { WebnnRuntime, buildOidnGraph, getML };
//# sourceMappingURL=webnn.mjs.map
