import { DEFAULT_TZA_URL, parseTZA } from './core.mjs';

function buildGraph(weights) {
    const large = weights.has('enc_conv1a.weight');
    const first = weights.get(large ? 'enc_conv1a.weight' : 'enc_conv0.weight');
    if (!first)
        throw new Error('WgslRuntime: unrecognized OIDN weights (no enc_conv0 / enc_conv1a)');
    const inChannels = first.shape[1];
    const ops = [];
    const tensors = [];
    const input = { src: { kind: 'input' }, channels: inChannels, level: 0 };
    const conv = (name, x, opts = {}) => {
        const w = weights.get(`${name}.weight`);
        if (!w)
            throw new Error(`WgslRuntime: missing weights for ${name}`);
        const [cout, cin, kh, kw] = w.shape;
        if (kh !== 3 || kw !== 3)
            throw new Error(`WgslRuntime: ${name} is not 3x3`);
        const up = !!opts.up;
        const level = up ? x.level - 1 : x.level;
        const src1 = x.src.kind === 'tensor' ? { ...x.src, up } : x.src;
        if (up && x.src.kind !== 'tensor')
            throw new Error('upsampled input must be an intermediate');
        const c2 = opts.skip?.channels ?? 0;
        if (cin !== x.channels + c2)
            throw new Error(`WgslRuntime: ${name} expects ${cin} channels, graph gives ${x.channels + c2}`);
        if (opts.skip && opts.skip.level !== level)
            throw new Error(`WgslRuntime: ${name} skip level mismatch`);
        const pool = !!opts.pool;
        const outLevel = level + (pool ? 1 : 0);
        let dst = -1;
        if (!opts.final) {
            dst = tensors.length;
            tensors.push({ id: dst, level: outLevel, channels: cout });
        }
        ops.push({
            name, level, cout, src1, c1: x.channels, src2: opts.skip?.src, c2, pool,
            relu: opts.relu ?? !opts.final, dst,
        });
        return { src: { kind: 'tensor', id: dst, up: false }, channels: cout, level: outLevel };
    };
    let x;
    let pool1, pool2, pool3;
    if (large) {
        x = conv('enc_conv1a', input);
        pool1 = conv('enc_conv1b', x, { pool: true });
        x = conv('enc_conv2a', pool1);
        pool2 = conv('enc_conv2b', x, { pool: true });
        x = conv('enc_conv3a', pool2);
        pool3 = conv('enc_conv3b', x, { pool: true });
        x = conv('enc_conv4a', pool3);
        const pool4 = conv('enc_conv4b', x, { pool: true });
        x = conv('enc_conv5a', pool4);
        x = conv('enc_conv5b', x);
    }
    else {
        x = conv('enc_conv0', input);
        pool1 = conv('enc_conv1', x, { pool: true });
        pool2 = conv('enc_conv2', pool1, { pool: true });
        pool3 = conv('enc_conv3', pool2, { pool: true });
        const pool4 = conv('enc_conv4', pool3, { pool: true });
        x = conv('enc_conv5a', pool4);
        x = conv('enc_conv5b', x);
    }
    x = conv('dec_conv4a', x, { up: true, skip: pool3 });
    x = conv('dec_conv4b', x);
    x = conv('dec_conv3a', x, { up: true, skip: pool2 });
    x = conv('dec_conv3b', x);
    x = conv('dec_conv2a', x, { up: true, skip: pool1 });
    x = conv('dec_conv2b', x);
    x = conv('dec_conv1a', x, { up: true, skip: input });
    x = conv('dec_conv1b', x);
    conv(large ? 'dec_conv1c' : 'dec_conv0', x, { final: true });
    return { large, inChannels, ops, tensors };
}
/**
 * Assign intermediates to reusable buffer slots by liveness (a tensor's slot is
 * free again after its last reader). Returns slot per tensor id + slot count.
 */
function assignSlots(g) {
    const lastUse = new Array(g.tensors.length).fill(-1);
    g.ops.forEach((op, i) => {
        for (const s of [op.src1, op.src2])
            if (s?.kind === 'tensor')
                lastUse[s.id] = i;
    });
    const slotOf = new Array(g.tensors.length).fill(-1);
    const free = [];
    let slots = 0;
    g.ops.forEach((op, i) => {
        if (op.dst >= 0)
            slotOf[op.dst] = free.length ? free.shift() : slots++;
        // release inputs whose last reader is this op (after the output is placed,
        // so an op never writes the buffer it reads)
        for (const s of [op.src1, op.src2]) {
            if (s?.kind === 'tensor' && lastUse[s.id] === i)
                free.push(slotOf[s.id]);
        }
    });
    return { slotOf, slots };
}

const ceil4$1 = (c) => Math.ceil(c / 4);
function convShader(op, f16, tiling) {
    const { pw, ph, wgx, wgy } = tiling;
    const exp = new Set(tiling.exp ?? []);
    // Pixel columns per thread: pooled convs keep 2 adjacent columns per thread (the
    // 2x2 max is in-register); others interleave threads (column = l.x + px * wgx)
    // so each store instruction writes contiguous vec4s across the SIMD group.
    const strided = !op.pool && !exp.has('adjacent');
    const colOf = (px) => (strided ? px * wgx : px);
    // Weights for the chunk staged in workgroup memory (one cooperative load per
    // chunk, broadcast reads) instead of per-thread global loads.
    const wShared = exp.has('wShared');
    // f16 math (fp16 models only): tile + weights stay f16, each tap's 4-term
    // mat4x4 * vec4 product is f16, accumulation stays f32.
    // fp16 models: f16 products summed in f16 over one 4-channel input chunk (9 taps
    // x 4 channels = 36 terms), added to the f32 accumulator once per chunk. Apple
    // GPUs run f16 FMA at 2x the f32 rate (mma.html); measured 1080p 44 -> 37 ms,
    // output still within 1 LSB of fp32 (ORT fp16: 2-3). 'f32math' turns it off.
    const h16c = f16 && !exp.has('f32math');
    const h16 = f16 && (exp.has('h16') || h16c);
    const MT = h16 ? 'mat4x4<f16>' : 'mat4x4f';
    const VT = h16 ? 'vec4<f16>' : 'vec4f';
    const final = op.dst < 0;
    const cout4 = ceil4$1(op.cout);
    const oc4 = Math.min(tiling.oc4, cout4);
    if (cout4 % oc4)
        throw new Error(`oc4 ${oc4} must divide cout4 ${cout4}`);
    if (op.pool && (pw % 2 || ph % 2))
        throw new Error('pooling needs even pixel blocks');
    const c1_4 = ceil4$1(op.c1);
    const c2_4 = ceil4$1(op.c2);
    const nch = c1_4 + c2_4;
    const T = f16 ? 'f16' : 'f32';
    const tileW = wgx * pw;
    const tileH = wgy * ph;
    const ttw = tileW + 2;
    const tth = tileH + 2;
    const tn = ttw * tth;
    const planar1 = op.src1.kind === 'input';
    const planar2 = op.src2?.kind === 'input';
    const up1 = op.src1.kind === 'tensor' && op.src1.up;
    const srcDecl = (n, planar) => `@group(0) @binding(${n}) var<storage, read> s${n - 2}: array<${planar ? T : `vec4<${T}>`}>;`;
    // load one chunk (vec4 of channels) for pixel (gy, gx) of batch b
    const planarLoad = (s, c, chunk) => {
        const parts = [];
        for (let j = 0; j < 4; j++) {
            parts.push(`select(0.0, f32(${s}[((b * ${c}u + min(${chunk} * 4u + ${j}u, ${c - 1}u)) * H + u32(gy)) * W + u32(gx)]), ${chunk} * 4u + ${j}u < ${c}u)`);
        }
        return `vec4f(${parts.join(',\n        ')})`;
    };
    const load1 = planar1
        ? planarLoad('s1', op.c1, 'k')
        : up1
            ? `vec4f(s1[((b * ${c1_4}u + k) * p.sH + u32(gy) / 2u) * p.sW + u32(gx) / 2u])`
            : `vec4f(s1[((b * ${c1_4}u + k) * H + u32(gy)) * W + u32(gx)])`;
    let load;
    if (c2_4) {
        const load2 = planar2
            ? planarLoad('s2', op.c2, 'k2')
            : `vec4f(s2[((b * ${c2_4}u + k2) * H + u32(gy)) * W + u32(gx)])`;
        load = `if (k < ${c1_4}u) { v = ${load1}; } else { let k2 = k - ${c1_4}u; v = ${load2}; }`;
    }
    else {
        load = `v = ${load1};`;
    }
    const acc = (py, px, o) => `a${py}_${px}_${o}`;
    const lines = [];
    for (let o = 0; o < oc4; o++) {
        for (let py = 0; py < ph; py++)
            for (let px = 0; px < pw; px++) {
                lines.push(`var ${acc(py, px, o)} = bv${o};`);
            }
    }
    const accDecl = lines.join('\n  ');
    // Taps: either fully unrolled, or a runtime loop over ky (default; 'unroll' to disable) so the
    // compiler can't hoist all 9 taps' weight loads at once (register pressure). Measured: enc_conv0 12.9 -> 3.2 ms at 1080p.
    const tapLoop = exp.has('tapLoop'); // runtime loop over all 9 taps
    const kyLoop = !tapLoop && !exp.has('unroll');
    const body = [];
    const part = (py, px, o) => `h${py}_${px}_${o}`;
    if (h16c) {
        for (let o = 0; o < oc4; o++)
            for (let py = 0; py < ph; py++)
                for (let px = 0; px < pw; px++) {
                    body.push(`var ${part(py, px, o)} = vec4<f16>(0.0);`);
                }
    }
    if (kyLoop)
        body.push('for (var ky = 0u; ky < 3u; ky++) {');
    if (tapLoop)
        body.push('for (var t = 0u; t < 9u; t++) {', `let toff = (t / 3u) * ${ttw}u + t % 3u;`);
    for (let ky = 0; ky < (kyLoop || tapLoop ? 1 : 3); ky++) {
        for (let kx = 0; kx < (tapLoop ? 1 : 3); kx++) {
            const t = ky * 3 + kx;
            const tap = tapLoop ? 't' : kyLoop ? `ky * 3u + ${kx}u` : `${t}u`;
            for (let o = 0; o < oc4; o++) {
                body.push(wShared ? `let m${o}_${t} = wsh[${o * 9}u + ${tap}];` : `let m${o}_${t} = ${MT}(w[wb${o} + ${tap}]);`);
            }
            for (let py = 0; py < ph; py++)
                for (let px = 0; px < pw; px++) {
                    const off = (py + ky) * ttw + colOf(px) + kx;
                    const dyn = tapLoop ? 'toff + ' : kyLoop ? `ky * ${ttw}u + ` : '';
                    body.push(`{ let x = tile[base + ${dyn}${off}u];`);
                    for (let o = 0; o < oc4; o++) {
                        body.push(h16c ? `  ${part(py, px, o)} += m${o}_${t} * x;`
                            : h16 ? `  ${acc(py, px, o)} += vec4f(m${o}_${t} * x);` : `  ${acc(py, px, o)} += m${o}_${t} * x;`);
                    }
                    body.push('}');
                }
        }
    }
    if (kyLoop || tapLoop)
        body.push('}');
    if (h16c) {
        for (let o = 0; o < oc4; o++)
            for (let py = 0; py < ph; py++)
                for (let px = 0; px < pw; px++) {
                    body.push(`${acc(py, px, o)} += vec4f(${part(py, px, o)});`);
                }
    }
    const epi = [];
    const act = (e) => (op.relu ? `clamp(${e}, vec4f(0.0), vec4f(6.0))` : e);
    for (let o = 0; o < oc4; o++) {
        epi.push(`{ let oc = og * ${oc4}u + ${o}u;`);
        if (final) {
            for (let py = 0; py < ph; py++)
                for (let px = 0; px < pw; px++) {
                    epi.push(`  { let y = oy + ${py}u; let x = ox + ${colOf(px)}u; if (y < H && x < W) { let r = ${act(acc(py, px, o))};`);
                    for (let c = 0; c < Math.min(4, op.cout - o * 4); c++) {
                        epi.push(`    dst[((b * ${op.cout}u + oc * 4u + ${c}u) * H + y) * W + x] = ${T}(r[${c}]);`);
                    }
                    epi.push('  } }');
                }
        }
        else if (op.pool) {
            for (let py = 0; py < ph; py += 2)
                for (let px = 0; px < pw; px += 2) {
                    const m = `max(max(${acc(py, px, o)}, ${acc(py, px + 1, o)}), max(${acc(py + 1, px, o)}, ${acc(py + 1, px + 1, o)}))`;
                    epi.push(`  { let y = (oy + ${py}u) / 2u; let x = (ox + ${px}u) / 2u; if (y < H / 2u && x < W / 2u) {`);
                    epi.push(`    dst[((b * ${cout4}u + oc) * (H / 2u) + y) * (W / 2u) + x] = vec4<${T}>(${act(m)}); } }`);
                }
        }
        else {
            for (let py = 0; py < ph; py++)
                for (let px = 0; px < pw; px++) {
                    epi.push(`  { let y = oy + ${py}u; let x = ox + ${colOf(px)}u; if (y < H && x < W) {`);
                    epi.push(`    dst[((b * ${cout4}u + oc) * H + y) * W + x] = vec4<${T}>(${act(acc(py, px, o))}); } }`);
                }
        }
        epi.push('}');
    }
    const code = /* wgsl */ `${f16 ? 'enable f16;\n' : ''}
// ${op.name}: ${op.c1}${op.c2 ? `+${op.c2}` : ''} -> ${op.cout}${op.pool ? ' +maxpool' : ''}${up1 ? ' (src1 upsampled)' : ''}
struct P { H: u32, W: u32, sH: u32, sW: u32, ocg: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> w: array<mat4x4<${T}>>;
@group(0) @binding(2) var<storage, read> bias: array<vec4f>;
${srcDecl(3, planar1)}
${c2_4 ? srcDecl(4, planar2) : ''}
@group(0) @binding(5) var<storage, read_write> dst: array<${final ? T : `vec4<${T}>`}>;

var<workgroup> tile: array<${VT}, ${tn}>;
${wShared ? `var<workgroup> wsh: array<${MT}, ${9 * oc4}>;` : ''}

@compute @workgroup_size(${wgx}, ${wgy}, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) li: u32) {
  let H = p.H;
  let W = p.W;
  let og = wg.z % p.ocg;
  let b = wg.z / p.ocg;
  let ty0 = i32(wg.y * ${tileH}u) - 1;
  let tx0 = i32(wg.x * ${tileW}u) - 1;
  let oy = wg.y * ${tileH}u + l.y * ${ph}u;
  let ox = wg.x * ${tileW}u + l.x * ${strided ? 1 : pw}u;
  let base = l.y * ${ph * ttw}u + l.x * ${strided ? 1 : pw}u;
  ${Array.from({ length: oc4 }, (_, o) => `let bv${o} = bias[og * ${oc4}u + ${o}u];`).join('\n  ')}
  ${accDecl}
  for (var k = 0u; k < ${nch}u; k++) {
    for (var i = li; i < ${tn}u; i += ${wgx * wgy}u) {
      let gy = ty0 + i32(i / ${ttw}u);
      let gx = tx0 + i32(i % ${ttw}u);
      var v = vec4f(0.0);
      if (gy >= 0 && gy < i32(H) && gx >= 0 && gx < i32(W)) {
        ${load}
      }
      tile[i] = ${VT}(v);
    }${wShared ? `
    for (var i = li; i < ${36 * oc4}u; i += ${wgx * wgy}u) {
      let m = i / 4u;
      let o = m / 9u;
      wsh[m][i % 4u] = ${VT}(w[((og * ${oc4}u + o) * ${nch}u + k) * 9u + m % 9u][i % 4u]);
    }` : ''}
    workgroupBarrier();
    ${wShared ? '' : Array.from({ length: oc4 }, (_, o) => `let wb${o} = ((og * ${oc4}u + ${o}u) * ${nch}u + k) * 9u;`).join('\n    ')}
    ${body.join('\n    ')}
    workgroupBarrier();
  }
  {
  ${epi.join('\n  ')}
  }
}
`;
    return { code, tiling: { ...tiling, oc4 }, nch, c1_4, cout4, tileW, tileH };
}
/**
 * Pack OIHW conv weights into the shader's layout: mat4x4 per (oc4, chunk, tap),
 * column j = input channel j of the chunk, row i = output channel 4*oc4 + i.
 * Chunks [0, c1_4) cover src1's channels, the rest src2's (concat order); padded
 * channels are zero.
 */
function packWeights(w, cout, c1, c2) {
    const cin = c1 + c2;
    const cout4 = ceil4$1(cout);
    const c1_4 = ceil4$1(c1);
    const nch = c1_4 + ceil4$1(c2);
    const out = new Float32Array(cout4 * nch * 9 * 16);
    for (let o4 = 0; o4 < cout4; o4++) {
        for (let k = 0; k < nch; k++) {
            for (let t = 0; t < 9; t++) {
                const m = ((o4 * nch + k) * 9 + t) * 16;
                for (let j = 0; j < 4; j++) {
                    let ch;
                    if (k < c1_4)
                        ch = 4 * k + j < c1 ? 4 * k + j : -1;
                    else
                        ch = 4 * (k - c1_4) + j < c2 ? c1 + 4 * (k - c1_4) + j : -1;
                    if (ch < 0)
                        continue;
                    for (let i = 0; i < 4; i++) {
                        const oc = 4 * o4 + i;
                        if (oc >= cout)
                            continue;
                        out[m + j * 4 + i] = w[(oc * cin + ch) * 9 + t];
                    }
                }
            }
        }
    }
    return out;
}
function packBias(b, cout) {
    const out = new Float32Array(ceil4$1(cout) * 4);
    out.set(b.subarray(0, cout));
    return out;
}

const SGM_F32_8 = { M: 8, N: 8, K: 8, T: 'f32', TR: 'f32' };
const ceilTo = (c, n) => Math.ceil(c / n);
const ceil4 = (c) => Math.ceil(c / 4);
const bytes = (t) => (t === 'f16' ? 2 : 4);
function mmaShader(op, f16, tiling, opts = {}) {
    const cfg = opts.config ?? SGM_F32_8;
    const { M, N, K, T, TR } = cfg;
    const emu = !!opts.emulate;
    const { tw, th } = tiling;
    const ns = tiling.ns;
    if (K % 4)
        throw new Error('mma: K must be a multiple of 4');
    if (tw % M)
        throw new Error(`mma tile width must be a multiple of ${M}`);
    if (op.pool && th % 2)
        throw new Error('mma pool needs an even tile height');
    const final = op.dst < 0;
    const coutN = ceilTo(op.cout, N);
    let ob = Math.min(tiling.ob, coutN);
    while (coutN % ob)
        ob--;
    let nso = Math.min(tiling.nso ?? 1, coutN / ob);
    while ((coutN / ob) % nso)
        nso--;
    const ocW = ob * nso * N; // output channels per workgroup
    const ocg = coutN / (ob * nso);
    const k1 = ceilTo(op.c1, K);
    const k2 = ceilTo(op.c2, K);
    const nkb = k1 + k2;
    const KN = K * N;
    const S = f16 ? 'f16' : 'f32'; // storage type of activations
    const segRow = tw / M;
    const segs = segRow * th;
    if (segs % ns)
        throw new Error(`mma: ${segs} segments don't split over ${ns} subgroups`);
    const sps = segs / ns; // segments per subgroup
    const nsg = ns * nso;
    const ttw = tw + 2;
    const tth = th + 2;
    const nq = K / 4; // vec4 quads per staged pixel
    const xtN = tth * ttw * K;
    const otN = th * tw * ocW;
    const shared = T === TR;
    const smem = shared ? Math.max(xtN, otN) * bytes(T) : xtN * bytes(T) + otN * bytes(TR);
    const threads = nsg * 32;
    const X = shared ? 'sm' : 'xs'; // staged input
    const O = shared ? 'sm' : 'os'; // results
    const planar1 = op.src1.kind === 'input';
    const planar2 = op.src2?.kind === 'input';
    const up1 = op.src1.kind === 'tensor' && op.src1.up;
    const c1_4 = ceil4(op.c1);
    const c2_4 = ceil4(op.c2);
    const dstQ = ceil4(op.cout); // packed quads per pixel of dst
    // load 4 channels (chunk q of a source) at (gy, gx) as vec4<T>
    const planarLoad = (s, c, q) => {
        const parts = [];
        for (let j = 0; j < 4; j++) {
            parts.push(`select(0.0, f32(${s}[((b * ${c}u + min(${q} * 4u + ${j}u, ${c - 1}u)) * H + u32(gy)) * W + u32(gx)]), ${q} * 4u + ${j}u < ${c}u)`);
        }
        return `vec4<${T}>(vec4f(${parts.join(', ')}))`;
    };
    const load1 = planar1
        ? planarLoad('s1', op.c1, 'q')
        : up1
            ? `vec4<${T}>(s1[((b * ${c1_4}u + q) * p.sH + u32(gy) / 2u) * p.sW + u32(gx) / 2u])`
            : `vec4<${T}>(s1[((b * ${c1_4}u + q) * H + u32(gy)) * W + u32(gx)])`;
    const valid1 = planar1 ? 'true' : `q < ${c1_4}u`;
    let loadBody = `if (kb < ${k1}u) { let q = kb * ${nq}u + hf; if (${valid1}) { v = ${load1}; } }`;
    if (k2) {
        const load2 = planar2
            ? planarLoad('s2', op.c2, 'q')
            : `vec4<${T}>(s2[((b * ${c2_4}u + q) * H + u32(gy)) * W + u32(gx)])`;
        const valid2 = planar2 ? 'true' : `q < ${c2_4}u`;
        loadBody += ` else { let q = (kb - ${k1}u) * ${nq}u + hf; if (${valid2}) { v = ${load2}; } }`;
    }
    // matrix ops: native built-ins or emulated stand-ins
    const LT = emu ? 'vec2u' : `subgroup_matrix_left<${T}, ${K}, ${M}>`;
    const RT = emu ? 'vec2u' : `subgroup_matrix_right<${T}, ${N}, ${K}>`;
    const ZT = emu ? 'EmuResult' : `subgroup_matrix_result<${TR}, ${N}, ${M}>`;
    const loadL = (off) => (emu ? `vec2u(${off}, ${K}u)` : `subgroupMatrixLoad<${LT}>(&${X}, ${off}, false, ${K}u)`);
    const loadR = (off) => (emu ? `vec2u(${off}, ${N}u)` : `subgroupMatrixLoad<${RT}>(&w, ${off}, false, ${N}u)`);
    const mmaOp = (l, r, c) => (emu ? `emuMma(${l}, ${r}, ${c})` : `subgroupMatrixMultiplyAccumulate(${l}, ${r}, ${c})`);
    const storeOp = (off, v, stride) => (emu ? `emuStore(${off}, ${v}, ${stride}u)` : `subgroupMatrixStore(&${O}, ${off}, ${v}, false, ${stride}u)`);
    const E = Math.ceil((M * N) / 32);
    const emuGuard = (M * N) % 32 ? `if (e >= ${M * N}u) { continue; }\n    ` : '';
    const emuPrelude = emu ? `
// Emulated subgroup matrices (correctness only). Left/right are lazy (offset, stride)
// views read at multiply time: the staged patch and the weights don't change between
// load and multiply. The 32 lanes of a subgroup share the M x N result tile: lane j
// owns elements j, j + 32, ... (${E} each, f32${TR === 'f16' ? ', rounded to f16 after each multiply' : ''}).
alias EmuResult = array<f32, ${E}>;
var<private> emuLane: u32;
fn emuMma(l: vec2u, r: vec2u, acc: EmuResult) -> EmuResult {
  var o = acc;
  for (var j = 0u; j < ${E}u; j++) {
    let e = emuLane + j * 32u;
    ${emuGuard}let i = e / ${N}u;
    let n = e % ${N}u;
    var s = o[j];
    for (var k = 0u; k < ${K}u; k++) { s += f32(${X}[l.x + i * l.y + k]) * f32(w[r.x + k * r.y + n]); }
    o[j] = ${TR === 'f16' ? 'f32(f16(s))' : 's'};
  }
  return o;
}
fn emuStore(off: u32, v: EmuResult, stride: u32) {
  for (var j = 0u; j < ${E}u; j++) {
    let e = emuLane + j * 32u;
    ${emuGuard}${O}[off + (e / ${N}u) * stride + e % ${N}u] = ${TR}(v[j]);
  }
}
` : '';
    const accs = [];
    for (let j = 0; j < sps; j++)
        for (let o = 0; o < ob; o++)
            accs.push(`var c${j}_${o} = ${ZT}();`);
    const mm = [];
    for (let o = 0; o < ob; o++)
        mm.push(`let r${o} = ${loadR(`wb + ${o * nkb * 9 * KN}u`)};`);
    for (let j = 0; j < sps; j++) {
        mm.push(`{ let l = ${loadL(`lb${j} + toff`)};`);
        for (let o = 0; o < ob; o++)
            mm.push(`  c${j}_${o} = ${mmaOp('l', `r${o}`, `c${j}_${o}`)};`);
        mm.push('}');
    }
    const stores = [];
    for (let j = 0; j < sps; j++) {
        for (let o = 0; o < ob; o++)
            stores.push(`${storeOp(`ob${j} + ${o * N}u`, `c${j}_${o}`, ocW)};`);
    }
    const act = (e) => (op.relu ? `clamp(${e}, vec4f(0.0), vec4f(6.0))` : e);
    const rd = (pix) => `(vec4f(f32(${O}[(${pix}) * ${ocW}u + o4 * 4u]), f32(${O}[(${pix}) * ${ocW}u + o4 * 4u + 1u]), f32(${O}[(${pix}) * ${ocW}u + o4 * 4u + 2u]), f32(${O}[(${pix}) * ${ocW}u + o4 * 4u + 3u])))`;
    const ocPad = ocg * ocW > dstQ * 4; // padded output channels past the tensor's quads
    const guardOc = ocPad ? ` && oc4 < ${dstQ}u` : '';
    let epi;
    if (final) {
        // planar NCHW, op.cout channels
        epi = `
  for (var i = li; i < ${th * tw}u; i += ${threads}u) {
    let ry = i / ${tw}u; let rx = i % ${tw}u;
    let y = oy0 + ry; let x = ox0 + rx;
    if (y < H && x < W) {
      ${Array.from({ length: op.cout }, (_, c) => `dst[((b * ${op.cout}u + ${c}u) * H + y) * W + x] = ${S}(f32(${O}[i * ${ocW}u + ${c}u]) + bias[${c >> 2}u][${c & 3}u]);`).join('\n      ')}
    }
  }`;
    }
    else if (op.pool) {
        const ph = th / 2;
        const pw = tw / 2;
        epi = `
  for (var i = li; i < ${ph * pw * (ocW / 4)}u; i += ${threads}u) {
    let o4 = i / ${ph * pw}u; let pix = i % ${ph * pw}u;
    let ry = (pix / ${pw}u) * 2u; let rx = (pix % ${pw}u) * 2u;
    let y = (oy0 + ry) / 2u; let x = (ox0 + rx) / 2u;
    let oc4 = og * ${ocW / 4}u + o4;
    if (y < H / 2u && x < W / 2u${guardOc}) {
      let p0 = ry * ${tw}u + rx;
      let m = max(max(${rd('p0')}, ${rd('p0 + 1u')}), max(${rd(`p0 + ${tw}u`)}, ${rd(`p0 + ${tw + 1}u`)}));
      dst[((b * ${dstQ}u + oc4) * (H / 2u) + y) * (W / 2u) + x] = vec4<${S}>(${act('m + bias[oc4]')});
    }
  }`;
    }
    else {
        epi = `
  for (var i = li; i < ${th * tw * (ocW / 4)}u; i += ${threads}u) {
    let o4 = i / ${th * tw}u; let pix = i % ${th * tw}u;
    let y = oy0 + pix / ${tw}u; let x = ox0 + pix % ${tw}u;
    let oc4 = og * ${ocW / 4}u + o4;
    if (y < H && x < W${guardOc}) {
      dst[((b * ${dstQ}u + oc4) * H + y) * W + x] = vec4<${S}>(${act(`${rd('pix')} + bias[oc4]`)});
    }
  }`;
    }
    const srcDecl = (n, planar) => `@group(0) @binding(${n}) var<storage, read> s${n - 2}: array<${planar ? S : `vec4<${S}>`}>;`;
    // subgroup index: one subgroup = constant; native = subgroup_id (uniform for the
    // matrix rule); emulated = local index / 32 (no uniformity rule applies)
    const sgExpr = nsg === 1 ? '0u' : emu ? 'li / 32u' : 'sgid';
    const enables = [
        emu ? '' : 'enable chromium_experimental_subgroup_matrix;',
        f16 || T === 'f16' || TR === 'f16' ? 'enable f16;' : '',
        !emu && nsg > 1 ? 'enable subgroups;' : '',
        !emu && opts.uniformityOff ? 'diagnostic(off, chromium.subgroup_matrix_uniformity);' : '',
    ].filter(Boolean).join('\n');
    const wgVars = shared
        ? `var<workgroup> sm: array<${T}, ${Math.max(xtN, otN)}>;`
        : `var<workgroup> xs: array<${T}, ${xtN}>;\nvar<workgroup> os: array<${TR}, ${otN}>;`;
    const code = /* wgsl */ `${enables}
// ${op.name} (subgroup matrix ${M}x${N}x${K} ${T} -> ${TR}${emu ? ', EMULATED' : ''}): ${op.c1}${op.c2 ? `+${op.c2}` : ''} -> ${op.cout}${op.pool ? ' +maxpool' : ''}${up1 ? ' (src1 upsampled)' : ''}; tile ${tw}x${th}, ${ns}x${nso} subgroups, ${ob} blocks each
struct P { H: u32, W: u32, sH: u32, sW: u32, ocg: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> w: array<${T}>;
@group(0) @binding(2) var<storage, read> bias: array<vec4f>;
${srcDecl(3, planar1)}
${k2 ? srcDecl(4, planar2) : ''}
@group(0) @binding(5) var<storage, read_write> dst: array<${final ? S : `vec4<${S}>`}>;

${wgVars}
${emuPrelude}
@compute @workgroup_size(${threads}, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32${!emu && nsg > 1 ? ', @builtin(subgroup_id) sgid: u32' : ''}) {
  ${emu ? 'emuLane = li % 32u;' : ''}
  let H = p.H;
  let W = p.W;
  let og = wg.z % p.ocg;
  let b = wg.z / p.ocg;
  let oy0 = wg.y * ${th}u;
  let ox0 = wg.x * ${tw}u;
  let ty0 = i32(oy0) - 1;
  let tx0 = i32(ox0) - 1;
  let sg = ${sgExpr};
  let sp = ${ns === 1 ? '0u' : nso === 1 ? 'sg' : `sg % ${ns}u`};
  let so = ${nso === 1 ? '0u' : ns === 1 ? 'sg' : `sg / ${ns}u`};
  ${Array.from({ length: sps }, (_, j) => `let seg${j} = sp * ${sps}u + ${j}u; let lb${j} = ((seg${j} / ${segRow}u) * ${ttw}u + (seg${j} % ${segRow}u) * ${M}u) * ${K}u; let ob${j} = ((seg${j} / ${segRow}u) * ${tw}u + (seg${j} % ${segRow}u) * ${M}u) * ${ocW}u + so * ${ob * N}u;`).join('\n  ')}
  ${accs.join('\n  ')}
  for (var kb = 0u; kb < ${nkb}u; kb++) {
    for (var i = li; i < ${tth * ttw * nq}u; i += ${threads}u) {
      let pix = i / ${nq}u;
      let hf = i % ${nq}u;
      let gy = ty0 + i32(pix / ${ttw}u);
      let gx = tx0 + i32(pix % ${ttw}u);
      var v = vec4<${T}>(0.0);
      if (gy >= 0 && gy < i32(H) && gx >= 0 && gx < i32(W)) {
        ${loadBody}
      }
      let o = pix * ${K}u + hf * 4u;
      ${X}[o] = v.x; ${X}[o + 1u] = v.y; ${X}[o + 2u] = v.z; ${X}[o + 3u] = v.w;
    }
    workgroupBarrier();
    for (var t = 0u; t < 9u; t++) {
      let toff = ((t / 3u) * ${ttw}u + t % 3u) * ${K}u;
      let wb = (((og * ${nso}u + so) * ${ob * nkb}u + kb) * 9u + t) * ${KN}u;
      ${mm.join('\n      ')}
    }
    workgroupBarrier();
  }
  ${stores.join('\n  ')}
  workgroupBarrier();
  ${epi}
}
`;
    return { code, tiling: { tw, th, ns, ob, nso }, ob, coutN, ocg, k1, nkb, smem };
}
/**
 * Weights for the MMA kernel: per (N-wide oc block, K-wide input block, tap) one
 * row-major K x N [ic][oc] matrix. Input blocks [0, k1) cover src1's channels,
 * the rest src2's; padding is zero.
 */
function packWeightsMma(w, cout, c1, c2, K = 8, N = 8) {
    const cin = c1 + c2;
    const coutN = ceilTo(cout, N);
    const k1 = ceilTo(c1, K);
    const nkb = k1 + ceilTo(c2, K);
    const KN = K * N;
    const out = new Float32Array(coutN * nkb * 9 * KN);
    for (let oN = 0; oN < coutN; oN++) {
        for (let kb = 0; kb < nkb; kb++) {
            for (let t = 0; t < 9; t++) {
                const m = ((oN * nkb + kb) * 9 + t) * KN;
                for (let i = 0; i < K; i++) {
                    let ch;
                    if (kb < k1)
                        ch = K * kb + i < c1 ? K * kb + i : -1;
                    else
                        ch = K * (kb - k1) + i < c2 ? c1 + K * (kb - k1) + i : -1;
                    if (ch < 0)
                        continue;
                    for (let j = 0; j < N; j++) {
                        const oc = N * oN + j;
                        if (oc < cout)
                            out[m + i * N + j] = w[(oc * cin + ch) * 9 + t];
                    }
                }
            }
        }
    }
    return out;
}

const F16 = globalThis.Float16Array;
const bytesOf = (a) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
class WgslRuntime {
    opts;
    name = 'wgsl';
    device;
    /** Per-layer GPU ms of the most recent profiled run (profile: true). */
    lastProfile;
    /** The kernel each layer of the last loaded model runs ('portable' or 'sgm MxNxK T->TR ...'). */
    layerKernels;
    /** The subgroup-matrix config the last load picked (undefined = portable only). */
    matrixConfig;
    constructor(opts = {}) {
        this.opts = opts;
    }
    async load(model) {
        this.device ??= this.opts.device ? Promise.resolve(this.opts.device) : requestMaxDevice();
        const device = await this.device;
        const f16 = model.precision === 'fp16';
        if (f16 && !device.features.has('shader-f16')) {
            throw new Error('WgslRuntime: fp16 needs the shader-f16 feature');
        }
        const res = await fetch(`${this.opts.tzaUrl ?? DEFAULT_TZA_URL}/${model.name}.tza`);
        if (!res.ok)
            throw new Error(`WgslRuntime: failed to load ${model.name}.tza (${res.status})`);
        const weights = parseTZA(await res.arrayBuffer());
        const graph = buildGraph(weights);
        if (graph.inChannels !== model.channels) {
            throw new Error(`WgslRuntime: ${model.name} takes ${graph.inChannels} channels, engine expects ${model.channels}`);
        }
        const profile = !!this.opts.profile && device.features.has('timestamp-query');
        const session = new WgslSession(device, graph, f16, profile, (p) => { this.lastProfile = p; });
        const emulate = !!this.opts.subgroupMatrixEmulate;
        const config = emulate
            ? emulatedConfig(this.opts.subgroupMatrixType, this.opts.subgroupMatrixShape)
            : pickSubgroupMatrixConfig(device, f16, this.opts.subgroupMatrixType, this.opts.subgroupMatrixShape);
        const sm = this.opts.subgroupMatrix ?? 'auto';
        // 'auto' leaves the edge layers (3/6/9 input or 3 output channels, padded to K / N) on the
        // portable kernel: there the padding makes the matrix path slower (M5 Pro, 2026-11-18)
        const useMma = (op) => !!config
            && (Array.isArray(sm) ? sm.includes(op.name) : sm === true
                || (sm === 'auto' && !f16 && op.c1 + op.c2 >= 2 * config.K && op.cout >= config.N));
        // several subgroups per workgroup index them with @builtin(subgroup_id) ('subgroups' feature)
        const multi = emulate || device.features.has('subgroups');
        this.matrixConfig = config;
        this.layerKernels = await session.init(weights, this.opts.tiling, useMma, this.opts.mmaTiling, config && {
            config, emulate, multi,
        });
        return session;
    }
    /** The device is runtime-owned (it outlives model switches). Call on teardown. */
    async destroy() {
        if (this.device && !this.opts.device)
            (await this.device).destroy();
        this.device = undefined;
    }
}
/** The device's f32/f16 subgroup-matrix configs, when it has the feature and 32-wide subgroups. */
function subgroupMatrixConfigs(device) {
    if (!device.features.has('chromium-experimental-subgroup-matrix'))
        return [];
    const info = device.adapterInfo;
    if (!info || info.subgroupMinSize !== 32 || info.subgroupMaxSize !== 32)
        return [];
    const isFloat = (t) => t === 'f32' || t === 'f16';
    return Array.from(info.subgroupMatrixConfigs ?? []).flatMap((c) => {
        const T = c.componentType;
        const TR = c.resultComponentType;
        const [M, N, K] = [c.M, c.N, c.K].map(Number);
        return isFloat(T) && isFloat(TR) && K % 4 === 0 ? [{ M, N, K, T, TR }] : [];
    });
}
const TYPES = { f32: ['f32', 'f32'], f16: ['f16', 'f16'], 'f16-f32': ['f16', 'f32'] };
function pickSubgroupMatrixConfig(device, f16, type = 'auto', shape) {
    const configs = subgroupMatrixConfigs(device);
    const order = type === 'auto' ? (f16 ? ['f16-f32', 'f32'] : ['f32']) : [type];
    for (const t of order) {
        const [T, TR] = TYPES[t];
        const ok = configs.filter((c) => c.T === T && c.TR === TR
            && (!shape || (c.M === shape[0] && c.N === shape[1] && c.K === shape[2])));
        // largest square first (16x16x16 over 16x8x16 on NVIDIA; Apple has 8x8x8 only)
        ok.sort((a, b) => Number(b.M === b.N && b.N === b.K) - Number(a.M === a.N && a.N === a.K) || b.M * b.N * b.K - a.M * a.N * a.K);
        if (ok.length)
            return ok[0];
    }
    return undefined;
}
function emulatedConfig(type = 'auto', shape) {
    const [T, TR] = TYPES[type === 'auto' ? 'f32' : type];
    const [M, N, K] = shape ?? [8, 8, 8];
    return { M, N, K, T, TR };
}
/** Default subgroup-matrix tiling per config shape. */
function mmaTilingFor(op, config, override) {
    // 8x8: two subgroups split the output channels (ob 2 each): ~4 % over one subgroup with
    // ob 4 on M5 Pro, bit-identical. Without the 'subgroups' feature init() falls back to one.
    const base = config.M === 8
        ? { tw: 8, th: 4, ns: 1, ob: 2, nso: 2 }
        : { tw: config.M, th: 4, ns: 1, ob: 2, nso: 1 };
    const { layers, ...all } = override ?? {};
    return { ...base, ...all, ...layers?.[op.name] };
}
/** Default tiling, by layer shape. */
function tilingFor(op, override) {
    const base = { pw: 2, ph: 2, oc4: 2, wgx: 8, wgy: 8 };
    if (op.dst < 0)
        base.oc4 = 1;
    const { layers, ...all } = override ?? {};
    const t = { ...base, ...all, ...layers?.[op.name] };
    if (op.pool) { // the 2x2 max is in-register: even pixel blocks
        t.pw = Math.max(2, t.pw & -2);
        t.ph = Math.max(2, t.ph & -2);
    }
    return t;
}
class WgslSession {
    device;
    graph;
    f16;
    profile;
    onProfile;
    layers = [];
    live = new Set();
    constructor(device, graph, f16, profile, onProfile) {
        this.device = device;
        this.graph = graph;
        this.f16 = f16;
        this.profile = profile;
        this.onProfile = onProfile;
    }
    async init(weights, tiling, useMma, mmaTiling, matrix) {
        const d = this.device;
        const compile = async (op, code, what) => {
            const module = d.createShaderModule({ code, label: op.name });
            return d.createComputePipelineAsync({
                layout: 'auto', compute: { module, entryPoint: 'main' }, label: op.name,
            }).catch(async (err) => {
                const msgs = (await module.getCompilationInfo()).messages
                    .map((m) => `${m.type} ${m.lineNum}:${m.linePos} ${m.message}`).join('\n');
                throw new Error(`WgslRuntime: ${op.name}${what}: ${err}\n${msgs}`);
            });
        };
        const smemMax = d.limits.maxComputeWorkgroupStorageSize;
        this.layers = await Promise.all(this.graph.ops.map(async (op) => {
            const w = weights.get(`${op.name}.weight`);
            const b = weights.get(`${op.name}.bias`);
            let pipeline;
            let wData;
            let ocg = 0;
            let tileW = 0;
            let tileH = 0;
            let kernel = 'portable';
            if (matrix && useMma(op)) {
                const { config: c, emulate, multi } = matrix;
                const t = mmaTilingFor(op, c, mmaTiling);
                if (!multi) {
                    t.ob *= t.nso ?? 1;
                    t.ns = 1;
                    t.nso = 1;
                }
                try {
                    const info = mmaShader(op, this.f16, t, { config: c, emulate });
                    if (info.smem > smemMax)
                        throw new Error(`needs ${info.smem} B of workgroup memory (limit ${smemMax})`);
                    pipeline = await compile(op, info.code, ' (subgroup matrix)');
                    const packed = packWeightsMma(w.data, op.cout, op.c1, op.c2, c.K, c.N);
                    wData = c.T === 'f16' ? new F16(packed) : packed;
                    ocg = info.ocg;
                    tileW = info.tiling.tw;
                    tileH = info.tiling.th;
                    const tl = info.tiling;
                    kernel = `sgm ${c.M}x${c.N}x${c.K} ${c.T}->${c.TR}${emulate ? ' emulated' : ''} ${tl.tw}x${tl.th} ${tl.ns}x${tl.nso}sg ob${tl.ob}`;
                }
                catch (err) {
                    // clean fallback: this layer runs the portable kernel
                    console.warn(`WgslRuntime: ${op.name}: subgroup-matrix kernel unavailable, using the portable kernel. ${err}`);
                    pipeline = undefined;
                }
            }
            if (!pipeline) {
                const info = convShader(op, this.f16, tilingFor(op, tiling));
                pipeline = await compile(op, info.code, '');
                const packed = packWeights(w.data, op.cout, op.c1, op.c2);
                wData = this.f16 ? new F16(packed) : packed;
                ocg = info.cout4 / info.tiling.oc4;
                tileW = info.tileW;
                tileH = info.tileH;
            }
            const wBuf = d.createBuffer({
                size: Math.max(16, wData.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: `${op.name}.w`,
            });
            d.queue.writeBuffer(wBuf, 0, bytesOf(wData)); // byte view: dawn.node sizes a Float16Array view as 1 B/element
            const bData = packBias(b.data, op.cout);
            const bBuf = d.createBuffer({ size: bData.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: `${op.name}.b` });
            d.queue.writeBuffer(bBuf, 0, bytesOf(bData));
            return { op, pipeline, weights: wBuf, bias: bBuf, ocg, tileW, tileH, kernel };
        }));
        return Object.fromEntries(this.layers.map((l) => [l.op.name, l.kernel]));
    }
    async bind(geometry) {
        const { batch: B, tileW: W, tileH: H } = geometry;
        if (W % 16 || H % 16)
            throw new Error(`WgslRuntime: tile ${W}x${H} must be a multiple of 16`);
        const d = this.device;
        const bpe = this.f16 ? 2 : 4;
        const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const input = d.createBuffer({ size: B * this.graph.inChannels * H * W * bpe, usage, label: 'wgsl.input' });
        const output = d.createBuffer({ size: B * 3 * H * W * bpe, usage, label: 'wgsl.output' });
        // intermediates: liveness-shared slots, each sized for its largest tensor
        const { slotOf, slots } = assignSlots(this.graph);
        const slotBytes = new Array(slots).fill(16);
        for (const t of this.graph.tensors) {
            const bytes = B * ceil4$1(t.channels) * (H >> t.level) * (W >> t.level) * 4 * bpe;
            slotBytes[slotOf[t.id]] = Math.max(slotBytes[slotOf[t.id]], bytes);
        }
        const slotBufs = slotBytes.map((size, i) => d.createBuffer({ size, usage: GPUBufferUsage.STORAGE, label: `wgsl.slot${i}` }));
        const tensorBuf = (id) => slotBufs[slotOf[id]];
        const srcBuf = (s) => (s.kind === 'input' ? input : tensorBuf(s.id));
        const owned = [input, output, ...slotBufs];
        const steps = this.layers.map(({ op, pipeline, weights, bias, ocg, tileW, tileH, kernel }) => {
            const h = H >> op.level;
            const w = W >> op.level;
            const params = new Uint32Array([h, w, h >> 1, w >> 1, ocg, 0, 0, 0]);
            const ub = d.createBuffer({ size: params.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
            d.queue.writeBuffer(ub, 0, params);
            owned.push(ub);
            const entries = [
                { binding: 0, resource: { buffer: ub } },
                { binding: 1, resource: { buffer: weights } },
                { binding: 2, resource: { buffer: bias } },
                { binding: 3, resource: { buffer: srcBuf(op.src1) } },
                { binding: 5, resource: { buffer: op.dst < 0 ? output : tensorBuf(op.dst) } },
            ];
            if (op.src2)
                entries.push({ binding: 4, resource: { buffer: srcBuf(op.src2) } });
            const bindGroup = d.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries, label: op.name });
            const groups = [Math.ceil(w / tileW), Math.ceil(h / tileH), B * ocg];
            return { name: op.name, pipeline, bindGroup, groups, kernel, macs: B * h * w * op.cout * (op.c1 + op.c2) * 9 };
        });
        let query;
        if (this.profile) {
            const n = steps.length * 2;
            query = {
                set: d.createQuerySet({ type: 'timestamp', count: n }),
                resolve: d.createBuffer({ size: n * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
                read: d.createBuffer({ size: n * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }),
            };
        }
        const run = async () => {
            const enc = d.createCommandEncoder({ label: 'wgsl.unet' });
            if (query) {
                steps.forEach((s, i) => {
                    const pass = enc.beginComputePass({
                        timestampWrites: { querySet: query.set, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 },
                    });
                    pass.setPipeline(s.pipeline);
                    pass.setBindGroup(0, s.bindGroup);
                    pass.dispatchWorkgroups(...s.groups);
                    pass.end();
                });
                enc.resolveQuerySet(query.set, 0, steps.length * 2, query.resolve, 0);
                enc.copyBufferToBuffer(query.resolve, 0, query.read, 0, steps.length * 16);
            }
            else {
                const pass = enc.beginComputePass();
                for (const s of steps) {
                    pass.setPipeline(s.pipeline);
                    pass.setBindGroup(0, s.bindGroup);
                    pass.dispatchWorkgroups(...s.groups);
                }
                pass.end();
            }
            d.queue.submit([enc.finish()]);
            if (query) {
                await query.read.mapAsync(GPUMapMode.READ);
                const t = new BigUint64Array(query.read.getMappedRange().slice(0));
                query.read.unmap();
                this.onProfile(steps.map((s, i) => ({ name: s.name, ms: Number(t[2 * i + 1] - t[2 * i]) / 1e6, kernel: s.kernel, macs: s.macs })));
            }
        };
        const binding = {
            geometry, input, output, run,
            release: () => {
                if (!this.live.delete(binding))
                    return;
                for (const b of owned)
                    b.destroy();
                if (query) {
                    query.set.destroy();
                    query.resolve.destroy();
                    query.read.destroy();
                }
            },
        };
        this.live.add(binding);
        return binding;
    }
    release() {
        for (const b of [...this.live])
            b.release();
        for (const l of this.layers) {
            l.weights.destroy();
            l.bias.destroy();
        }
        this.layers = [];
    }
}
async function requestMaxDevice() {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter)
        throw new Error('WgslRuntime: WebGPU adapter unavailable');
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
        label: 'denoiser-wgsl',
    });
}

export { WgslRuntime, buildGraph, convShader, mmaShader, packWeightsMma, subgroupMatrixConfigs };
//# sourceMappingURL=wgsl.mjs.map
