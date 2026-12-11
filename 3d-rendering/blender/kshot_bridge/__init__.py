# K·Shot Bridge — renders K·Shot scenes with Blender (EEVEE or Cycles).
#
# K·Shot (https://kyuil71.github.io/programs/3d-rendering/) runs in the browser. When this add-on is
# enabled, Blender listens on http://127.0.0.1:8765 (this computer only). K·Shot sends the scene
# (glTF model with materials and labels, environment HDR, camera, lights, render settings);
# Blender renders it and K·Shot downloads the finished PNG.
#
# SPDX-License-Identifier: GPL-3.0-or-later

import bpy
import json
import math
import os
import queue
import struct
import tempfile
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mathutils import Matrix, Vector

ADDON_VERSION = "1.0.0"
PORT = 8765
KSHOT_URL = "https://kyuil71.github.io/programs/3d-rendering/"
SCENE_NAME = "K·Shot"
WORLD_NAME = "K·Shot World"
MAX_BODY = 1536 * 1024 * 1024
ALLOWED_ORIGINS = ("https://kyuil71.github.io",)

WORK = os.path.join(tempfile.gettempdir(), "kshot_bridge")

# three.js (Y up) -> Blender (Z up): (x, y, z) -> (x, -z, y), same as Blender's glTF importer
C = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))


def v3(a):
    return Vector((a[0], -a[2], a[1]))


def m4(e):  # three.js column-major elements -> Blender world matrix
    m = Matrix(((e[0], e[4], e[8], e[12]), (e[1], e[5], e[9], e[13]), (e[2], e[6], e[10], e[14]), (e[3], e[7], e[11], e[15])))
    return C @ m


# ------------------------------------------------------------------ shared state (guarded by LOCK)
LOCK = threading.Lock()
JOBS = {}            # id -> job dict
PENDING = queue.Queue()
S = {"server": None, "thread": None, "error": "", "current": None, "info": {}, "last": ""}


def job_public(j):
    return {k: j[k] for k in ("id", "state", "progress", "msg", "error", "engine", "seconds", "samples", "device", "w", "h") if k in j}


def origin_ok(o):
    if not o:
        return True  # same-machine tools (curl) send no Origin
    return o in ALLOWED_ORIGINS or o == "null" or o.startswith("http://localhost") or o.startswith("http://127.0.0.1")


# ------------------------------------------------------------------ HTTP server (background thread, never touches bpy)
class Handler(BaseHTTPRequestHandler):
    server_version = "KShotBridge/" + ADDON_VERSION

    def log_message(self, *a):
        pass

    def _cors(self):
        o = self.headers.get("Origin")
        if o and origin_ok(o):
            self.send_header("Access-Control-Allow-Origin", o)
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Max-Age", "600")

    def _send(self, code, body=b"", ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _guard(self):
        if not origin_ok(self.headers.get("Origin")):
            self._send(403, {"error": "origin not allowed"})
            return False
        return True

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if not self._guard():
            return
        p = self.path.split("?")[0].rstrip("/")
        if p in ("", "/ping"):
            with LOCK:
                busy = S["current"]
                waiting = PENDING.qsize()
                info = dict(S["info"])
            info.update({"ok": True, "app": "kshot-bridge", "addon": ADDON_VERSION, "busy": busy, "queue": waiting})
            return self._send(200, info)
        parts = p.split("/")
        if len(parts) >= 3 and parts[1] == "job":
            with LOCK:
                j = JOBS.get(parts[2])
                if not j:
                    return self._send(404, {"error": "no such job"})
                if len(parts) == 4 and parts[3] == "image":
                    if j["state"] != "done" or not j.get("png"):
                        return self._send(409, {"error": "not ready"})
                    return self._send(200, j["png"], "image/png")
                return self._send(200, job_public(j))
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._guard():
            return
        p = self.path.split("?")[0].rstrip("/")
        if p == "/render":
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n <= 8 or n > MAX_BODY:
                    return self._send(413, {"error": "bad size"})
                body = self.rfile.read(n)
                if body[:4] != b"KSB1":
                    return self._send(400, {"error": "bad payload"})
                jl = struct.unpack("<I", body[4:8])[0]
                spec = json.loads(body[8:8 + jl].decode("utf-8"))
                data = memoryview(body)[8 + jl:]
                blobs = {}
                for k, (off, ln) in (spec.get("blobs") or {}).items():
                    blobs[k] = bytes(data[off:off + ln])
            except Exception as e:  # noqa: BLE001
                return self._send(400, {"error": "bad payload: %s" % e})
            jid = uuid.uuid4().hex[:12]
            j = {"id": jid, "state": "queued", "progress": 0.0, "msg": "대기 중", "error": "", "engine": spec.get("engine", "cycles"),
                 "w": spec.get("w"), "h": spec.get("h"), "spec": spec, "blobs": blobs, "cancel": False, "t0": time.time()}
            with LOCK:
                # keep memory bounded: forget old finished jobs
                old = sorted((x for x in JOBS.values() if x["state"] in ("done", "error", "cancelled")), key=lambda x: x["t0"])
                for x in old[:-6]:
                    JOBS.pop(x["id"], None)
                JOBS[jid] = j
            PENDING.put(jid)
            return self._send(200, {"id": jid})
        parts = p.split("/")
        if len(parts) == 4 and parts[1] == "job" and parts[3] == "cancel":
            with LOCK:
                j = JOBS.get(parts[2])
                if j:
                    j["cancel"] = True
                    if j["state"] == "queued":
                        j["state"], j["msg"] = "cancelled", "취소됨"
            return self._send(200, {"ok": True})
        self._send(404, {"error": "not found"})


def start_server():
    if S["server"]:
        return True
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError as e:
        S["error"] = "포트 %d을(를) 열 수 없습니다: %s" % (PORT, e)
        print("[K·Shot Bridge]", S["error"])
        return False
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, name="kshot-bridge", daemon=True)
    t.start()
    S.update(server=srv, thread=t, error="")
    print("[K·Shot Bridge] listening on http://127.0.0.1:%d" % PORT)
    return True


def stop_server():
    srv = S["server"]
    if srv:
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:  # noqa: BLE001
            pass
    S.update(server=None, thread=None)


# ------------------------------------------------------------------ device detection (main thread)
def detect_devices():
    info = {"blender": bpy.app.version_string, "device": "CPU", "gpu": "", "eevee": True}
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        types = [t[0] for t in prefs.get_device_types(bpy.context)]
        cur = prefs.compute_device_type
        order = ([cur] if cur and cur != "NONE" else []) + [t for t in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL") if t != cur]
        for t in order:
            if t not in types:
                continue
            try:
                prefs.compute_device_type = t
                prefs.get_devices()
            except Exception:  # noqa: BLE001
                continue
            devs = [d for d in prefs.devices if d.type == t]
            if devs:
                if not any(d.use for d in devs):
                    for d in devs:
                        d.use = True
                info["device"] = t
                info["gpu"] = ", ".join(d.name for d in devs if d.use)
                break
        else:
            prefs.compute_device_type = cur or "NONE"
    except Exception as e:  # noqa: BLE001
        info["deviceError"] = str(e)
    with LOCK:
        S["info"] = info
    return info


# ------------------------------------------------------------------ scene building (main thread)
def ensure_scene():
    sc = bpy.data.scenes.get(SCENE_NAME) or bpy.data.scenes.new(SCENE_NAME)
    for o in list(sc.collection.all_objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for c in list(sc.collection.children_recursive):
        bpy.data.collections.remove(c)
    # free data blocks created by earlier K·Shot jobs (only ours, never the user's)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.cameras, bpy.data.lights, bpy.data.node_groups, bpy.data.textures):
        for d in list(coll):
            if d.get("kshot") and d.users == 0:
                coll.remove(d)
    return sc


def tag_new(before):
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.cameras, bpy.data.lights, bpy.data.node_groups, bpy.data.textures):
        for d in coll:
            if d.as_pointer() not in before:
                d["kshot"] = 1


def snapshot_ids():
    s = set()
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.cameras, bpy.data.lights, bpy.data.node_groups, bpy.data.textures):
        s.update(d.as_pointer() for d in coll)
    return s


def ctx_override(sc):
    kw = {"scene": sc, "view_layer": sc.view_layers[0], "collection": sc.collection}
    wm = bpy.context.window_manager
    if not bpy.app.background and wm and wm.windows:
        win = wm.windows[0]
        try:
            win.scene = sc       # show the K·Shot scene in Blender so the user can look at it
        except Exception:  # noqa: BLE001
            pass
        kw["window"] = win
    return bpy.context.temp_override(**kw)


def import_glb(sc, path):
    with ctx_override(sc):
        bpy.ops.import_scene.gltf(filepath=path, import_shading="NORMALS", merge_vertices=False)
    for o in list(sc.collection.all_objects):
        if o.type != "MESH":
            continue
        for slot in o.material_slots:
            m = slot.material
            if not m or not m.use_nodes:
                continue
            pb = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if pb is not None and not m.get("kshot_fixed"):
                m["kshot_fixed"] = 1
                # three.js uses the broad Charlie sheen; Blender's microfiber sheen needs a rougher setting to look the same
                sw, sr = pb.inputs.get("Sheen Weight"), pb.inputs.get("Sheen Roughness")
                if sw is not None and sr is not None and sw.default_value > 0 and not sr.is_linked:
                    sr.default_value = min(1.0, sr.default_value + 0.4)
                tw = pb.inputs.get("Transmission Weight") or pb.inputs.get("Transmission")
                if tw is not None and not tw.is_linked and tw.default_value > 0:
                    for attr, val in (("use_raytrace_refraction", True), ("surface_render_method", "DITHERED")):
                        try:
                            setattr(m, attr, val)
                        except Exception:  # noqa: BLE001
                            pass


def build_world(sc, spec, env_path):
    E = spec.get("env") or {}
    w = bpy.data.worlds.get(WORLD_NAME) or bpy.data.worlds.new(WORLD_NAME)
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    out = N("ShaderNodeOutputWorld")
    out.location = (900, 0)
    bg = N("ShaderNodeBackground")
    bg.location = (450, 0)
    bg.inputs["Strength"].default_value = float(E.get("intensity", 1.0))
    if env_path:
        img = bpy.data.images.load(env_path, check_existing=False)
        img["kshot"] = 1
        try:            # keep the pixels inside Blender and leave no temp files behind
            img.pack()
            os.remove(env_path)
        except Exception:  # noqa: BLE001
            pass
        tc = N("ShaderNodeTexCoord")
        tc.location = (-600, 0)
        mp = N("ShaderNodeMapping")
        mp.location = (-400, 0)
        mp.inputs["Rotation"].default_value[2] = -float(E.get("rotation", 0.0))
        tx = N("ShaderNodeTexEnvironment")
        tx.location = (-150, 0)
        tx.image = img
        L(tc.outputs["Generated"], mp.inputs["Vector"])
        L(mp.outputs["Vector"], tx.inputs["Vector"])
        L(tx.outputs["Color"], bg.inputs["Color"])
    else:
        bg.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1)
    bgmode = E.get("bg", "env")
    if bgmode in ("color", "gradient"):
        # what the camera sees directly; reflections and lighting still come from the environment
        cam_bg = N("ShaderNodeBackground")
        cam_bg.location = (450, -260)
        top, bot = E.get("bgTop") or E.get("bgColor"), E.get("bgBottom") or E.get("bgColor")
        if bgmode == "color":
            c = E.get("bgColor", [0.5, 0.5, 0.5])
            cam_bg.inputs["Color"].default_value = (c[0], c[1], c[2], 1)
        else:
            tc2 = N("ShaderNodeTexCoord")
            tc2.location = (-600, -420)
            sep = N("ShaderNodeSeparateXYZ")
            sep.location = (-420, -420)
            asin = N("ShaderNodeMath")
            asin.operation = "ARCSINE"
            asin.location = (-250, -420)
            mr = N("ShaderNodeMapRange")
            mr.location = (-80, -420)
            mr.interpolation_type = "SMOOTHSTEP"
            # three.js: s = asin(y)/pi + .5, t = smoothstep(.15, .85, s)  ->  asin(y) in [-.35pi, .35pi]
            mr.inputs["From Min"].default_value = (0.15 - 0.5) * math.pi
            mr.inputs["From Max"].default_value = (0.85 - 0.5) * math.pi
            mix = N("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.location = (150, -420)
            ca = [i for i in mix.inputs if i.type == "RGBA"]
            ca[0].default_value = (bot[0], bot[1], bot[2], 1)
            ca[1].default_value = (top[0], top[1], top[2], 1)
            L(tc2.outputs["Generated"], sep.inputs["Vector"])
            L(sep.outputs["Z"], asin.inputs[0])
            L(asin.outputs["Value"], mr.inputs["Value"])
            L(mr.outputs["Result"], mix.inputs["Factor"])
            L(next(o for o in mix.outputs if o.type == "RGBA"), cam_bg.inputs["Color"])
        lp = N("ShaderNodeLightPath")
        lp.location = (450, 260)
        ms = N("ShaderNodeMixShader")
        ms.location = (700, 0)
        L(lp.outputs["Is Camera Ray"], ms.inputs["Fac"])
        L(bg.outputs["Background"], ms.inputs[1])
        L(cam_bg.outputs["Background"], ms.inputs[2])
        L(ms.outputs["Shader"], out.inputs["Surface"])
    else:
        L(bg.outputs["Background"], out.inputs["Surface"])


def build_camera(sc, spec):
    cs = spec["camera"]
    cd = bpy.data.cameras.new("K·Shot Camera")
    cd["kshot"] = 1
    cd.sensor_fit = "AUTO"
    cd.sensor_width = 35.0      # three.js filmGauge 35 mm on the longer side
    cd.lens = float(cs.get("focal", 50))
    cd.clip_start = max(1e-4, float(cs.get("near", 0.1)))
    cd.clip_end = max(cd.clip_start * 10, float(cs.get("far", 1e5)))
    if cs.get("dof"):
        cd.dof.use_dof = True
        cd.dof.focus_distance = float(cs.get("focus", 300))
        # same aperture as K·Shot's path tracer (radius = focal / f-stop / 2 · 1e-3 scene units), so the blur matches the preview
        cd.dof.aperture_fstop = max(0.01, float(cs.get("fStop", 4)))
        cd.dof.aperture_blades = int(cs.get("blades", 0)) if int(cs.get("blades", 0)) >= 3 else 0
    ob = bpy.data.objects.new("K·Shot Camera", cd)
    sc.collection.objects.link(ob)
    ob.matrix_world = m4(cs["matrix"])
    sc.camera = ob


def build_lights(sc, spec):
    for i, Ls in enumerate(spec.get("lights") or []):
        t = Ls.get("type", "point")
        col = Ls.get("color", [1, 1, 1])
        I = float(Ls.get("intensity", 1))
        if t == "area":
            ld = bpy.data.lights.new("K·Shot Area %d" % (i + 1), "AREA")
            ld.shape = "RECTANGLE"
            ld.size, ld.size_y = float(Ls.get("width", 1)), float(Ls.get("height", 1))
            ld.energy = I * ld.size * ld.size_y * math.pi       # luminance -> radiant power
        elif t == "spot":
            ld = bpy.data.lights.new("K·Shot Spot %d" % (i + 1), "SPOT")
            ld.energy = I * 4 * math.pi                          # intensity -> power
            ld.spot_size = min(math.pi, 2 * float(Ls.get("angle", 0.5)))
            ld.spot_blend = float(Ls.get("penumbra", 0.35))
            ld.shadow_soft_size = float(Ls.get("radius", 0))
        else:
            ld = bpy.data.lights.new("K·Shot Point %d" % (i + 1), "POINT")
            ld.energy = I * 4 * math.pi
            ld.shadow_soft_size = float(Ls.get("radius", 0))
        ld["kshot"] = 1
        ld.color = (col[0], col[1], col[2])
        ob = bpy.data.objects.new(ld.name, ld)
        sc.collection.objects.link(ob)
        if t == "area":
            ob.matrix_world = m4(Ls["matrix"])
        else:
            p = v3(Ls["position"])
            ob.location = p
            if t == "spot" and Ls.get("target"):
                d = v3(Ls["target"]) - p
                if d.length > 1e-9:
                    ob.rotation_mode = "QUATERNION"
                    ob.rotation_quaternion = d.to_track_quat("-Z", "Y")


def build_ground(sc, spec):
    G = spec.get("ground") or {}
    gob = next((o for o in sc.collection.all_objects if o.name.startswith("KShot_Ground")), None)
    if G.get("mode") == "contact" and spec.get("engine") == "cycles":
        # real ray-traced shadows instead of K·Shot's baked contact shadow
        if gob:
            bpy.data.objects.remove(gob, do_unlink=True)
        s = float(G.get("size", 1000))
        me = bpy.data.meshes.new("K·Shot Shadow Catcher")
        me["kshot"] = 1
        h = s / 2
        me.from_pydata([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [], [(0, 1, 2, 3)])
        ob = bpy.data.objects.new("K·Shot Shadow Catcher", me)
        sc.collection.objects.link(ob)
        ob.location = v3(G.get("center", [0, 0, 0]))
        ob.is_shadow_catcher = True
        ob.visible_glossy = False


def engine_id(name):
    items = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    if name == "cycles":
        return "CYCLES"
    for e in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        if e in items:
            return e
    return "BLENDER_EEVEE"


def setp(obj, attr, val):
    try:
        setattr(obj, attr, val)
        return True
    except Exception:  # noqa: BLE001
        return False


def apply_settings(sc, spec):
    r = sc.render
    r.engine = engine_id(spec.get("engine", "cycles"))
    r.resolution_x, r.resolution_y = int(spec["w"]), int(spec["h"])
    r.resolution_percentage = 100
    r.pixel_aspect_x = r.pixel_aspect_y = 1
    r.film_transparent = bool(spec.get("transparent"))
    r.use_border = False
    im = r.image_settings
    setp(im, "file_format", "PNG")
    setp(im, "color_mode", "RGBA")
    setp(im, "color_depth", "8")
    setp(im, "compression", 15)
    vs = sc.view_settings
    tone = {"agx": ["AgX"], "aces": ["ACES 2.0", "ACES 1.3", "Filmic"], "neutral": ["Khronos PBR Neutral", "Standard"], "linear": ["Standard"]}.get(spec.get("tone", "agx"), ["AgX"])
    setp(sc.display_settings, "display_device", "sRGB")
    for t in tone:
        if setp(vs, "view_transform", t):
            break
    setp(vs, "look", "None")
    vs.exposure = float(spec.get("ev", 0))
    vs.gamma = 1.0
    setp(vs, "use_curve_mapping", False)
    samples = int(spec.get("samples", 256))
    if r.engine == "CYCLES":
        cy = sc.cycles
        cy.samples = max(1, samples)
        setp(cy, "use_adaptive_sampling", True)
        setp(cy, "time_limit", float(spec.get("timeLimit", 0)))
        setp(cy, "use_denoising", bool(spec.get("denoise", True)))
        setp(cy, "denoiser", "OPENIMAGEDENOISE")
        setp(cy, "denoising_input_passes", "RGB_ALBEDO_NORMAL")
        b = int(spec.get("bounces", 8))
        setp(cy, "max_bounces", max(b, int(spec.get("transBounces", 12))))
        setp(cy, "diffuse_bounces", min(b, 6))
        setp(cy, "glossy_bounces", b)
        setp(cy, "transmission_bounces", int(spec.get("transBounces", 12)))
        setp(cy, "transparent_max_bounces", 16)
        setp(cy, "blur_glossy", float(spec.get("filterGlossy", 0.25)) * 4)
        setp(cy, "caustics_reflective", True)
        setp(cy, "caustics_refractive", True)
        info = S["info"]
        gpu = info.get("device", "CPU") != "CPU"
        cy.device = "GPU" if gpu else "CPU"
        setp(cy, "denoising_use_gpu", gpu)
        return ("GPU · " + info.get("gpu", "")) if gpu else "CPU"
    ee = sc.eevee
    setp(ee, "taa_render_samples", max(1, min(samples, 512)))
    setp(ee, "use_raytracing", True)
    setp(ee, "use_shadows", True)
    setp(ee, "shadow_ray_count", 2)
    setp(ee, "shadow_step_count", 8)
    opts = getattr(ee, "ray_tracing_options", None)
    if opts is not None:
        setp(opts, "resolution_scale", "1")
        setp(opts, "use_denoise", True)
    setp(ee, "use_gtao", True)
    return "GPU (EEVEE)"


def build(job):
    spec, blobs = job["spec"], job["blobs"]
    os.makedirs(WORK, exist_ok=True)
    sc = ensure_scene()
    before = snapshot_ids()
    glb = os.path.join(WORK, "scene.glb")
    with open(glb, "wb") as f:
        f.write(blobs["glb"])
    env_path = None
    if blobs.get("env"):
        env_path = os.path.join(WORK, "env_%s.hdr" % job["id"])
        with open(env_path, "wb") as f:
            f.write(blobs["env"])
    import_glb(sc, glb)
    build_world(sc, spec, env_path)
    build_camera(sc, spec)
    build_lights(sc, spec)
    build_ground(sc, spec)
    dev = apply_settings(sc, spec)
    tag_new(before)
    return sc, dev


# ------------------------------------------------------------------ render driver (main thread, timer)
R = {"job": None, "sc": None, "mode": "", "done": None, "t_start": 0.0, "prev_display": None}


def set_job(j, **kw):
    with LOCK:
        j.update(kw)


def on_stats(*args):
    j = R["job"]
    if not j:
        return
    s = next((a for a in args if isinstance(a, str)), "")
    if not s:
        return
    frac = None
    try:
        if "Sample " in s:          # Cycles: "Sample 34/256"
            a, b = s.split("Sample ")[1].split("|")[0].split()[0].split("/")
            frac = int(a) / max(1, int(b))
        elif "Rendering " in s and " samples" in s:   # EEVEE: "Rendering 25 / 64 samples"
            t = s.split("Rendering ")[1].split(" samples")[0].replace(" ", "").split("/")
            frac = int(t[0]) / max(1, int(t[1]))
    except Exception:  # noqa: BLE001
        frac = None
    msg = s.split("|")[-1].strip() or s
    with LOCK:
        if frac is not None:
            j["progress"] = max(j.get("progress", 0), min(1.0, frac))
        j["msg"] = msg


def on_complete(*_):
    R["done"] = "ok"


def on_cancel(*_):
    R["done"] = "cancel"


def add_handlers():
    for h, f in ((bpy.app.handlers.render_stats, on_stats), (bpy.app.handlers.render_complete, on_complete), (bpy.app.handlers.render_cancel, on_cancel)):
        if f not in h:
            h.append(f)


def remove_handlers():
    for h, f in ((bpy.app.handlers.render_stats, on_stats), (bpy.app.handlers.render_complete, on_complete), (bpy.app.handlers.render_cancel, on_cancel)):
        while f in h:
            h.remove(f)


def finish(ok):
    j, sc = R["job"], R["sc"]
    remove_handlers()
    if R["prev_display"] is not None:
        setp(bpy.context.preferences.view, "render_display_type", R["prev_display"])
        R["prev_display"] = None
    try:
        if not ok:
            raise RuntimeError("Blender에서 렌더가 취소되었습니다.")
        img = bpy.data.images.get("Render Result")
        if img is None:
            raise RuntimeError("렌더 결과가 없습니다.")
        out = os.path.join(WORK, "result_%s.png" % j["id"])
        img.save_render(out, scene=sc)
        with open(out, "rb") as f:
            png = f.read()
        try:
            os.remove(out)
        except OSError:
            pass
        secs = time.time() - R["t_start"]
        set_job(j, state="done", progress=1.0, png=png, seconds=round(secs, 2), msg="완료")
        S["last"] = "%s %dx%d · %.1f초" % ("Cycles" if j["engine"] == "cycles" else "EEVEE", j["w"], j["h"], secs)
    except Exception as e:  # noqa: BLE001
        set_job(j, state="error" if ok else "cancelled", error=str(e), msg=str(e))
    finally:
        set_job(j, blobs={})
        with LOCK:
            S["current"] = None
        R.update(job=None, sc=None, mode="", done=None)
        if bpy.context.screen:
            for a in bpy.context.screen.areas:
                a.tag_redraw()


def start_job(jid):
    with LOCK:
        j = JOBS.get(jid)
        if not j or j["state"] != "queued":
            return
        j["state"], j["msg"] = "building", "장면 만드는 중 (모델·소재·환경)…"
        S["current"] = jid
    R.update(job=j, done=None)
    try:
        sc, dev = build(j)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        set_job(j, state="error", error="장면을 만들지 못했습니다: %s" % e, blobs={})
        with LOCK:
            S["current"] = None
        R.update(job=None)
        return
    R["sc"] = sc
    set_job(j, state="rendering", msg="렌더 시작", device=dev, samples=j["spec"].get("samples"))
    add_handlers()
    R["t_start"] = time.time()
    wm = bpy.context.window_manager
    if not bpy.app.background and wm and wm.windows:
        # interactive Blender: render as a background job so Blender stays responsive (Esc cancels)
        try:
            prefs_view = bpy.context.preferences.view
            R["prev_display"] = prefs_view.render_display_type
            prefs_view.render_display_type = "NONE"
            win = wm.windows[0]
            with bpy.context.temp_override(window=win, scene=sc):
                res = bpy.ops.render.render("INVOKE_DEFAULT", scene=sc.name)
            if "RUNNING_MODAL" in res or "FINISHED" in res:
                R["mode"] = "job"
                return
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        if R["prev_display"] is not None:
            setp(bpy.context.preferences.view, "render_display_type", R["prev_display"])
            R["prev_display"] = None
    # background Blender (or invoke not possible): blocking render
    R["mode"] = "exec"
    try:
        bpy.ops.render.render(scene=sc.name)
        finish(True)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        set_job(j, msg=str(e))
        finish(False)


def tick():
    try:
        if R["job"] is not None and R["mode"] == "job":
            j = R["job"]
            running = bpy.app.is_job_running("RENDER")
            if R["done"] is not None or (not running and time.time() - R["t_start"] > 1.0):
                finish(R["done"] != "cancel")
            elif j.get("cancel") and running:
                pass  # Blender has no API to stop a render job; the user presses Esc in Blender
            return 0.2
        if R["job"] is None:
            try:
                jid = PENDING.get_nowait()
            except queue.Empty:
                return 0.25
            with LOCK:
                j = JOBS.get(jid)
                skip = (not j) or j.get("cancel")
            if not skip:
                start_job(jid)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        with LOCK:
            S["current"] = None
        R.update(job=None, sc=None, mode="", done=None)
    return 0.2


# ------------------------------------------------------------------ UI
class KSHOT_OT_start(bpy.types.Operator):
    bl_idname = "kshot.bridge_start"
    bl_label = "연결 시작"
    bl_description = "K·Shot에서 렌더 요청을 받기 시작합니다 (127.0.0.1:%d)" % PORT

    def execute(self, context):
        detect_devices()
        if not start_server():
            self.report({"ERROR"}, S["error"])
            return {"CANCELLED"}
        return {"FINISHED"}


class KSHOT_OT_stop(bpy.types.Operator):
    bl_idname = "kshot.bridge_stop"
    bl_label = "연결 중지"

    def execute(self, context):
        stop_server()
        return {"FINISHED"}


class KSHOT_OT_open(bpy.types.Operator):
    bl_idname = "kshot.open_web"
    bl_label = "K·Shot 열기"

    def execute(self, context):
        import webbrowser
        webbrowser.open(KSHOT_URL)
        return {"FINISHED"}


class KSHOT_PT_panel(bpy.types.Panel):
    bl_label = "K·Shot 연결"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "render"

    def draw(self, context):
        col = self.layout.column(align=True)
        if S["server"]:
            col.label(text="실행 중 — 127.0.0.1:%d" % PORT, icon="CHECKMARK")
            cur = S["current"]
            if cur:
                j = JOBS.get(cur, {})
                col.label(text="렌더 중 %d%% — %s" % (int(100 * j.get("progress", 0)), j.get("msg", "")), icon="RENDER_STILL")
            elif S["last"]:
                col.label(text="마지막 렌더: " + S["last"])
            info = S["info"]
            col.label(text="Cycles 장치: " + (info.get("gpu") or "CPU"), icon="PREFERENCES")
            col.operator("kshot.bridge_stop", icon="PAUSE")
        else:
            col.label(text=S["error"] or "중지됨", icon="ERROR" if S["error"] else "PAUSE")
            col.operator("kshot.bridge_start", icon="PLAY")
        col.separator()
        col.operator("kshot.open_web", icon="URL")


CLASSES = (KSHOT_OT_start, KSHOT_OT_stop, KSHOT_OT_open, KSHOT_PT_panel)


def _late_start():
    detect_devices()
    start_server()
    return None


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    if not bpy.app.timers.is_registered(tick):
        bpy.app.timers.register(tick, first_interval=0.5, persistent=True)
    # preferences are not fully available while add-ons load at startup
    bpy.app.timers.register(_late_start, first_interval=0.3)


def unregister():
    stop_server()
    remove_handlers()
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
