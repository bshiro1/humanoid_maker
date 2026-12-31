"""The packages for game engines, as far as they can be checked without the engines. python tests/test_engines.py [--unreal-only]"""
import ast
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import numpy as np  # noqa: E402
import standin  # noqa: E402

from hm import export, model, poses  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.export import motion, validate  # noqa: E402

OUT = pathlib.Path(tempfile.mkdtemp(prefix="hm_engines_test_"))
ch = Character({"name": "Testa", "seed": 3, "params": {"shoes.item": "none"}})  # barefoot: the stand-in wears no shoes, and chance may choose high heels
F = standin.install(ch, 256)


def test_files_beside_the_model():
    r = export.export(ch, OUT, tiers=(3, 4), features=F, engine="godot", scene_options={"texture_size": 1024}, name="Testa")
    js = json.loads((OUT / "Testa.humanoid.json").read_text("utf8"))
    assert r["ok"] and [f["file"] for f in js["files"] if f["format"] == "glb"] == ["Testa.glb"], "all levels belong in one file"
    assert all((OUT / f).exists() for t in js["textures"].values() for f in t.values())
    assert {"happy", "angry"} <= set(js["expressions"]["moods"]) and len(js["expressions"]["visemes"]) == 15
    for t in js["materials"].values():
        for L in t.values():
            assert set(L.get("side", {}).values()) <= set(js["textures"][next(k for k, v in js["materials"].items() if v is t)])


def test_clips():
    """A pose sent through a clip and read back from the file must equal our own posed body."""
    b = model.base()
    from scipy.spatial.transform import Rotation

    rot = poses.pose({"pose.name": "walk"}, ch.shape.J)
    q = np.tile([0, 0, 0, 1.0], (2, len(b.joint_names), 1))
    for n, r in rot.items():
        r = np.asarray(r, float)
        q[1, b.joint_names.index(n)] = (Rotation.from_matrix(r) if r.ndim == 2 else Rotation.from_rotvec(r)).as_quat()
    clip = dict(name="walk", fps=30, loop=True, joints=q, root=np.zeros((2, 3)), morphs={"jawOpen": np.array([0, .5])})
    o = export.options("godot", features=F)
    sc = export.rest_scene(ch, 3, o)
    rig = export.make_rig(ch, [sc], o, (3,))
    turns, place = motion.local(ch.shape.J, rig, o, clip)
    W = np.array(rig.local())
    from scipy.spatial.transform import Rotation as R

    W[:, :3, :3] = R.from_quat(turns[1]).as_matrix()
    W[rig.index("hips"), :3, 3] = place[1]
    for i, p in enumerate(rig.parents):
        W[i] = W[p] @ W[i] if p >= 0 else W[i]
    G = model.pose_transforms(ch.shape.J, rot)[0]
    far = {s: np.linalg.norm(W[i, :3, 3] - G[b.joint_names.index(s), :3, 3]) for i, s in enumerate(rig.source) if rig.kind[i] == "main" and s in b.joint_names}
    assert max(far.values()) < 2e-3, sorted(far.items(), key=lambda x: -x[1])[:3]
    fake = types.ModuleType("hm.motion")
    fake.sample, fake.sources = lambda ch, names: [clip], lambda names=None: []
    with mock.patch.dict(sys.modules, {"hm.motion": fake}), mock.patch.object(sys.modules["hm"], "motion", fake, create=True):
        r = export.export(ch, OUT / "clip", tiers=3, features=F, engine="three", name="c", animations="walk", wrinkle_maps=False)
    js = validate.Glb(r["files"][0]["file"]).js
    assert r["ok"], r["warnings"]
    assert js["animations"][0]["name"] == "walk" and {c["target"]["path"] for c in js["animations"][0]["channels"]} == {"rotation", "translation", "weights"}


def test_words_become_clips():
    """says: two sentences, two clips whose lips move, for engines without our say()"""
    r = export.export(ch, OUT / "says", tiers=4, features=F, engine="unreal", name="s", says="Hello there! | Who are you?")
    assert r["ok"], r["warnings"]
    g = validate.Glb(r["files"][0]["file"])
    clips = {a["name"]: a for a in g.js["animations"]}
    assert list(clips) == ["say_1", "say_2"] and not clips["say_1"]["extras"]["loop"], list(clips)
    for a in clips.values():
        w = [a["samplers"][c["sampler"]] for c in a["channels"] if c["target"]["path"] == "weights"]
        t = g.accessor(a["samplers"][0]["input"])
        assert w and max(float(g.accessor(s["output"]).max()) for s in w) > .2 and .4 < float(t.max()) < 4, float(t.max())
    js = json.loads((OUT / "says" / "s.humanoid.json").read_text("utf8"))
    clips = js["animations"]["clips"]
    assert [c["name"] for c in clips] == ["say_1", "say_2"] and not any(c["loop"] for c in clips), clips


def test_unreal_script():
    """Runs the script against a stand-in for the editor: finds typing errors and wrong keys, not wrong names of the Unreal API."""
    src = (ROOT / "engines/unreal/humanoid_maker_import.py").read_text("utf8")
    ast.parse(src)
    d = OUT / "ue"
    export.export(ch, d, tiers=(4,), features=F, engine="unreal", name="Testa")
    js = json.loads((d / "Testa.humanoid.json").read_text("utf8"))
    js["textures"]["4"] = {i: f"{i}.png" for L in js["materials"]["4"].values() for i in L.get("images", {}).values()}  # what an fbx export writes
    js["files"] = [dict(file="Testa.fbx", format="fbx", tiers=[4])]
    (d / "Testa.humanoid.json").write_text(json.dumps(js), "utf8")
    ue = mock.MagicMock()
    ue.SkeletalMesh = type("SkeletalMesh", (mock.MagicMock,), {})
    ue.load_asset.return_value = ue.SkeletalMesh()
    ue.AssetImportTask.return_value.get_editor_property.return_value = ["/Game/x"]
    ue.EditorAssetLibrary.does_asset_exist.return_value = False
    ue.load_asset.return_value.get_editor_property.return_value = []
    with mock.patch.dict(sys.modules, unreal=ue):
        exec(compile(src, "ue", "exec"), m := {"__name__": "m"})
        m["run"](str(d), "/Game/Testa")
    assert ue.MaterialEditingLibrary.set_material_instance_texture_parameter_value.call_count >= 4


def test_sources():
    pkg = ROOT / "engines/unity/com.humanoidmaker.importer"
    json.loads((pkg / "package.json").read_text("utf8"))
    for f in pkg.rglob("*.asmdef"):
        json.loads(f.read_text("utf8"))
    for f in [*pkg.rglob("*.cs"), *pkg.rglob("*.hlsl"), *pkg.rglob("*.shader")]:
        s = f.read_text("utf8")
        s = re.sub(r"'\\?.'|\"(?:\\.|[^\"\\\n])*\"", '', s)  # braces inside texts do not count
        assert s.count("{") == s.count("}") and "C:/" not in s, f
    wanted = set(re.findall(r'#include "(Hm\w+\.hlsl)"', "".join(f.read_text("utf8") for f in pkg.glob("Shaders/*"))))
    assert all((pkg / "Shaders" / w).exists() for w in wanted)
    if shutil.which("node"):
        assert subprocess.run(["node", "--check", "--input-type=module", "-"], input=(ROOT / "engines/web/humanoid.js").read_bytes(), capture_output=True).returncode == 0


def test_copies_in_the_examples():
    """The examples bring their own copy of the engine package: it must not fall behind"""
    text = lambda f: f.read_text("utf8").replace("\r\n", "\n")
    pairs = [(ROOT / "engines/web/humanoid.js", ROOT / "examples/web_village/humanoid.js")]
    pairs += [(f, ROOT / "examples/godot_village/addons/humanoid_maker" / f.name) for f in (ROOT / "engines/godot/addons/humanoid_maker").iterdir() if f.suffix in (".gd", ".cfg", ".gdshader", ".gdshaderinc")]
    for a, b in pairs:
        assert text(a) == text(b), f"{b} is an old copy of {a}"


if __name__ == "__main__":
    try:
        for n, f in list(globals().items()):
            if n.startswith("test_") and callable(f):
                t = time.perf_counter()
                f()
                print("ok", n, f"{time.perf_counter() - t:.1f} s")
    finally:
        shutil.rmtree(OUT, ignore_errors=True)
