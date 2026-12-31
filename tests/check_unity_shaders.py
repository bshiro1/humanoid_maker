"""Compiles every pass of the Unity shaders without starting Unity: with the compiler of the Windows SDK and the shader sources that lie in the folder of a Unity editor.
python tests/check_unity_shaders.py [name] [--quick]      about a minute; --quick: only the plain case of each pass. HM_UNITY = folder of an editor, HM_SDK = folder with fxc.exe and dxc.exe, if they are somewhere else."""
import concurrent.futures as cf
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

SRC = pathlib.Path(__file__).resolve().parents[1] / "engines/unity/com.humanoidmaker.importer/Shaders"
BASE = dict(SHADER_API_D3D11=1, UNITY_COMPILER_HLSL=1, UNITY_VERSION=60000508, SHADER_TARGET=45, SHADER_AVAILABLE_INTERPOLATORS32=1, UNITY_REVERSED_Z=1, UNITY_UV_STARTS_AT_TOP=1)
SPECIAL = {"multi_compile_fwdbase": [["DIRECTIONAL"], ["DIRECTIONAL", "SHADOWS_SCREEN"]], "multi_compile_fwdadd_fullshadows": [["POINT"], ["SPOT", "SHADOWS_DEPTH"], ["DIRECTIONAL"]],
           "multi_compile_shadowcaster": [["SHADOWS_DEPTH"], ["SHADOWS_CUBE"]], "multi_compile_fog": [[], ["FOG_LINEAR"]], "multi_compile_instancing": [[], ["INSTANCING_ON"]]}


def newest(pattern, env):
    if os.environ.get(env):
        return pathlib.Path(os.environ[env])
    found = [p for root in ("ProgramFiles", "ProgramFiles(x86)") if os.environ.get(root) for p in pathlib.Path(os.environ[root]).glob(pattern)]
    return max(found, key=lambda p: [int(n) for n in re.findall(r"\d+", str(p))]).parent if found else None


def passes(text):
    for pipe, sub in zip(("urp", "builtin"), re.split(r"\n    SubShader\b", text)[1:]):
        for m in re.finditer(r"HLSLPROGRAM(.*?)ENDHLSL", sub, re.S):
            yield pipe, re.findall(r'"LightMode" = "(\w+)"', sub[:m.start()])[-1], m.group(1)


def cases(body, quick):
    """Everything off, one keyword at a time, everything on."""
    want = [SPECIAL.get(kind, [[w] if w != "_" else [] for w in (words or "").split()]) for kind, words in re.findall(r"#pragma (multi_compile\w*)(?: (.*))?", body)]
    first = [o[0] for o in want]
    out = [sum(first, [])]
    if not quick:
        out += [sum(first[:i] + [v] + first[i + 1:], []) for i, o in enumerate(want) for v in o[1:]] + [sum([o[-1] for o in want], [])]
    return out


def main(names, quick):
    sdk, unity = newest("Windows Kits/10/bin/*/x64/dxc.exe", "HM_SDK"), newest("Unity/Hub/Editor/*/Editor/Unity.exe", "HM_UNITY")
    if not sdk or not unity or not (sdk / "fxc.exe").exists():
        print("skipped: needs the Windows SDK and a Unity editor on this computer")
        return 0
    data = unity / "Data/Resources"
    work = pathlib.Path(tempfile.mkdtemp(prefix="hm_shaders_"))
    link = work / "Packages"
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(data / "PackageManager/BuiltInPackages")], check=True, capture_output=True)
    jobs = [(f.stem, pipe, name, n, stage, re.search(rf"#pragma {word} (\w+)", body)[1], keys, body) for f in sorted(SRC.glob("*.shader")) if not names or any(w.lower() in f.stem.lower() for w in names)
            for pipe, name, body in passes(f.read_text("utf8")) for n, keys in enumerate(cases(body, quick)) for stage, word in (("vs", "vertex"), ("ps", "fragment"))]

    def run(job):
        stem, pipe, name, n, stage, entry, keys, body = job
        d = BASE | {k: 1 for k in keys} | {"SHADER_STAGE_VERTEX" if stage == "vs" else "SHADER_STAGE_FRAGMENT": 1}
        if "INSTANCING_ON" in keys:
            d["UNITY_BUILTINS_WITH_WORLDTOOBJECTARRAYArray"] = "unity_Builtins0Array"  # Unity fills in the inner macro before it joins the names, dxc does not
        head = ""
        if pipe == "builtin":
            d["UNITY_PASS_" + name.upper()] = 1
            head = '#include "HLSLSupport.cginc"\n#include "UnityShaderVariables.cginc"\n#include "UnityShaderUtilities.cginc"\n'
        file = work / f"{stem}_{pipe}_{name}_{n}_{stage}.hlsl"
        file.write_text("".join(f"#define {k} {v}\n" for k, v in d.items()) + head + re.sub(r"#pragma .*", "", body), "utf8")
        flat, quiet = file.with_suffix(".i"), dict(capture_output=True, text=True, creationflags=0x4000)
        p = subprocess.run([str(sdk / "dxc.exe"), "-P", "-Fi", str(flat), "-T", stage + "_6_0", "-HV", "2018", "-I", str(work), "-I", str(SRC), "-I", str(data / "CGIncludes"), str(file)], **quiet)  # fxc does not know macros without parameters
        if not flat.exists():
            return job, (p.stdout + p.stderr)[:500]
        r = subprocess.run([str(sdk / "fxc.exe"), "/nologo", "/Gec", "/T", stage + "_5_0", "/E", entry, "/Fo", "NUL", str(flat)], **quiet)
        return job, "\n".join([q for q in (r.stdout + r.stderr).splitlines() if "error" in q][:3]) or "no code" if r.returncode else ""

    try:
        with cf.ThreadPoolExecutor(max(2, min(6, (os.cpu_count() or 4) // 2))) as ex:
            wrong = [(job, e) for job, e in ex.map(run, jobs) if e]
    finally:
        os.rmdir(link)  # only the link, not what it points to
        shutil.rmtree(work, ignore_errors=True)
    for job, e in wrong[:10]:
        print("FAIL", *job[:5], job[6], "\n    " + e.replace("\n", "\n    "))
    print(f"{len(jobs)} programs, {len(wrong)} failed")
    return len(wrong)


if __name__ == "__main__":
    sys.exit(bool(main([a for a in sys.argv[1:] if not a.startswith("--")], "--quick" in sys.argv)))
