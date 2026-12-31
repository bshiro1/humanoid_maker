using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

namespace HumanoidTools.EditorTools
{
    /// <summary>Sets the import options of every FBX and picture that lies beside a .humanoid.json and builds the prefab afterwards.</summary>
    public sealed class HumanoidPostprocessor : AssetPostprocessor
    {
        internal const string Ext = ".humanoid.json", Stamp = "humanoid-maker 2 ";
        public override uint GetVersion() => 4;

        /// <summary>The info file that belongs to a model: it names the model in its list of files.</summary>
        internal static string InfoOf(string model)
        {
            string dir = Path.GetDirectoryName(model), name = Path.GetFileName(model);
            if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir)) return null;
            string same = Path.ChangeExtension(model, null) + Ext;
            if (File.Exists(same)) return same.Replace('\\', '/');
            return Directory.GetFiles(dir, "*" + Ext).FirstOrDefault(p => File.ReadAllText(p).Contains($"\"file\": \"{name}\""))?.Replace('\\', '/');
        }

        void OnPreprocessModel()
        {
            string info = InfoOf(assetPath);
            if (info == null) return;
            var mi = (ModelImporter)assetImporter;
            context.DependsOnSourceAsset(info);
            mi.globalScale = 1; mi.useFileScale = true; mi.bakeAxisConversion = false;
            mi.importCameras = mi.importLights = mi.importVisibility = false;
            mi.importBlendShapes = true;
            mi.importNormals = ModelImporterNormals.Import;
            mi.importBlendShapeNormals = ModelImporterNormals.Calculate;  // the file has no normals for shapes, Unity's own are fine with one smoothing group
            mi.normalCalculationMode = ModelImporterNormalCalculationMode.AreaAndAngleWeighted;
            mi.normalSmoothingAngle = 180;
            mi.importTangents = ModelImporterTangents.CalculateMikk;
            mi.meshCompression = ModelImporterMeshCompression.Off;
            mi.weldVertices = true;
            mi.optimizeGameObjects = false; mi.optimizeBones = false;     // twist bones and hair chains must stay
            mi.materialImportMode = ModelImporterMaterialImportMode.ImportViaMaterialDescription;
            mi.materialLocation = ModelImporterMaterialLocation.InPrefab;
            if (File.ReadAllText(info).Contains("\"influences\": 8")) { mi.skinWeights = ModelImporterSkinWeights.Custom; mi.maxBonesPerVertex = 8; mi.minBoneWeight = .001f; }
            if (!mi.userData.StartsWith(Stamp)) { mi.animationType = ModelImporterAnimationType.Generic; mi.avatarSetup = ModelImporterAvatarSetup.NoAvatar; }
        }

        void OnPreprocessTexture()
        {
            string dir = Path.GetDirectoryName(assetPath), up = Path.GetDirectoryName(dir);
            if (dir == null || !dir.EndsWith("_textures") || string.IsNullOrEmpty(up) || Directory.GetFiles(up, "*" + Ext).Length == 0) return;
            var ti = (TextureImporter)assetImporter;
            string n = Path.GetFileNameWithoutExtension(assetPath);
            bool normal = n.EndsWith("_normal"), colour = n.EndsWith("_color") || n.EndsWith("_emission");
            ti.textureType = normal ? TextureImporterType.NormalMap : TextureImporterType.Default;
            ti.sRGBTexture = colour;
            ti.alphaSource = TextureImporterAlphaSource.FromInput;
            ti.alphaIsTransparency = false;                               // colours are already continued under the invisible parts
            ti.mipmapEnabled = true; ti.streamingMipmaps = true;
            ti.maxTextureSize = 8192;
            ti.anisoLevel = n.Contains("skin") || n.Contains("hair") || n.Contains("person") ? 8 : 4;
            ti.textureCompression = n.Contains("skin") || n.Contains("eye") || n.Contains("face") || n.Contains("person") || n.Contains("hair") || normal ? TextureImporterCompression.CompressedHQ : TextureImporterCompression.Compressed;
            if (n.EndsWith("hair_color") || n.EndsWith("hair_cut_color")) { ti.mipMapsPreserveCoverage = true; ti.alphaTestReferenceValue = .38f; } // hair keeps its volume far away
        }

        static void OnPostprocessAllAssets(string[] imported, string[] deleted, string[] moved, string[] movedFrom)
        {
            var models = imported.Where(p => p.EndsWith(".fbx", StringComparison.OrdinalIgnoreCase) && InfoOf(p) != null).ToArray();
            if (models.Length > 0) EditorApplication.delayCall += () => { foreach (var p in models) if (!HumanoidBuilder.Current(p)) HumanoidBuilder.Build(p); };
        }
    }

    /// <summary>Makes the avatar, the materials and the prefab of an exported character.</summary>
    public static class HumanoidBuilder
    {
        [MenuItem("Assets/Humanoid Maker/Build prefab again")]
        static void Again() { foreach (var o in Selection.objects) if (AssetDatabase.GetAssetPath(o).EndsWith(".fbx", StringComparison.OrdinalIgnoreCase)) Build(AssetDatabase.GetAssetPath(o)); }

        static string StampOf(string info) => HumanoidPostprocessor.Stamp + Hash128.Compute(File.ReadAllText(info));
        static string PrefabOf(string model) => Path.ChangeExtension(model, ".prefab").Replace('\\', '/');
        internal static bool Current(string model)
        {
            var mi = AssetImporter.GetAtPath(model) as ModelImporter;
            return mi && mi.userData == StampOf(HumanoidPostprocessor.InfoOf(model)) && File.Exists(PrefabOf(model));
        }

        /// <summary>Builds everything for one FBX inside the project ("Assets/Mara/Mara.fbx") and returns the prefab.</summary>
        public static GameObject Build(string model)
        {
            string path = HumanoidPostprocessor.InfoOf(model);
            var mi = AssetImporter.GetAtPath(model) as ModelImporter;
            if (path == null || !mi) { Debug.LogError($"Humanoid Maker: {model} has no .humanoid.json beside it."); return null; }
            object info = Json.Parse(File.ReadAllText(path));
            var file = Json.List(Json.Get(info, "files")).FirstOrDefault(f => Json.Str(f, "file") == Path.GetFileName(model));
            var tiers = Json.Floats(Json.Get(file, "tiers")).Select(t => ((int)t).ToString()).ToArray();
            if (tiers.Length == 1 && tiers[0] == "5") foreach (var part in Json.Obj(Json.Get(info, "low_poly"))) Json.Obj(info)[part.Key] = part.Value; // the low-poly figure has its own proportions
            var asset = AssetDatabase.LoadAssetAtPath<GameObject>(model);
            if (mi.userData != StampOf(path) || mi.animationType != ModelImporterAnimationType.Human)
            {
                mi.userData = StampOf(path);
                mi.animationType = ModelImporterAnimationType.Human;
                mi.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
                mi.humanDescription = Describe(asset, info);
                mi.clipAnimations = mi.defaultClipAnimations.Select(c => Clip(c, info)).ToArray();
                mi.SaveAndReimport();
                asset = AssetDatabase.LoadAssetAtPath<GameObject>(model);
            }
            var avatar = AssetDatabase.LoadAllAssetsAtPath(model).OfType<Avatar>().FirstOrDefault();
            if (!avatar || !avatar.isValid || !avatar.isHuman) Debug.LogError($"Humanoid Maker: {model} did not get a valid Humanoid avatar.", asset);

            string dir = Path.GetDirectoryName(model).Replace('\\', '/'), name = Path.GetFileNameWithoutExtension(model);
            var lods = Json.List(Json.Get(info, "lods")).Where(l => tiers.Contains(((int)Json.Num(l, "tier")).ToString())).ToList(); // only the levels of this file
            var made = new Dictionary<string, Material>();
            var go = (GameObject)PrefabUtility.InstantiatePrefab(asset);
            try
            {
                if (!go.TryGetComponent<Animator>(out var an)) an = go.AddComponent<Animator>();
                an.avatar = avatar;
                an.runtimeAnimatorController = Controller(model); // Unity moves the bones to the first moment of the first clip here
                Rest(go);
                foreach (var r in go.GetComponentsInChildren<Renderer>(true))
                {
                    r.sharedMaterials = r.sharedMaterials.Select(m =>
                    {
                        if (!m) return m;
                        string n = m.name; int lod = 0, i = n.LastIndexOf("_LOD", StringComparison.Ordinal);
                        if (i > 0 && int.TryParse(n.Substring(i + 4), out lod)) n = n.Substring(0, i);
                        string tier = tiers[Mathf.Min(lod, tiers.Length - 1)];
                        if (made.TryGetValue(tier + n, out var done)) return done;
                        object look = Json.Get(Json.Get(Json.Get(info, "materials"), tier), n);
                        return made[tier + n] = look == null ? m : HumanoidMaterials.Make(look, Json.Get(Json.Get(info, "textures"), tier), dir, $"{dir}/{name}_materials", tiers.Length > 1 ? $"{n}_LOD{lod}" : n);
                    }).ToArray();
                    int at = r.name.LastIndexOf("_LOD", StringComparison.Ordinal), level = at > 0 && int.TryParse(r.name.Substring(at + 4), out var ld) ? ld : 0;
                    if (r.sharedMaterials.Length == 1 && int.Parse(tiers[Mathf.Min(level, tiers.Length - 1)]) <= 3 && HumanoidMaterials.Fine(r.sharedMaterials[0]) is Material fine) // Unity draws the last part of a mesh once more with every further material
                        r.sharedMaterials = new[] { r.sharedMaterials[0], fine };
                    if (r is SkinnedMeshRenderer s)
                    {
                        s.updateWhenOffscreen = false;
                        var b = s.localBounds; b.Expand(b.size.magnitude * .25f); s.localBounds = b; // arms may leave the rest pose
                        bool see = r.sharedMaterials.All(m => m && m.renderQueue >= 3000);
                        if (see) r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                    }
                }
                Lods(go, lods);
                Fill(go, info, path);
                return PrefabUtility.SaveAsPrefabAsset(go, PrefabOf(model));
            }
            finally { UnityEngine.Object.DestroyImmediate(go); }
        }

        /// <summary>The file cannot say which clips repeat; the info beside it does. Loops stay in place, everything else moves the figure as recorded.</summary>
        static ModelImporterClipAnimation Clip(ModelImporterClipAnimation c, object info)
        {
            c.name = c.name.Substring(c.name.LastIndexOf('|') + 1);
            object about = Json.List(Json.Get(Json.Get(info, "animations"), "clips")).FirstOrDefault(k => Json.Str(k, "name") == c.name);
            c.loopTime = c.lockRootPositionXZ = Json.Flag(about, "loop");
            c.lockRootRotation = c.lockRootHeightY = true;
            c.keepOriginalOrientation = c.keepOriginalPositionY = c.keepOriginalPositionXZ = true;
            return c;
        }

        /// <summary>One state for each clip, called like the clip: animator.CrossFade("walk", .2f). A controller that exists already is left alone.</summary>
        static RuntimeAnimatorController Controller(string model)
        {
            var clips = AssetDatabase.LoadAllAssetsAtPath(model).OfType<AnimationClip>().Where(c => !c.name.StartsWith("__preview")).ToArray();
            string path = Path.ChangeExtension(model, ".controller");
            var have = AssetDatabase.LoadAssetAtPath<UnityEditor.Animations.AnimatorController>(path);
            if (have || clips.Length == 0) return have;
            var made = UnityEditor.Animations.AnimatorController.CreateAnimatorControllerAtPath(path);
            foreach (var c in clips.OrderBy(c => c.name == "idle" ? 0 : 1)) made.layers[0].stateMachine.AddState(c.name).motion = c;
            return made;
        }

        static void Lods(GameObject go, List<object> info)
        {
            var by = new SortedDictionary<int, List<Renderer>>();
            foreach (var r in go.GetComponentsInChildren<Renderer>(true))
            {
                int i = r.name.LastIndexOf("_LOD", StringComparison.Ordinal);
                if (i < 0 || !int.TryParse(r.name.Substring(i + 4), out int l)) continue;
                if (!by.TryGetValue(l, out var list)) by[l] = list = new List<Renderer>();
                list.Add(r);
            }
            if (by.Count < 2) return;
            if (!go.TryGetComponent<LODGroup>(out var g)) g = go.AddComponent<LODGroup>();
            g.fadeMode = LODFadeMode.None;
            // a level is used until the figure is as small on the screen as the next level wants it
            g.SetLODs(by.Select(k => new LOD(k.Key + 1 < info.Count ? Json.Num(info[k.Key + 1], "screen_height", .3f) : .012f, k.Value.ToArray())).ToArray());
            g.RecalculateBounds();
        }

        /// <summary>Back to the pose the points were made in: the avatar, the twist bones and the direction of the head are measured from there.</summary>
        static void Rest(GameObject go)
        {
            var at = new Dictionary<Transform, Matrix4x4>();
            foreach (var s in go.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                var bones = s.bones;
                var binds = s.sharedMesh ? s.sharedMesh.bindposes : new Matrix4x4[0];
                for (int i = 0; i < bones.Length && i < binds.Length; i++)
                    if (bones[i] && !at.ContainsKey(bones[i])) at[bones[i]] = s.transform.localToWorldMatrix * binds[i].inverse;
            }
            foreach (var t in go.GetComponentsInChildren<Transform>(true)) // parents come before their children
                if (at.TryGetValue(t, out var m))
                {
                    t.SetPositionAndRotation(m.GetColumn(3), m.rotation);
                    if (PrefabUtility.IsPartOfPrefabInstance(t)) PrefabUtility.RecordPrefabInstancePropertyModifications(t);
                }
        }

        static Vector3 Point(object o) { var f = Json.Floats(o); return f.Length < 3 ? Vector3.zero : new Vector3(-f[0], f[1], f[2]); } // files are right-handed, Unity is not

        static void Fill(GameObject go, object info, string path)
        {
            var bones = new Dictionary<string, Transform>();
            foreach (var t in go.GetComponentsInChildren<Transform>(true)) if (!t.GetComponent<Renderer>()) bones[t.name] = t;
            Transform B(string n) => n != null && bones.TryGetValue(n, out var t) ? t : null;
            var h = go.AddComponent<Humanoid>();
            h.info = AssetDatabase.LoadAssetAtPath<TextAsset>(path);
            h.heightCm = Json.Num(info, "height_cm");
            h.head = B("Head"); h.neck = B("Neck"); h.leftEye = B("LeftEye"); h.rightEye = B("RightEye");
            if (h.head) h.headForwardLocal = h.head.InverseTransformDirection(go.transform.forward);
            object ex = Json.Get(info, "expressions");
            ShapeMix[] Mixes(string key) => Json.Obj(Json.Get(ex, key)).Select(m => new ShapeMix { name = m.Key, shapes = Json.Obj(m.Value).Select(s => new ShapeWeight { shape = s.Key, weight = Convert.ToSingle(s.Value) }).ToArray() }).ToArray();
            h.moods = Mixes("moods"); h.visemes = Mixes("visemes");
            h.twists = Json.List(Json.Get(Json.Get(info, "twist_bones"), "bones")).Select(t => new TwistBone { bone = B(Json.Str(t, "bone")), source = B(Json.Str(t, "source")), share = Json.Num(t, "share"), aboutParent = Json.Str(t, "about") == "parent" }).ToArray();
            foreach (var t in h.twists) if (t.bone && t.source) { t.rest = t.bone.localRotation; t.sourceRest = t.source.localRotation; }
            Vector2 Range(object l, string axis, bool flip) { var f = Json.Floats(Json.Get(l, axis)); return f.Length < 2 ? Vector2.zero : flip ? new Vector2(-f[1], -f[0]) : new Vector2(f[0], f[1]); }
            h.bodyShapes = Json.List(Json.Get(Json.Get(info, "body_shapes"), "shapes")).Select(s =>
            {
                object l = Json.Get(s, "limits");
                return new BodyShape { bone = B(Json.Str(s, "bone")), a = Point(Json.Get(s, "offset")), b = Point(Json.Get(s, "tail")), radius = Json.Num(s, "radius"), mass = Json.Num(s, "mass"), parent = B(Json.Str(s, "parent", null)), limitX = Range(l, "x", false), limitY = Range(l, "y", true), limitZ = Range(l, "z", true) };
            }).ToArray();
            h.sockets = Json.List(Json.Get(Json.Get(info, "sockets"), "points")).Where(p => B(Json.Str(p, "bone"))).Select(p =>
            {
                var t = new GameObject("socket_" + Json.Str(p, "name")).transform;
                t.SetParent(B(Json.Str(p, "bone")), false);
                t.localPosition = Point(Json.Get(p, "position"));
                var q = Json.Floats(Json.Get(p, "rotation"));
                if (q.Length == 4) t.localRotation = new Quaternion(q[0], -q[1], -q[2], q[3]);
                return new Socket { name = Json.Str(p, "name"), point = t, use = Json.Str(p, "use") };
            }).ToArray();
            var chains = Json.List(Json.Get(info, "spring_chains")).Select(c => new SpringChain
            {
                name = Json.Str(c, "name"), joints = Json.List(Json.Get(c, "joints")).Select(j => B(j as string)).Where(j => j).ToArray(),
                stiffness = Json.Num(c, "stiffness", .5f), drag = Json.Num(c, "drag", .3f), gravity = Json.Num(c, "gravity", .1f), radius = Json.Num(c, "radius", .01f)
            }).Where(c => c.joints.Length > 0).ToArray();
            if (chains.Length > 0) go.AddComponent<SpringBones>().chains = chains;
            var folds = new List<FoldDriver>();
            object looks = Json.Obj(Json.Get(info, "materials")).Values.FirstOrDefault(), drivers = Json.Get(Json.Get(Json.Get(looks, "skin_head"), "hints"), "wrinkle_drivers");
            for (int c = 0; c < 4; c++)
                foreach (var s in Json.Obj(Json.Get(drivers, "rgba"[c].ToString())))
                {
                    var v = Vector4.zero; v[c] = Convert.ToSingle(s.Value);
                    bool both = s.Key == "browInnerUp" || s.Key == "mouthPucker" || s.Key == "mouthFunnel" || s.Key == "mouthShrugLower";
                    folds.Add(new FoldDriver { shape = both ? s.Key : s.Key + "Left", share = v, left = true });
                    folds.Add(new FoldDriver { shape = both ? s.Key : s.Key + "Right", share = v });
                }
            h.folds = folds.ToArray();
        }

        // ---------------------------------------------------------------- Humanoid avatar

        static HumanDescription Describe(GameObject model, object info)
        {
            var go = UnityEngine.Object.Instantiate(model);
            try
            {
                go.name = model.name;
                go.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
                Rest(go);
                var all = go.GetComponentsInChildren<Transform>(true).Where(t => !t.GetComponent<Renderer>()).ToArray();
                var by = new Dictionary<string, Transform>();
                foreach (var t in all) by[t.name] = t;
                // the exported bones have the names of HumanTrait without spaces
                var human = new Dictionary<string, Transform>();
                foreach (var n in HumanTrait.BoneName) if (by.TryGetValue(n.Replace(" ", ""), out var t)) human[n] = t;
                foreach (var side in new[] { "Left", "Right" }) // T-pose, whatever pose the file is in
                {
                    var outward = side == "Left" ? Vector3.left : Vector3.right;
                    Aim(human, side + "UpperArm", side + "LowerArm", outward);
                    Aim(human, side + "LowerArm", side + "Hand", outward);
                    Aim(human, side + "Hand", side + " Middle Proximal", outward);
                    foreach (var f in new[] { "Index", "Middle", "Ring", "Little" })
                    {
                        Aim(human, $"{side} {f} Proximal", $"{side} {f} Intermediate", outward);
                        Aim(human, $"{side} {f} Intermediate", $"{side} {f} Distal", outward);
                    }
                    Aim(human, side + "UpperLeg", side + "LowerLeg", Vector3.down);
                    Aim(human, side + "LowerLeg", side + "Foot", Vector3.down);
                }
                return new HumanDescription
                {
                    human = human.Select(b => new HumanBone { humanName = b.Key, boneName = b.Value.name, limit = new HumanLimit { useDefaultValues = true } }).ToArray(),
                    skeleton = all.Select(t => new SkeletonBone { name = t.name, position = t.localPosition, rotation = t.localRotation, scale = t.localScale }).ToArray(),
                    // our own twist bones take the roll, Unity must not spread it a second time
                    upperArmTwist = 0, lowerArmTwist = 0, upperLegTwist = 0, lowerLegTwist = 0, armStretch = .05f, legStretch = .05f, feetSpacing = 0, hasTranslationDoF = false
                };
            }
            finally { UnityEngine.Object.DestroyImmediate(go); }
        }

        static void Aim(Dictionary<string, Transform> h, string bone, string child, Vector3 dir)
        {
            if (!h.TryGetValue(bone, out var b) || !h.TryGetValue(child, out var c)) return;
            var v = c.position - b.position;
            if (v.sqrMagnitude > 1e-10f) b.rotation = Quaternion.FromToRotation(v, dir) * b.rotation;
        }
    }
}
