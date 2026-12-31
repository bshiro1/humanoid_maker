using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

namespace HumanoidTools.EditorTools
{
    /// <summary>Turns the material descriptions of a .humanoid.json into materials for the pipeline that is active in the project.</summary>
    public static class HumanoidMaterials
    {
        static bool Hd => GraphicsSettings.currentRenderPipeline && GraphicsSettings.currentRenderPipeline.GetType().Name.Contains("HDRenderPipeline");
        static bool Urp => GraphicsSettings.currentRenderPipeline && !Hd;

        class Look
        {
            public object o, extra, hints; public string kind, mode; public float alpha, rough, metal, cut, scale; public bool two, fur, lashes; public int order;
            public Func<string, string, Texture2D> tex; public Color colour;
            public Texture2D Base => tex("images", "base_color"); public Texture2D Normal => tex("images", "normal"); public Texture2D Mask => tex("images", "orm");
        }

        public static Material Make(object o, object files, string dir, string folder, string name)
        {
            var c = Json.Floats(Json.Get(o, "base_color"));
            var l = new Look
            {
                o = o, extra = Json.Get(o, "extra"), hints = Json.Get(o, "hints"), kind = Json.Str(o, "kind"), mode = Json.Str(o, "alpha_mode", "OPAQUE"), alpha = Json.Num(o, "alpha", 1),
                rough = Json.Num(o, "roughness", .5f), metal = Json.Num(o, "metallic"), cut = Json.Num(o, "cutoff", .5f), scale = Json.Num(o, "normal_scale", 1), two = Json.Flag(o, "two_sided"), order = (int)Json.Num(o, "draw_order", 5)
            };
            l.colour = c.Length < 3 ? Color.white : new Color(c[0], c[1], c[2], 1).gamma; l.colour.a = l.alpha;
            l.tex = (where, slot) =>
            {
                string n = Json.Get(Json.Get(o, where), slot) as string;
                if (n == null) return null;
                string f = Json.Get(files, n) as string ?? (n.EndsWith("_orm") ? Json.Get(files, n.Substring(0, n.Length - 4) + "_mask") as string : null);
                return f == null ? null : AssetDatabase.LoadAssetAtPath<Texture2D>($"{dir}/{f}");
            };
            string plain = System.Text.RegularExpressions.Regex.Replace(name, "^t[1-5]_|_LOD[0-9]+$", "");
            l.lashes = plain == "lashes";
            l.fur = plain == "fantasy_fur" || l.kind == "feather" && (plain.EndsWith("_coat") || plain.EndsWith("_pile")) && !l.Normal && l.Base; // locks of fur on an animal or a collar are hair, feathers are not
            string shader = l.kind == "skin" ? "Skin" : l.kind == "hair_cards" || l.fur ? l.mode == "MASK" ? "Hair" : "Hair Soft" : l.kind == "cornea" || l.kind == "tear" || l.kind == "glass" ? "Clear" : l.kind == "eye" && l.Mask ? "Eye" : null; // levels 1 and 2 have a flat iris behind a clear dome
            var s = Hd ? Shader.Find("HDRP/Lit") : shader != null ? Shader.Find("Humanoid Maker/" + shader) : null;
            if (!s) { shader = null; s = Shader.Find(Urp ? "Universal Render Pipeline/Lit" : Hd ? "HDRP/Lit" : "Standard"); }

            Directory.CreateDirectory(folder);
            string path = $"{folder}/{name}.mat";
            var m = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (!m) { m = new Material(s); AssetDatabase.CreateAsset(m, path); }
            m.shader = s;
            if (Hd) HighDefinition(m, l, folder); else if (shader != null) Own(m, l); else if (Urp) Lit(m, l); else Standard(m, l);
            EditorUtility.SetDirty(m);
            return m;
        }

        static void Tex(Material m, string p, Texture t) { if (m.HasProperty(p)) m.SetTexture(p, t); }
        static void Num(Material m, string p, float v) { if (m.HasProperty(p)) m.SetFloat(p, v); }
        static void Key(Material m, string k, bool on) { if (on) m.EnableKeyword(k); else m.DisableKeyword(k); }

        static void Own(Material m, Look l)
        {
            Tex(m, "_BaseMap", l.Base); m.SetColor("_BaseColor", l.colour);
            Tex(m, "_BumpMap", l.Normal); Num(m, "_BumpScale", l.scale);
            Tex(m, "_MaskMap", l.Mask); Num(m, "_Smoothness", l.Mask ? l.kind == "skin" ? .92f : 1 : 1 - l.rough);
            Num(m, "_Cutoff", l.mode == "BLEND" ? .3f : l.cut); Num(m, "_Cull", l.two || l.fur || l.kind == "hair_cards" ? 0 : 2);
            if (l.kind == "skin")
            {
                var shine = l.tex("extra", "specular_map");
                Tex(m, "_SpecularMap", shine); Num(m, "_HasSpecular", shine ? 1 : 0); Num(m, "_Specular", shine ? 1 : Json.Num(l.extra, "specular", .9f));
                var where = l.tex("side", "scatter");
                Tex(m, "_ScatterMap", where); Num(m, "_Scatter", where ? 1.3f : 0);
                if (!where) Num(m, "_Translucency", 0);
                var r = Json.Floats(Json.Get(l.hints, "sss_radius"));
                if (r.Length > 2) m.SetVector("_ScatterRadius", new Vector4(r[0], r[1], r[2], 0));
                var fold = l.tex("side", "wrinkle_normal");
                Tex(m, "_FoldNormal", fold); Tex(m, "_FoldMask", l.tex("side", "wrinkle_mask")); Num(m, "_Folds", fold ? 1 : 0);
            }
            else if (l.kind == "hair_cards" || l.fur)
            {
                Num(m, "_Specular", l.lashes ? 0 : Json.Num(l.hints, "specular", .28f)); // lashes are thin and dark: any shine makes them grey
                Num(m, "_Translucency", l.lashes ? 0 : Json.Num(l.hints, "through", .3f));
                Num(m, "_Atlas", l.fur ? 0 : 1); Num(m, "_Way", l.fur ? -1 : 1); // the picture of fur has its own order, with the roots at the bottom
            }
            else if (l.kind == "eye") Emission(m, l);
            else { Num(m, "_Smoothness", l.kind == "tear" ? .9f : .95f); Num(m, "_Wet", l.kind == "glass" ? 0 : 1); }
            m.renderQueue = l.mode == "BLEND" ? 3000 + l.order : -1;
        }

        /// <summary>Hair close by is drawn twice: the dense part with depth, then its fine ends softly over it. With one hard pass the ends are flakes.</summary>
        public static Material Fine(Material dense)
        {
            var s = Shader.Find("Humanoid Maker/Hair Soft");
            if (!dense || !s || dense.shader.name != "Humanoid Maker/Hair") return null;
            string path = Path.ChangeExtension(AssetDatabase.GetAssetPath(dense), null) + "_fine.mat";
            var m = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (!m) { m = new Material(s); AssetDatabase.CreateAsset(m, path); }
            m.shader = s;
            m.CopyMatchingPropertiesFromMaterial(dense);
            Num(m, "_Fine", 1); Num(m, "_Cutoff", 0); Num(dense, "_Cutoff", dense.GetFloat("_Atlas") > .5f ? .4f : .36f);
            m.SetShaderPassEnabled("ShadowCaster", false);
            m.renderQueue = 3006;
            EditorUtility.SetDirty(m); EditorUtility.SetDirty(dense);
            return m;
        }

        static void Lit(Material m, Look l)
        {
            bool blend = l.mode == "BLEND", cut = l.mode == "MASK";
            Tex(m, "_BaseMap", l.Base); m.SetColor("_BaseColor", l.colour);
            Tex(m, "_BumpMap", l.Normal); Num(m, "_BumpScale", l.scale); Key(m, "_NORMALMAP", l.Normal);
            Tex(m, "_MetallicGlossMap", l.Mask); Tex(m, "_OcclusionMap", l.Mask); Key(m, "_METALLICSPECGLOSSMAP", l.Mask); Key(m, "_OCCLUSIONMAP", l.Mask);
            Num(m, "_Metallic", l.metal); Num(m, "_Smoothness", l.Mask ? 1 : 1 - l.rough);
            Emission(m, l);
            Num(m, "_AlphaClip", cut ? 1 : 0); Num(m, "_Cutoff", l.cut); Key(m, "_ALPHATEST_ON", cut); Num(m, "_AlphaToMask", cut ? 1 : 0);
            Num(m, "_Cull", l.two ? 0 : 2); m.doubleSidedGI = l.two;
            Num(m, "_Surface", blend ? 1 : 0); Num(m, "_SrcBlend", blend ? (float)BlendMode.SrcAlpha : 1); Num(m, "_DstBlend", blend ? (float)BlendMode.OneMinusSrcAlpha : 0);
            Num(m, "_SrcBlendAlpha", 1); Num(m, "_DstBlendAlpha", blend ? (float)BlendMode.OneMinusSrcAlpha : 0); Num(m, "_ZWrite", blend ? 0 : 1); Num(m, "_Blend", 0); Num(m, "_BlendModePreserveSpecular", 0);
            Key(m, "_SURFACE_TYPE_TRANSPARENT", blend);
            bool matt = l.kind == "eye_shadow";
            Num(m, "_SpecularHighlights", matt ? 0 : 1); Num(m, "_EnvironmentReflections", matt ? 0 : 1); Key(m, "_SPECULARHIGHLIGHTS_OFF", matt); Key(m, "_ENVIRONMENTREFLECTIONS_OFF", matt);
            m.SetOverrideTag("RenderType", blend ? "Transparent" : cut ? "TransparentCutout" : "Opaque");
            m.SetShaderPassEnabled("DepthOnly", !blend); m.SetShaderPassEnabled("ShadowCaster", !blend);
            m.renderQueue = blend ? 3000 + l.order : cut ? 2450 : -1;
        }

        static void Standard(Material m, Look l)
        {
            bool blend = l.mode == "BLEND", cut = l.mode == "MASK";
            Tex(m, "_MainTex", l.Base); m.SetColor("_Color", l.colour);
            Tex(m, "_BumpMap", l.Normal); Num(m, "_BumpScale", l.scale); Key(m, "_NORMALMAP", l.Normal);
            Tex(m, "_MetallicGlossMap", l.Mask); Tex(m, "_OcclusionMap", l.Mask); Key(m, "_METALLICGLOSSMAP", l.Mask);
            Num(m, "_Metallic", l.metal); Num(m, "_Glossiness", 1 - l.rough); Num(m, "_GlossMapScale", 1);
            Emission(m, l);
            Num(m, "_Mode", blend ? 2 : cut ? 1 : 0); Num(m, "_Cutoff", l.cut); Key(m, "_ALPHATEST_ON", cut); Key(m, "_ALPHABLEND_ON", blend);
            Num(m, "_SrcBlend", blend ? (float)BlendMode.SrcAlpha : 1); Num(m, "_DstBlend", blend ? (float)BlendMode.OneMinusSrcAlpha : 0); Num(m, "_ZWrite", blend ? 0 : 1);
            if (l.kind == "eye_shadow") { Num(m, "_SpecularHighlights", 0); Num(m, "_GlossyReflections", 0); m.EnableKeyword("_SPECULARHIGHLIGHTS_OFF"); m.EnableKeyword("_GLOSSYREFLECTIONS_OFF"); }
            m.SetOverrideTag("RenderType", blend ? "Transparent" : cut ? "TransparentCutout" : "");
            m.renderQueue = blend ? 3000 + l.order : cut ? 2450 : -1;
        }

        static void Emission(Material m, Look l)
        {
            var e = Json.Floats(Json.Get(l.extra, "emission"));
            var t = l.tex("images", "emission");
            bool on = e.Length > 2 && (t || e[0] + e[1] + e[2] > 0);
            if (on) m.SetColor("_EmissionColor", new Color(e[0], e[1], e[2]) * Json.Num(l.extra, "emission_strength", 1));
            Tex(m, "_EmissionMap", t); Key(m, "_EMISSION", on);
            m.globalIlluminationFlags = on ? MaterialGlobalIlluminationFlags.BakedEmissive : MaterialGlobalIlluminationFlags.EmissiveIsBlack;
        }

        // ---------------------------------------------------------------- HDRP, by reflection so that the package compiles without it
        const string HdRuntime = "Unity.RenderPipelines.HighDefinition.Runtime";
        static Type HdType(string n) => Type.GetType($"UnityEngine.Rendering.HighDefinition.{n}, {HdRuntime}");
        static void HdCall(string method, params object[] a) => HdType("HDMaterial")?.GetMethods(BindingFlags.Public | BindingFlags.Static).FirstOrDefault(x => x.Name == method && x.GetParameters().Length == a.Length)?.Invoke(null, a);

        static void HighDefinition(Material m, Look l, string folder)
        {
            bool blend = l.mode == "BLEND", cut = l.mode == "MASK", clear = l.kind == "cornea" || l.kind == "tear" || l.kind == "glass";
            Tex(m, "_BaseColorMap", l.Base); m.SetColor("_BaseColor", clear ? new Color(1, 1, 1, l.kind == "glass" ? l.alpha : .02f) : l.colour);
            Tex(m, "_NormalMap", l.Normal); Num(m, "_NormalScale", l.scale);
            Tex(m, "_MaskMap", l.Mask); Num(m, "_Smoothness", 1 - l.rough); Num(m, "_Metallic", l.metal);
            var e = Json.Floats(Json.Get(l.extra, "emission"));
            if (e.Length > 2) { m.SetColor("_EmissiveColor", new Color(e[0], e[1], e[2]) * Json.Num(l.extra, "emission_strength", 1) * 1000); Tex(m, "_EmissiveColorMap", l.tex("images", "emission")); }
            Num(m, "_AlphaCutoffEnable", cut ? 1 : 0); Num(m, "_AlphaCutoff", l.cut); Num(m, "_AlphaToMask", cut ? 1 : 0);
            Num(m, "_SurfaceType", blend ? 1 : 0); Num(m, "_BlendMode", 0); Num(m, "_EnableBlendModePreserveSpecularLighting", clear ? 1 : 0);
            Num(m, "_DoubleSidedEnable", l.two || l.kind == "hair_cards" ? 1 : 0); Num(m, "_TransparentSortPriority", l.order);
            Num(m, "_EnableGeometricSpecularAA", 1);
            if (l.kind == "skin")
            {
                Num(m, "_MaterialID", 0);
                var r = Json.Floats(Json.Get(l.hints, "sss_radius"));
                var p = Profile(folder, r.Length > 2 ? new Color(r[0], r[1], r[2]) : new Color(2.3f, .9f, .5f));
                if (p) HdCall("SetDiffusionProfile", m, p);
            }
            HdCall("ValidateMaterial", m);
        }

        static UnityEngine.Object Profile(string folder, Color millimetres)
        {
            var t = HdType("DiffusionProfileSettings");
            if (t == null) return null;
            string path = $"{folder}/SkinProfile.asset";
            var p = AssetDatabase.LoadAssetAtPath(path, t);
            if (!p) { p = ScriptableObject.CreateInstance(t); AssetDatabase.CreateAsset(p, path); }
            float top = Mathf.Max(millimetres.r, .1f);
            t.GetProperty("scatteringDistance")?.SetValue(p, new Color(1, millimetres.g / top, millimetres.b / top) * (top / 2.3f)); // HDRP counts the distance in millimetres of its own profile
            EditorUtility.SetDirty(p);
            Register(p);
            return p;
        }

        // Skin with a profile that the project does not list is drawn in bright green or magenta.
        static void Register(UnityEngine.Object profile)
        {
            Type settings = HdType("HDRPDefaultVolumeProfileSettings"), list = HdType("DiffusionProfileList");
            if (settings == null || list == null) return;
            var get = typeof(GraphicsSettings).GetMethods(BindingFlags.Public | BindingFlags.Static).First(x => x.Name == "GetRenderPipelineSettings" && x.IsGenericMethodDefinition && x.GetParameters().Length == 0);
            object s = get.MakeGenericMethod(settings).Invoke(null, null), volume = s?.GetType().GetProperty("volumeProfile")?.GetValue(s);
            var components = volume?.GetType().GetField("components")?.GetValue(volume) as System.Collections.IList;
            object found = components?.Cast<object>().FirstOrDefault(list.IsInstanceOfType);
            if (found == null) { Debug.LogWarning("Humanoid Maker: add a Diffusion Profile List override with SkinProfile to the default volume of HDRP, then build the prefab again."); return; }
            object param = list.GetField("diffusionProfiles").GetValue(found);
            var value = param.GetType().GetProperty("value");
            var old = (Array)value.GetValue(param) ?? Array.CreateInstance(profile.GetType(), 0);
            if (old.Cast<object>().Contains(profile)) return;
            var next = Array.CreateInstance(profile.GetType(), old.Length + 1);
            old.CopyTo(next, 0); next.SetValue(profile, old.Length);
            value.SetValue(param, next);
            param.GetType().GetProperty("overrideState")?.SetValue(param, true);
            EditorUtility.SetDirty((UnityEngine.Object)found); EditorUtility.SetDirty((UnityEngine.Object)volume);
        }
    }
}
