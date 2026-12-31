using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using UnityEditor;
using UnityEngine;

namespace HumanoidTools.EditorTools
{
    /// <summary>Window > Humanoid Maker: pick a ready-made person or describe one, press the button, get a prefab.</summary>
    public class HumanoidWindow : EditorWindow
    {
        class Person { public string id, label, picture; public Texture2D image; }
        static List<Person> people;
        string text = "", search = "", folder = "Assets/Characters", note = "", output = "", error = "";
        readonly bool[] tiers = { false, true, true, true, false };
        static readonly string[] TierNames = { "1 Cinematic", "2 Realistic", "3 Semi-realistic", "4 Medium", "5 Low poly" };
        Vector2 scroll;
        Process work;
        string target;
        double started;

        [MenuItem("Window/Humanoid Maker")]
        public static void Open() => GetWindow<HumanoidWindow>("Humanoid Maker").minSize = new Vector2(420, 420);

        void OnEnable() => EditorApplication.update += Tick;
        void OnDisable() => EditorApplication.update -= Tick;

        void OnGUI()
        {
            string tool = HumanoidMaker.ToolFolder;
            using (new EditorGUILayout.HorizontalScope())
            {
                EditorGUILayout.LabelField("Tool folder", tool ?? "not found");
                if (GUILayout.Button("Choose", GUILayout.Width(70))) { string p = EditorUtility.OpenFolderPanel("Folder of Humanoid Maker (contains hm)", tool ?? "", ""); if (p != "") { HumanoidMaker.ToolFolder = p; people = null; } }
            }
            if (tool == null) { EditorGUILayout.HelpBox("Choose the folder of Humanoid Maker once.", MessageType.Info); return; }
            people ??= Load(tool);

            EditorGUILayout.LabelField("Who? Words, a preset, or JSON", EditorStyles.boldLabel);
            text = EditorGUILayout.TextArea(text, GUILayout.MinHeight(54));
            using (new EditorGUILayout.HorizontalScope())
                for (int i = 0; i < 5; i++) tiers[i] = GUILayout.Toggle(tiers[i], TierNames[i], EditorStyles.miniButton);
            folder = EditorGUILayout.TextField("Put it in", folder);
            using (new EditorGUI.DisabledScope(work != null || string.IsNullOrWhiteSpace(text) || !tiers.Any(t => t)))
                if (GUILayout.Button(work == null ? "Create and import" : $"Working ... {EditorApplication.timeSinceStartup - started:0} s", GUILayout.Height(30))) Begin();
            if (note != "") EditorGUILayout.HelpBox(note, MessageType.None);

            search = EditorGUILayout.TextField("Ready-made people", search, EditorStyles.toolbarSearchField);
            scroll = EditorGUILayout.BeginScrollView(scroll);
            var show = people.Where(p => search == "" || (p.id + " " + p.label).IndexOf(search, StringComparison.OrdinalIgnoreCase) >= 0).ToList();
            int columns = Mathf.Max(1, (int)(position.width / 108));
            for (int i = 0; i < show.Count; i += columns)
                using (new EditorGUILayout.HorizontalScope())
                    foreach (var p in show.Skip(i).Take(columns))
                    {
                        if (!p.image && File.Exists(p.picture)) { p.image = new Texture2D(2, 2) { hideFlags = HideFlags.HideAndDontSave }; p.image.LoadImage(File.ReadAllBytes(p.picture)); }
                        if (GUILayout.Button(new GUIContent(p.image, p.label), GUILayout.Width(100), GUILayout.Height(120))) { text = p.id; note = p.label; GUI.FocusControl(null); }
                    }
            EditorGUILayout.EndScrollView();
        }

        static List<Person> Load(string tool)
        {
            string root = Path.Combine(tool, "data", "presets");
            if (!Directory.Exists(root)) return new List<Person>();
            return Directory.GetDirectories(root).SelectMany(d => Directory.GetFiles(d, "*.json")).Select(f =>
            {
                string id = Path.GetFileNameWithoutExtension(f);
                return new Person { id = id, label = id.Replace('_', ' '), picture = Path.Combine(root, "thumbs", id + ".jpg") };
            }).Where(p => File.Exists(p.picture)).OrderBy(p => p.id).ToList();
        }

        async void Begin()
        {
            string name = new string((text.Trim().StartsWith("{") ? "Humanoid" : text.Trim()).Select(c => char.IsLetterOrDigit(c) ? c : '_').Take(32).ToArray()).Trim('_');
            target = AssetDatabase.IsValidFolder($"{folder}/{name}") ? AssetDatabase.GenerateUniqueAssetPath($"{folder}/{name}") : $"{folder}/{name}";
            started = EditorApplication.timeSinceStartup; note = "Making the person. This takes one to three minutes, you can go on working.";
            try
            {
                var p = HumanoidMaker.StartExport(text, target, Enumerable.Range(1, 5).Where(t => tiers[t - 1]).ToArray());
                work = p;
                var o = Task.Run(() => p.StandardOutput.ReadToEnd()); var e = Task.Run(() => p.StandardError.ReadToEnd());
                output = await o; error = await e;
            }
            catch (Exception x) { note = x.Message; work = null; }
        }

        void Tick()
        {
            if (work == null) return;
            Repaint();
            if (!work.HasExited || output == "" && error == "") return;
            bool good = work.ExitCode == 0;
            work.Dispose(); work = null;
            if (good) { var prefab = HumanoidMaker.Import(target); Selection.activeObject = prefab; EditorGUIUtility.PingObject(prefab); note = $"Finished: {AssetDatabase.GetAssetPath(prefab)}"; }
            else note = output != "" ? output : error;
            output = error = "";
        }
    }
}
