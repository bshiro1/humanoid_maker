using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using HumanoidTools;
using HumanoidTools.EditorTools;
using UnityEditor;
using UnityEngine;
using Debug = UnityEngine.Debug;

/// <summary>
/// Makes characters from inside the Unity editor. For people: Window > Humanoid Maker. For scripts and AI agents:
/// <code>
/// GameObject prefab = HumanoidMaker.Create("{\"name\":\"Mara\",\"params\":{\"identity.age\":31,\"hair.style\":\"bob\"}}", "Assets/Characters/Mara");
/// GameObject prefab = HumanoidMaker.Create("a tired fisherman, 60, grey beard", "Assets/Characters/Fisherman", 2, 3, 4);
/// </code>
/// The first argument is anything the command line takes: JSON, the name of a preset, a file, or plain words.
/// From outside the editor: Unity -batchmode -projectPath P -executeMethod HumanoidMaker.CreateFromCommandLine -hmSpec "..." -hmFolder Assets/Mara -quit
/// </summary>
public static class HumanoidMaker
{
    const string Key = "HumanoidMaker.Folder";

    /// <summary>The folder of the maker (it contains hm and .venv). Found by itself when the package lies inside it; otherwise set it once, or the environment variable HUMANOID_MAKER.</summary>
    public static string ToolFolder
    {
        get
        {
            var own = UnityEditor.PackageManager.PackageInfo.FindForAssembly(typeof(HumanoidMaker).Assembly);
            foreach (var p in new[] { EditorPrefs.GetString(Key, ""), Environment.GetEnvironmentVariable("HUMANOID_MAKER"), own == null ? null : Path.Combine(own.resolvedPath, "..", "..", "..") })
                if (!string.IsNullOrEmpty(p) && Directory.Exists(Path.Combine(p, "hm"))) return Path.GetFullPath(p);
            return null;
        }
        set => EditorPrefs.SetString(Key, value);
    }

    static string Python(string folder)
    {
        foreach (var p in new[] { ".venv/Scripts/python.exe", ".venv/bin/python" }) if (File.Exists(Path.Combine(folder, p))) return Path.Combine(folder, p);
        return Application.platform == RuntimePlatform.WindowsEditor ? "python" : "python3";
    }

    /// <summary>Makes the person, writes the files into a folder of the project and returns the finished prefab. Blocks the editor for one to three minutes.</summary>
    public static GameObject Create(string json, string folder, params int[] tiers)
    {
        using var p = StartExport(json, folder, tiers);
        string err = "";
        p.ErrorDataReceived += (_, e) => err += e.Data + "\n";
        p.BeginErrorReadLine();
        string text = p.StandardOutput.ReadToEnd();
        p.WaitForExit();
        if (p.ExitCode != 0) throw new Exception("Humanoid Maker: " + (string.IsNullOrWhiteSpace(text) ? err : text));
        return Import(folder);
    }

    /// <summary>Starts the command line tool and returns at once. Call Import(folder) when it has ended.</summary>
    public static Process StartExport(string json, string folder, params int[] tiers)
    {
        string tool = ToolFolder ?? throw new Exception("Humanoid Maker was not found. Set HumanoidMaker.ToolFolder to the folder that contains 'hm'.");
        if (!folder.Replace('\\', '/').StartsWith("Assets")) throw new ArgumentException("The folder must be inside Assets, for example Assets/Characters/Mara.");
        Directory.CreateDirectory(folder);
        if (tiers == null || tiers.Length == 0) tiers = new[] { 2, 3, 4 };
        var i = new ProcessStartInfo(Python(tool), $"-m hm export - --engine unity --json --tiers {string.Join(" ", tiers)} --out \"{Path.GetFullPath(folder)}\"")
        { WorkingDirectory = tool, UseShellExecute = false, CreateNoWindow = true, RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true, StandardOutputEncoding = Encoding.UTF8 };
        i.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8"; i.EnvironmentVariables["PYTHONUTF8"] = "1";
        var p = Process.Start(i);
        var bytes = new UTF8Encoding(false).GetBytes(json);
        p.StandardInput.BaseStream.Write(bytes, 0, bytes.Length);
        p.StandardInput.Close();
        return p;
    }

    /// <summary>Imports files that were exported into a folder of the project and returns the prefab (the first one when there are several models).</summary>
    public static GameObject Import(string folder)
    {
        AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
        GameObject first = null;
        foreach (var f in Directory.GetFiles(folder, "*.fbx").Select(x => x.Replace('\\', '/')).Where(x => HumanoidPostprocessor.InfoOf(x) != null))
        {
            var made = HumanoidBuilder.Build(f);
            first = first ? first : made;
        }
        AssetDatabase.SaveAssets();
        if (!first) Debug.LogWarning($"Humanoid Maker: no model with a .humanoid.json in {folder}.");
        return first;
    }

    /// <summary>For -executeMethod: -hmSpec (JSON, preset or words) -hmFolder Assets/... [-hmTiers 2,3,4]</summary>
    public static void CreateFromCommandLine()
    {
        var a = Environment.GetCommandLineArgs();
        string Arg(string n, string otherwise) { int i = Array.IndexOf(a, n); return i >= 0 && i + 1 < a.Length ? a[i + 1] : otherwise; }
        var prefab = Create(Arg("-hmSpec", "{}"), Arg("-hmFolder", "Assets/Humanoid"), Arg("-hmTiers", "2,3,4").Split(',').Select(int.Parse).ToArray());
        Debug.Log("Humanoid Maker: " + AssetDatabase.GetAssetPath(prefab));
    }
}
