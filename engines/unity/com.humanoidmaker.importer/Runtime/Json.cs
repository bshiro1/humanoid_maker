using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace HumanoidTools
{
    /// <summary>Reads JSON into Dictionary&lt;string, object&gt;, List&lt;object&gt;, string, double, bool and null. Small, no dependencies.</summary>
    public static class Json
    {
        public static object Parse(string text) { int i = 0; return Value(text, ref i); }

        public static Dictionary<string, object> Obj(object o) => o as Dictionary<string, object> ?? new Dictionary<string, object>();
        public static List<object> List(object o) => o as List<object> ?? new List<object>();
        public static object Get(object o, string key) => o is Dictionary<string, object> d && d.TryGetValue(key, out var v) ? v : null;
        public static string Str(object o, string key, string otherwise = "") => Get(o, key) as string ?? otherwise;
        public static float Num(object o, string key, float otherwise = 0) => Get(o, key) is double d ? (float)d : otherwise;
        public static bool Flag(object o, string key) => Get(o, key) is bool b && b;
        public static float[] Floats(object o)
        {
            var l = List(o);
            var r = new float[l.Count];
            for (int i = 0; i < r.Length; i++) r[i] = l[i] is double d ? (float)d : 0;
            return r;
        }

        static void Skip(string s, ref int i) { while (i < s.Length && char.IsWhiteSpace(s[i])) i++; }

        static object Value(string s, ref int i)
        {
            Skip(s, ref i);
            if (i >= s.Length) return null;
            char c = s[i];
            if (c == '{')
            {
                var d = new Dictionary<string, object>();
                i++;
                for (Skip(s, ref i); i < s.Length && s[i] != '}'; Skip(s, ref i))
                {
                    if (s[i] == ',') { i++; continue; }
                    string k = Text(s, ref i);
                    Skip(s, ref i);
                    i++; // the colon
                    d[k] = Value(s, ref i);
                }
                i++;
                return d;
            }
            if (c == '[')
            {
                var l = new List<object>();
                i++;
                for (Skip(s, ref i); i < s.Length && s[i] != ']'; Skip(s, ref i))
                {
                    if (s[i] == ',') { i++; continue; }
                    l.Add(Value(s, ref i));
                }
                i++;
                return l;
            }
            if (c == '"') return Text(s, ref i);
            int a = i;
            while (i < s.Length && ",]} \t\r\n".IndexOf(s[i]) < 0) i++;
            string w = s.Substring(a, i - a);
            if (w == "true") return true;
            if (w == "false") return false;
            return double.TryParse(w, NumberStyles.Float, CultureInfo.InvariantCulture, out double n) ? n : (object)null;
        }

        static string Text(string s, ref int i)
        {
            var b = new StringBuilder();
            for (i++; i < s.Length && s[i] != '"'; i++)
            {
                if (s[i] != '\\') { b.Append(s[i]); continue; }
                char c = s[++i];
                if (c == 'u') { b.Append((char)int.Parse(s.Substring(i + 1, 4), NumberStyles.HexNumber, CultureInfo.InvariantCulture)); i += 4; }
                else b.Append(c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c == 'b' ? '\b' : c == 'f' ? '\f' : c);
            }
            i++;
            return b.ToString();
        }
    }
}
