using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;

namespace HumanoidTools
{
    /// <summary>
    /// The living part of an imported character. It sits on the root of the prefab.
    /// <code>
    /// var h = GetComponent&lt;Humanoid&gt;();
    /// h.SetMood("happy", 0.8f);              // names: h.Moods
    /// h.SetExpression("jawOpen", 0.3f);      // any of the 52 ARKit names or h.Expressions, 0 to 1
    /// h.LookAt(player.transform);            // eyes, eyelids, head and neck; h.StopLooking() ends it
    /// h.Say("Hello, who are you?");          // moves the lips to a text without sound
    /// h.Speak(audioClip);                    // plays a voice and moves the lips to it
    /// h.Blink();                             // blinking also happens by itself (autoBlink)
    /// h.SetTier(0);                          // force a level of detail, -1 = automatic
    /// var hand = h.GetSocket("grip_right");  // a Transform to parent a tool to
    /// </code>
    /// Everything runs in LateUpdate, after the Animator, and adds to the animation.
    /// </summary>
    [DisallowMultipleComponent, DefaultExecutionOrder(200), AddComponentMenu("Humanoid Maker/Humanoid")]
    public class Humanoid : MonoBehaviour
    {
        [Header("Face")]
        [Tooltip("Blink by itself every few seconds.")] public bool autoBlink = true;
        [Tooltip("Average number of blinks per minute.")] [Range(2, 40)] public float blinksPerMinute = 15;
        [Tooltip("Tiny eye movements that keep a face from looking frozen.")] public bool livingEyes = true;
        [Tooltip("Mood at the start, a name out of Moods.")] public string mood = "";
        [Range(0, 1)] public float moodStrength = 1;

        [Header("Look at")]
        [Tooltip("The character looks at this. Empty = straight ahead.")] public Transform lookTarget;
        [Range(0, 1)] public float headShare = .6f;
        [Range(0, 80)] public float headLimit = 55;
        [Range(1, 20)] public float headSpeed = 5;

        [Header("Speech")]
        public AudioSource voice;
        [Range(0, 2)] public float lipStrength = 1;
        [Tooltip("Talk clips move the lips. Say and Speak take the lips in any case.")] public bool clipLips = true;

        [Header("Body")]
        [Tooltip("Helper bones share the roll of the arms and legs.")] public bool twistBones = true;

        // filled by the importer
        [HideInInspector] public Transform head, neck, leftEye, rightEye;
        [HideInInspector] public ShapeMix[] moods = Array.Empty<ShapeMix>(), visemes = Array.Empty<ShapeMix>();
        [HideInInspector] public TwistBone[] twists = Array.Empty<TwistBone>();
        [HideInInspector] public BodyShape[] bodyShapes = Array.Empty<BodyShape>();
        [HideInInspector] public Socket[] sockets = Array.Empty<Socket>();
        [HideInInspector] public FoldDriver[] folds = Array.Empty<FoldDriver>();
        [HideInInspector] public float heightCm;
        [HideInInspector] public TextAsset info;

        struct Slot { public SkinnedMeshRenderer mesh; public int index; }
        class Channel { public readonly List<Slot> slots = new List<Slot>(); public float set, now, shown, seen, clip; public bool eye, blink, mouth; }

        readonly Dictionary<string, Channel> channels = new Dictionary<string, Channel>(StringComparer.Ordinal);
        readonly Dictionary<string, ShapeMix> moodByName = new Dictionary<string, ShapeMix>(StringComparer.OrdinalIgnoreCase), visemeByName = new Dictionary<string, ShapeMix>(StringComparer.OrdinalIgnoreCase);
        readonly Dictionary<ShapeMix, float> moodNow = new Dictionary<ShapeMix, float>(), sound = new Dictionary<ShapeMix, float>();
        readonly List<ShapeMix> scratch = new List<ShapeMix>();
        readonly List<Renderer> skin = new List<Renderer>();
        readonly float[] wave = new float[512], spectrum = new float[512];
        MaterialPropertyBlock block;
        ShapeMix moodGoal, soundGoal;
        float moodGoalStrength, moodSpeed = 3, soundGoalStrength, blinkAt, blinkTime = -1, dartAt;
        Vector2 dart, gaze;
        Quaternion headTurn = Quaternion.identity;
        Vector3? lookPoint;
        Coroutine talking;
        Animator animator;
        AnimationClip lastClip;
        bool lastTalks;
        readonly List<AnimatorClipInfo> playing = new List<AnimatorClipInfo>();
        bool ready, folded;
        readonly Dictionary<Transform, (Quaternion before, Quaternion after)> turned = new Dictionary<Transform, (Quaternion, Quaternion)>();

        static readonly int FoldL = Shader.PropertyToID("_FoldLeft"), FoldR = Shader.PropertyToID("_FoldRight");

        /// <summary>Names for SetExpression: the blend shapes in the file (ARKit names such as jawOpen, mouthSmileLeft).</summary>
        public IEnumerable<string> Expressions { get { Prepare(); return channels.Keys; } }
        /// <summary>Names for SetMood.</summary>
        public IEnumerable<string> Moods { get { foreach (var m in moods) yield return m.name; } }
        /// <summary>Names for SetViseme (viseme_aa, viseme_PP ...).</summary>
        public IEnumerable<string> Visemes { get { foreach (var m in visemes) yield return m.name; } }
        /// <summary>True while Say or Speak is running.</summary>
        public bool IsSpeaking => talking != null;

        void Awake() { Prepare(); }

        void Start()
        {
            blinkAt = Time.time + UnityEngine.Random.Range(.5f, 4f);
            if (!string.IsNullOrEmpty(mood)) SetMood(mood, moodStrength, 0);
        }

        void Prepare()
        {
            if (ready) return;
            ready = true;
            foreach (var m in moods) moodByName[m.name] = m;
            foreach (var v in visemes) visemeByName[v.name] = v;
            foreach (var r in GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                var mesh = r.sharedMesh;
                if (!mesh) continue;
                for (int i = 0; i < mesh.blendShapeCount; i++)
                {
                    string n = mesh.GetBlendShapeName(i);
                    n = n.Substring(n.LastIndexOf('.') + 1);
                    if (!channels.TryGetValue(n, out var c)) channels[n] = c = new Channel { eye = n.StartsWith("eye", StringComparison.Ordinal), blink = n.StartsWith("eyeBlink", StringComparison.Ordinal), mouth = n.StartsWith("mouth", StringComparison.Ordinal) || n.StartsWith("jaw", StringComparison.Ordinal) || n.StartsWith("tongue", StringComparison.Ordinal) };
                    c.slots.Add(new Slot { mesh = r, index = i });
                }
                foreach (var m in r.sharedMaterials) if (m && m.HasProperty(FoldL) && m.GetFloat("_Folds") > .5f) { skin.Add(r); break; }
            }
        }

        // ------------------------------------------------------------------ what a game calls

        /// <summary>Set one blend shape by hand, 0 to 1. Returns false when the character has no such shape.</summary>
        public bool SetExpression(string name, float weight)
        {
            Prepare();
            if (!channels.TryGetValue(name, out var c)) return false;
            c.set = Mathf.Clamp01(weight);
            return true;
        }

        /// <summary>The value that was set by hand with SetExpression.</summary>
        public float GetExpression(string name) { Prepare(); return channels.TryGetValue(name, out var c) ? c.set : 0; }

        /// <summary>All expressions that were set by hand back to 0.</summary>
        public void ClearExpressions() { foreach (var c in channels.Values) c.set = 0; }

        /// <summary>Blend to a mood ("happy", "angry" ...; empty = neutral) within some seconds. Returns false when the name is unknown.</summary>
        public bool SetMood(string name, float strength = 1, float seconds = .35f)
        {
            Prepare();
            mood = name; moodStrength = strength;
            ShapeMix m = null;
            bool known = string.IsNullOrEmpty(name) || name == "neutral" || moodByName.TryGetValue(name, out m);
            moodGoal = m; moodGoalStrength = m == null ? 0 : Mathf.Clamp01(strength);
            moodSpeed = seconds <= 0 ? 1e6f : 1 / seconds;
            return known;
        }

        /// <summary>Close and open the eyes once.</summary>
        public void Blink() { if (blinkTime < 0) blinkTime = 0; }

        /// <summary>Look at a moving thing with eyes, eyelids, neck and head.</summary>
        public void LookAt(Transform target) { lookTarget = target; lookPoint = null; }
        /// <summary>Look at a point in the world.</summary>
        public void LookAt(Vector3 worldPoint) { lookTarget = null; lookPoint = worldPoint; }
        /// <summary>Look straight ahead again.</summary>
        public void StopLooking() { lookTarget = null; lookPoint = null; }

        /// <summary>Hold a speech sound (viseme_aa ...). For your own lip sync data; call with 0 to release.</summary>
        public bool SetViseme(string name, float weight)
        {
            Prepare();
            if (!visemeByName.TryGetValue(name, out var v) && !visemeByName.TryGetValue("viseme_" + name, out v)) return false;
            soundGoal = weight > 0 ? v : null; soundGoalStrength = weight;
            return true;
        }

        /// <summary>Play a voice recording and move the lips to its loudness and colour.</summary>
        public void Speak(AudioClip clip)
        {
            if (!clip) return;
            if (!voice)
            {
                voice = (head ? head : transform).gameObject.AddComponent<AudioSource>();
                voice.spatialBlend = 1; voice.minDistance = 1; voice.playOnAwake = false;
            }
            StopSpeaking();
            voice.clip = clip;
            voice.Play();
            talking = StartCoroutine(Listen());
        }

        /// <summary>Move the lips as if the text was spoken, about 14 letters per second. Without sound.</summary>
        public void Say(string text, float lettersPerSecond = 14)
        {
            StopSpeaking();
            if (!string.IsNullOrEmpty(text)) talking = StartCoroutine(Read(text.ToLowerInvariant(), 1 / Mathf.Max(lettersPerSecond, 1)));
        }

        public void StopSpeaking()
        {
            if (talking != null) StopCoroutine(talking);
            talking = null; soundGoal = null;
            if (voice && voice.isPlaying) voice.Stop();
        }

        /// <summary>Force a level of detail (0 = finest), -1 = let the distance decide.</summary>
        public void SetTier(int level) { var g = GetComponentInChildren<LODGroup>(); if (g) g.ForceLOD(level); }

        /// <summary>A named place on the body (grip_right, head_top, holster_left ...), null when there is none.</summary>
        public Transform GetSocket(string name) { foreach (var s in sockets) if (s.name == name) return s.point; return null; }

        /// <summary>Colliders and joints for a limp body. Turns the Animator off. Returns the parts.</summary>
        public Rigidbody[] StartRagdoll() { var a = GetComponent<Animator>(); if (a) a.enabled = false; return Ragdoll.Build(this, true); }

        // ------------------------------------------------------------------ every frame

        void LateUpdate() => Step(Time.deltaTime);

        /// <summary>One step of the face. LateUpdate calls it; tools and tests can call it themselves.</summary>
        public void Step(float dt)
        {
            Prepare();
            FacesOfClips();
            Mix(moodNow, moodGoal, moodGoalStrength, dt * moodSpeed);
            Mix(sound, soundGoal, soundGoalStrength * lipStrength, dt * 11);
            Eyes(dt);
            Blinking(dt);
            foreach (var c in channels.Values)
            {
                float w = Mathf.Clamp01(c.now);
                c.shown = w;
                if (Mathf.Abs(w - c.seen) < .0005f && (w > 0 || c.seen == 0)) { c.shown = c.seen; continue; }
                foreach (var s in c.slots) if (s.mesh) s.mesh.SetBlendShapeWeight(s.index, w * 100);
            }
            Folds();
            if (twistBones) Twist();
        }

        /// <summary>The Animator has just written the face of its clip into the meshes: moving lips in talk_1, pain in death. What differs from our own
        /// last value is taken as the face of the clip; a mood of yours takes the place of its mood, Say and Speak take its lips.</summary>
        void FacesOfClips()
        {
            float felt = 0;
            foreach (var m in moodNow.Values) felt = Mathf.Max(felt, m);
            felt = Mathf.Clamp01(felt);
            bool lips = clipLips && talking == null, talks = TalkClip();
            foreach (var c in channels.Values)
            {
                c.now = c.set;
                if (c.slots.Count == 0 || !c.slots[0].mesh) continue;
                c.seen = c.slots[0].mesh.GetBlendShapeWeight(c.slots[0].index) / 100;
                if (c.seen < .0005f || Mathf.Abs(c.seen - c.shown) > .0005f) c.clip = c.seen; // equal: nobody else wrote here, or the same value again
                if (c.clip == 0 || (c.blink && autoBlink) || (c.mouth && !lips)) continue;
                c.now += c.clip * (c.eye || (c.mouth && talks) ? 1 : 1 - felt);
            }
        }

        bool TalkClip()
        {
            if (!animator) animator = GetComponent<Animator>();
            if (!animator || !animator.isActiveAndEnabled || !animator.runtimeAnimatorController) return false;
            animator.GetCurrentAnimatorClipInfo(0, playing);
            if (playing.Count == 0) return false;
            var clip = playing[0].clip;
            if (clip != lastClip) { lastClip = clip; lastTalks = clip && clip.name.Contains("talk"); }
            return lastTalks;
        }

        void Add(string shape, float w) { if (channels.TryGetValue(shape, out var c)) c.now += w; }

        void Mix(Dictionary<ShapeMix, float> now, ShapeMix goal, float strength, float step)
        {
            if (goal != null && !now.ContainsKey(goal)) now[goal] = 0;
            if (now.Count == 0) return;
            scratch.Clear();
            scratch.AddRange(now.Keys);
            foreach (var m in scratch)
            {
                float w = Mathf.MoveTowards(now[m], m == goal ? strength : 0, step);
                if (w <= 0 && m != goal) { now.Remove(m); continue; }
                now[m] = w;
                float s = w * w * (3 - 2 * w); // soft start and stop
                if (w > 1) s = w;
                foreach (var x in m.shapes) Add(x.shape, x.weight * s);
            }
        }

        void Turn(Transform t, Quaternion worldTurn)
        {
            // Without an Animator nobody puts the bone back, so our own turn of the last frame is taken off first.
            if (turned.TryGetValue(t, out var m) && Quaternion.Angle(t.localRotation, m.after) < .01f) t.localRotation = m.before;
            var before = t.localRotation;
            t.rotation = worldTurn * t.rotation;
            turned[t] = (before, t.localRotation);
        }

        void Eyes(float dt)
        {
            if (!head || !leftEye || !rightEye) return;
            bool looking = lookTarget || lookPoint.HasValue;
            // take our turns of the last frame off, then measure
            foreach (var t in new[] { neck, head }) if (t && turned.TryGetValue(t, out var m) && Quaternion.Angle(t.localRotation, m.after) < .01f) { t.localRotation = m.before; turned.Remove(t); }
            Vector3 mid = (leftEye.position + rightEye.position) / 2, right = (rightEye.position - leftEye.position).normalized;
            Vector3 up = Vector3.Cross(HeadForward(right), right).normalized, fwd = Vector3.Cross(right, up);
            Vector3 goal = lookTarget ? lookTarget.position : lookPoint ?? mid + fwd;
            Quaternion want = Quaternion.identity;
            if (looking)
            {
                Vector3 d = (goal - mid).normalized;
                float yaw = Mathf.Atan2(Vector3.Dot(d, right), Vector3.Dot(d, fwd)) * Mathf.Rad2Deg, pitch = Mathf.Asin(Mathf.Clamp(Vector3.Dot(d, up), -1, 1)) * Mathf.Rad2Deg;
                yaw = Mathf.Clamp(yaw * headShare, -headLimit, headLimit); pitch = Mathf.Clamp(pitch * headShare, -headLimit * .6f, headLimit * .6f);
                want = Quaternion.AngleAxis(yaw, transform.up) * Quaternion.AngleAxis(-pitch, right);
            }
            headTurn = Quaternion.Slerp(headTurn, want, 1 - Mathf.Exp(-headSpeed * dt));
            if (Quaternion.Angle(headTurn, Quaternion.identity) > .02f)
            {
                if (neck) Turn(neck, Quaternion.Slerp(Quaternion.identity, headTurn, .4f));
                Turn(head, Quaternion.Slerp(Quaternion.identity, headTurn, neck ? .6f : 1));
                mid = (leftEye.position + rightEye.position) / 2; right = (rightEye.position - leftEye.position).normalized;
                up = Vector3.Cross(HeadForward(right), right).normalized; fwd = Vector3.Cross(right, up);
            }
            if (livingEyes && Time.time > dartAt) { dartAt = Time.time + UnityEngine.Random.Range(.4f, 2.4f); dart = UnityEngine.Random.insideUnitCircle * (looking ? .7f : 1.6f); }
            Vector2 aim = livingEyes ? dart : Vector2.zero;
            Vector2 l = aim, r = aim;
            if (looking) { l += Angles(goal - leftEye.position, right, up, fwd); r += Angles(goal - rightEye.position, right, up, fwd); }
            l = Limit(l); r = Limit(r);
            TurnEye(leftEye, l, right, up); TurnEye(rightEye, r, right, up);
            // eyelids follow the eyeballs; 35 degrees sideways and 25 up or down are a full shape
            gaze = (l + r) / 2;
            Add(gaze.x > 0 ? "eyeLookInLeft" : "eyeLookOutLeft", Mathf.Abs(l.x) / 35); Add(gaze.x > 0 ? "eyeLookOutRight" : "eyeLookInRight", Mathf.Abs(r.x) / 35);
            string v = gaze.y > 0 ? "eyeLookUp" : "eyeLookDown";
            Add(v == "eyeLookUp" ? "eyeLookUpLeft" : "eyeLookDownLeft", Mathf.Abs(gaze.y) / 25); Add(v == "eyeLookUp" ? "eyeLookUpRight" : "eyeLookDownRight", Mathf.Abs(gaze.y) / 25);
        }

        [HideInInspector] public Vector3 headForwardLocal = Vector3.forward;
        Vector3 HeadForward(Vector3 right) => Vector3.ProjectOnPlane(head.TransformDirection(headForwardLocal), right).normalized;
        static Vector2 Limit(Vector2 a) => new Vector2(Mathf.Clamp(a.x, -34, 34), Mathf.Clamp(a.y, -28, 22));
        static Vector2 Angles(Vector3 d, Vector3 right, Vector3 up, Vector3 fwd)
        {
            d.Normalize();
            return new Vector2(Mathf.Atan2(Vector3.Dot(d, right), Mathf.Max(Vector3.Dot(d, fwd), .05f)), Mathf.Asin(Mathf.Clamp(Vector3.Dot(d, up), -1, 1))) * Mathf.Rad2Deg;
        }
        void TurnEye(Transform eye, Vector2 a, Vector3 right, Vector3 up) => Turn(eye, Quaternion.AngleAxis(a.x, up) * Quaternion.AngleAxis(-a.y, right));

        void Blinking(float dt)
        {
            if (autoBlink && blinkTime < 0 && Time.time > blinkAt) { blinkTime = 0; blinkAt = Time.time + 60 / blinksPerMinute * UnityEngine.Random.Range(.4f, 1.7f); }
            if (blinkTime < 0) return;
            blinkTime += dt;
            float w = blinkTime < .07f ? blinkTime / .07f : blinkTime < .1f ? 1 : 1 - (blinkTime - .1f) / .15f; // lids close faster than they open
            if (w <= 0) { blinkTime = -1; return; }
            w = Mathf.SmoothStep(0, 1, w);
            foreach (var n in BlinkShapes) if (channels.TryGetValue(n, out var c)) c.now = Mathf.Max(c.now, w);
            foreach (var n in WideShapes) if (channels.TryGetValue(n, out var c)) c.now *= 1 - w;
        }
        static readonly string[] BlinkShapes = { "eyeBlinkLeft", "eyeBlinkRight" }, WideShapes = { "eyeWideLeft", "eyeWideRight", "eyeSquintLeft", "eyeSquintRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeLookDownLeft", "eyeLookDownRight" };

        void Folds()
        {
            if (skin.Count == 0) return;
            Vector4 l = Vector4.zero, r = Vector4.zero;
            foreach (var f in folds)
                if (channels.TryGetValue(f.shape, out var c)) { if (f.left) l += f.share * c.shown; else r += f.share * c.shown; }
            bool any = l.sqrMagnitude + r.sqrMagnitude > 1e-5f;
            if (!any && !folded) return; // a property block costs the SRP batcher, so a face at rest has none
            folded = any;
            block ??= new MaterialPropertyBlock();
            block.Clear();
            if (any) { block.SetVector(FoldL, Vector4.Min(l, Vector4.one)); block.SetVector(FoldR, Vector4.Min(r, Vector4.one)); }
            foreach (var s in skin) if (s) s.SetPropertyBlock(any ? block : null);
        }

        void Twist()
        {
            foreach (var t in twists)
            {
                if (!t.bone || !t.source) continue;
                Quaternion q = t.aboutParent ? t.source.localRotation * Quaternion.Inverse(t.sourceRest) : Quaternion.Inverse(t.sourceRest) * t.source.localRotation;
                if (q.w < 0) q = new Quaternion(-q.x, -q.y, -q.z, -q.w);
                float roll = 2 * Mathf.Atan2(q.y, q.w) * Mathf.Rad2Deg;
                t.bone.localRotation = t.rest * Quaternion.AngleAxis(t.share * roll, Vector3.up);
            }
        }

        // ------------------------------------------------------------------ speech

        void Sound(string name, float w) { visemeByName.TryGetValue("viseme_" + name, out soundGoal); soundGoalStrength = w; }

        IEnumerator Listen()
        {
            float loud = .05f;
            while (voice && voice.isPlaying)
            {
                voice.GetOutputData(wave, 0);
                float e = 0;
                foreach (float x in wave) e += x * x;
                e = Mathf.Sqrt(e / wave.Length);
                loud = Mathf.Max(loud * Mathf.Exp(-Time.deltaTime * .4f), e, .02f);
                voice.GetSpectrumData(spectrum, 0, FFTWindow.Hanning);
                float hz = AudioSettings.outputSampleRate / 2f / spectrum.Length, low = Band(150, 500, hz), mid = Band(500, 1100, hz), front = Band(1700, 3000, hz), hiss = Band(4000, 9000, hz), all = low + mid + front + hiss + 1e-9f;
                float open = Mathf.Clamp01(e / loud * 1.5f);
                if (open < .12f) Sound("sil", 1);
                else if (hiss / all > .35f) Sound("SS", open);
                else if (mid / all > .38f) Sound("aa", open);
                else if (front / all > .2f) Sound(low > mid ? "I" : "E", open);
                else Sound(mid > low * .5f ? "O" : "U", open);
                yield return null;
            }
            soundGoal = null; talking = null;
        }

        float Band(float from, float to, float hz)
        {
            float s = 0;
            for (int i = Mathf.Max(1, (int)(from / hz)); i < Mathf.Min(spectrum.Length, (int)(to / hz)); i++) s += spectrum[i];
            return s;
        }

        IEnumerator Read(string s, float letter)
        {
            for (int i = 0; i < s.Length; i++)
            {
                char c = s[i], n = i + 1 < s.Length ? s[i + 1] : ' ';
                float time = letter, w = .8f;
                string v = null;
                if (c == 't' && n == 'h') { v = "TH"; i++; }
                else if ((c == 's' || c == 'c') && n == 'h') { v = "CH"; i++; }
                else if (c == 'o' && n == 'o') { v = "U"; i++; time *= 1.7f; }
                else if (c == 'e' && n == 'e') { v = "I"; i++; time *= 1.7f; }
                else switch (c)
                {
                    case 'a': v = "aa"; w = 1; time *= 1.4f; break;
                    case 'e': v = "E"; time *= 1.1f; break;
                    case 'i': case 'y': v = "I"; time *= 1.2f; break;
                    case 'o': v = "O"; w = 1; time *= 1.4f; break;
                    case 'u': case 'w': v = "U"; time *= 1.2f; break;
                    case 'p': case 'b': case 'm': v = "PP"; w = 1; break;
                    case 'f': case 'v': v = "FF"; break;
                    case 't': case 'd': v = "DD"; break;
                    case 'k': case 'g': case 'c': case 'q': case 'x': v = "kk"; break;
                    case 'j': v = "CH"; break;
                    case 's': case 'z': v = "SS"; break;
                    case 'n': case 'l': v = "nn"; break;
                    case 'r': v = "RR"; break;
                    case ',': case ';': case ':': v = "sil"; time = .22f; break;
                    case '.': case '!': case '?': v = "sil"; time = .4f; break;
                    case ' ': time = letter * .4f; break;
                    default: continue;
                }
                if (v != null) Sound(v, w);
                yield return new WaitForSeconds(time);
            }
            soundGoal = null; talking = null;
        }
    }
}
