using System;
using UnityEngine;

namespace HumanoidTools
{
    /// <summary>Lets hair and hanging cloth swing. The importer fills the chains; the capsules of the body keep them outside the skin.</summary>
    [DefaultExecutionOrder(300), AddComponentMenu("Humanoid Maker/Spring Bones")]
    public class SpringBones : MonoBehaviour
    {
        public SpringChain[] chains = Array.Empty<SpringChain>();
        [Range(0, 2)] public float gravity = 1;
        [Tooltip("Metres per second.")] public Vector3 wind;
        [Tooltip("Farther than this from the main camera nothing swings.")] public float maxDistance = 25;

        class Node { public Transform bone; public Quaternion rest; public Vector3 tip, old, tailLocal; public float length; }
        Node[][] nodes;
        Humanoid body;
        float rest;

        void OnEnable()
        {
            body = GetComponentInParent<Humanoid>();
            nodes = new Node[chains.Length][];
            for (int c = 0; c < chains.Length; c++)
            {
                var js = chains[c].joints;
                nodes[c] = new Node[js.Length];
                for (int i = 0; i < js.Length; i++)
                {
                    if (!js[i]) { nodes[c] = Array.Empty<Node>(); break; }
                    Vector3 tail = i + 1 < js.Length && js[i + 1] ? js[i + 1].localPosition : Vector3.up * (i > 0 ? js[i].localPosition.magnitude : .05f);
                    var n = new Node { bone = js[i], rest = js[i].localRotation, tailLocal = tail };
                    n.tip = n.old = js[i].TransformPoint(tail);
                    n.length = Vector3.Distance(js[i].position, n.tip);
                    nodes[c][i] = n;
                }
            }
        }

        void LateUpdate()
        {
            var cam = Camera.main;
            if (cam && (cam.transform.position - transform.position).sqrMagnitude > maxDistance * maxDistance) return;
            rest += Mathf.Min(Time.deltaTime, .05f);
            const float h = 1 / 90f; // fixed small steps look the same at every frame rate
            int steps = Mathf.Min((int)(rest / h), 5);
            rest -= steps * h;
            for (int s = 0; s < steps; s++) Step(h);
            if (steps == 0) for (int c = 0; c < nodes.Length; c++) Aim(c);
        }

        void Step(float h)
        {
            for (int c = 0; c < nodes.Length; c++)
            {
                var k = chains[c];
                foreach (var n in nodes[c])
                {
                    n.bone.localRotation = n.rest;
                    Vector3 root = n.bone.position, home = n.bone.TransformPoint(n.tailLocal);
                    if ((n.tip - home).sqrMagnitude > 1) n.tip = n.old = home; // teleported
                    Vector3 v = (n.tip - n.old) * Mathf.Pow(1 - Mathf.Clamp01(k.drag), h * 60);
                    n.old = n.tip;
                    Vector3 p = n.tip + v + (Physics.gravity * (gravity * k.gravity) + wind * 2) * (h * h);
                    p = Vector3.Lerp(p, home, 1 - Mathf.Exp(-k.stiffness * 14 * h));
                    p = root + (p - root).normalized * n.length;
                    p = Outside(p, root, n.length, k.radius);
                    n.tip = p;
                    n.bone.rotation = Quaternion.FromToRotation(home - root, p - root) * n.bone.rotation;
                }
            }
        }

        void Aim(int c)
        {
            foreach (var n in nodes[c])
            {
                n.bone.localRotation = n.rest;
                n.bone.rotation = Quaternion.FromToRotation(n.bone.TransformPoint(n.tailLocal) - n.bone.position, n.tip - n.bone.position) * n.bone.rotation;
            }
        }

        Vector3 Outside(Vector3 p, Vector3 root, float length, float radius)
        {
            if (!body) return p;
            foreach (var s in body.bodyShapes)
            {
                if (!s.bone) continue;
                Vector3 a = s.bone.TransformPoint(s.a), b = s.bone.TransformPoint(s.b), u = b - a;
                float t = Mathf.Clamp01(Vector3.Dot(p - a, u) / Mathf.Max(u.sqrMagnitude, 1e-9f)), r = s.radius + radius;
                Vector3 q = a + u * t, d = p - q;
                if (d.sqrMagnitude >= r * r || (root - q).sqrMagnitude < r * r * .8f) continue;
                p = q + d.normalized * r;
                p = root + (p - root).normalized * length;
            }
            return p;
        }
    }
}
