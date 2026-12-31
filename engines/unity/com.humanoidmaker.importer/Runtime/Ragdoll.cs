using System.Collections.Generic;
using UnityEngine;

namespace HumanoidTools
{
    /// <summary>Capsules for hit boxes, and a limp body made of rigid bodies and joints with the right masses and limits.</summary>
    public static class Ragdoll
    {
        /// <summary>physics false: only colliders (hit boxes, triggers). true: rigid bodies and joints as well.</summary>
        public static Rigidbody[] Build(Humanoid h, bool physics)
        {
            var bodies = new Dictionary<Transform, Rigidbody>();
            foreach (var s in h.bodyShapes)
            {
                if (!s.bone) continue;
                Capsule(s);
                if (!physics) continue;
                if (!s.bone.TryGetComponent<Rigidbody>(out var b)) b = s.bone.gameObject.AddComponent<Rigidbody>();
                b.mass = Mathf.Max(s.mass, .2f);
                b.interpolation = RigidbodyInterpolation.Interpolate;
                bodies[s.bone] = b;
            }
            foreach (var s in h.bodyShapes)
            {
                if (!physics || !s.bone || !s.parent || !bodies.TryGetValue(s.parent, out var p) || s.bone.TryGetComponent<CharacterJoint>(out _)) continue;
                var j = s.bone.gameObject.AddComponent<CharacterJoint>();
                j.connectedBody = p;
                // the bone runs along +Y, bending is a turn about X; Unity's joint calls the axis with the free range "twist"
                j.axis = Vector3.right; j.swingAxis = Vector3.up;
                j.lowTwistLimit = new SoftJointLimit { limit = Mathf.Clamp(s.limitX.x, -177, 177) };
                j.highTwistLimit = new SoftJointLimit { limit = Mathf.Clamp(s.limitX.y, -177, 177) };
                j.swing1Limit = new SoftJointLimit { limit = Mathf.Clamp(Mathf.Max(-s.limitY.x, s.limitY.y), 3, 177) };
                j.swing2Limit = new SoftJointLimit { limit = Mathf.Clamp(Mathf.Max(-s.limitZ.x, s.limitZ.y), 3, 177) };
                j.enableProjection = true;
            }
            var all = new Rigidbody[bodies.Count];
            bodies.Values.CopyTo(all, 0);
            return all;
        }

        static void Capsule(BodyShape s)
        {
            var t = s.bone.Find("shape");
            if (t) return;
            t = new GameObject("shape").transform;
            t.SetParent(s.bone, false);
            t.localPosition = (s.a + s.b) / 2;
            Vector3 d = s.b - s.a;
            if (d.sqrMagnitude > 1e-8f) t.localRotation = Quaternion.FromToRotation(Vector3.up, d);
            t.gameObject.layer = s.bone.gameObject.layer;
            var c = t.gameObject.AddComponent<CapsuleCollider>();
            c.direction = 1; c.radius = s.radius; c.height = d.magnitude + 2 * s.radius;
        }
    }
}
