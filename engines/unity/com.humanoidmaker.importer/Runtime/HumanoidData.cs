using System;
using UnityEngine;

namespace HumanoidTools
{
    /// <summary>One blend shape and how strong it is (0 to 1).</summary>
    [Serializable] public struct ShapeWeight { public string shape; public float weight; }

    /// <summary>A named mix of blend shapes: a mood ("happy") or a speech sound ("viseme_aa").</summary>
    [Serializable] public class ShapeMix { public string name; public ShapeWeight[] shapes = Array.Empty<ShapeWeight>(); }

    /// <summary>A helper bone that takes over a share of the roll of a limb, so wrists and shoulders do not wring like candy paper.</summary>
    [Serializable] public class TwistBone { public Transform bone, source; public float share; public bool aboutParent; [HideInInspector] public Quaternion rest = Quaternion.identity, sourceRest = Quaternion.identity; }

    /// <summary>A capsule of the body in the local space of its bone.</summary>
    [Serializable] public class BodyShape
    {
        public Transform bone; public Vector3 a, b; public float radius, mass; public Transform parent;
        public Vector2 limitX, limitY, limitZ;
    }

    /// <summary>A strand of hair or a hanging piece of cloth that swings.</summary>
    [Serializable] public class SpringChain { public string name; public Transform[] joints = Array.Empty<Transform>(); public float stiffness = .5f, drag = .3f, gravity = .1f, radius = .01f; }

    /// <summary>A named place to hang things on, for example grip_right, holster_left, head_top.</summary>
    [Serializable] public class Socket { public string name; public Transform point; [TextArea] public string use; }

    /// <summary>Share of a blend shape in the four groups of expression folds (r brows up, g frown, b smile, a mouth and chin).</summary>
    [Serializable] public struct FoldDriver { public string shape; public Vector4 share; public bool left; }
}
