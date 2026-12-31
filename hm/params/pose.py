"""Hands, mirroring and variation of the preview pose. The poses themselves live in hm/poses.py."""
from ..poses import hands
from ..registry import choice, slider, toggle

P = "Pose"
_H = [("auto", "As the pose needs it"), *hands()]

PARAMS = [
    choice("pose.hands", "Hands", P, "Hands", "auto", _H, "Shape of both hands. Automatic: loose hands, fists or grips, whatever the pose needs.", ("hand pose", "fingers", "hand gesture", "both hands"), ("pose",)),
    choice("pose.left_hand", "Left hand", P, "Hands", "auto", _H, "Only the left hand.", ("left hand pose", "left fingers"), ("pose",)),
    choice("pose.right_hand", "Right hand", P, "Hands", "auto", _H, "Only the right hand.", ("right hand pose", "right fingers"), ("pose",)),
    toggle("pose.mirror", "Mirror the pose", P, "Pose", False, "Swaps left and right.", ("flip pose", "mirrored pose"), ("pose",)),
    slider("pose.variation", "Personal variation", P, "Posture", .5, 0, 1.5, "clearly different from person to person", "exactly as designed", "Nobody stands exactly like the next person. Depends on the face seed.", ("pose variation", "random pose"), ("pose",)),
    toggle("pose.props", "Objects in the hands", P, "Pose", True, "Poses such as drinking or reading get a plain cup, book, phone, tool or weapon in pictures. Never exported.", ("props", "prop", "show props"), ("pose",)),
    toggle("pose.seat", "Show the seat", P, "Pose", True, "Puts a plain block under people who sit, in pictures and films. Never exported.", ("chair", "stool", "show chair"), ("pose",)),
]
