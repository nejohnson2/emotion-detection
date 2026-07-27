"""Canonical MediaPipe Face Mesh contour loops.

mediapipe>=0.10.35 ships only the `tasks` API -- the legacy `mp.solutions`
package (and with it `drawing_utils` and the FACEMESH_* connection sets) has
been removed. These are the standard face-mesh topology indices, embedded so
rendering does not depend on the deleted module.

Indices address the 478-point landmark array (468 mesh + 10 iris).
"""

from __future__ import annotations

FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
    379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
    234, 127, 162, 21, 54, 103, 67, 109,
]

# Subject's right eye / brow (appears on the left of an unmirrored image).
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_BROW_UPPER = [70, 63, 105, 66, 107]
RIGHT_BROW_LOWER = [46, 53, 52, 65, 55]
RIGHT_IRIS = [469, 470, 471, 472]

LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_BROW_UPPER = [300, 293, 334, 296, 336]
LEFT_BROW_LOWER = [283, 282, 295, 285]
LEFT_IRIS = [474, 475, 476, 477]

LIPS_OUTER = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
]
LIPS_INNER = [
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
    308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
]

NOSE_BRIDGE = [168, 6, 197, 195, 5, 4]

# (indices, closed) -- `closed` joins the last point back to the first.
CONTOURS: list[tuple[list[int], bool]] = [
    (FACE_OVAL, True),
    (LEFT_EYE, True),
    (RIGHT_EYE, True),
    (LIPS_OUTER, True),
    (LIPS_INNER, True),
    (LEFT_IRIS, True),
    (RIGHT_IRIS, True),
    (LEFT_BROW_UPPER, False),
    (LEFT_BROW_LOWER, False),
    (RIGHT_BROW_UPPER, False),
    (RIGHT_BROW_LOWER, False),
    (NOSE_BRIDGE, False),
]

MAX_INDEX = max(i for loop, _ in CONTOURS for i in loop)
