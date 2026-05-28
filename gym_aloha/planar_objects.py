"""Procedural planar push-object specs for block-letter objects.

The push task uses simple box compounds for collision and rendering.  This keeps
MuJoCo contact stable and makes it cheap to add many shapes without maintaining
one XML file plus convex decomposition per letter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import transforms3d

from gym_aloha.constants import ASSETS_DIR, START_ARM_POSE


@dataclass(frozen=True)
class BoxPart:
    """A single rectangular bar in a planar compound object.

    MuJoCo box sizes are half extents.  The bar lies in the object-local XY plane
    with its long axis along local +X before the `yaw` rotation is applied.
    """

    name: str
    size: tuple[float, float, float]
    pos: tuple[float, float, float]
    yaw: float = 0.0


@dataclass(frozen=True)
class PlanarObjectSpec:
    """Shape specification for a free planar object pushed on the table."""

    name: str
    parts: tuple[BoxPart, ...]
    mass: float = 0.2
    friction: tuple[float, float, float] = (0.005, 0.005, 0.005)
    color: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0)
    spawn_z: float = 0.014
    inertial_diagonal: tuple[float, float, float] = (0.003, 0.003, 0.003)


# Letter drawing coordinates.  These are deliberately simple block-letter strokes
# so that every object can be represented as stable primitive box geoms.
X_LEFT = -0.060
X_MID = 0.0
X_RIGHT = 0.060
Y_BOTTOM = -0.080
Y_MID = 0.0
Y_TOP = 0.080
Y_UPPER = 0.040
Y_LOWER = -0.040

DEFAULT_THICKNESS = 0.036
DEFAULT_HALF_HEIGHT = 0.012

Segment = tuple[tuple[float, float], tuple[float, float]]


LETTER_SEGMENTS: dict[str, tuple[Segment, ...]] = {
    "A": (
        ((X_LEFT, Y_BOTTOM), (X_MID, Y_TOP)),
        ((X_MID, Y_TOP), (X_RIGHT, Y_BOTTOM)),
        ((-0.032, Y_MID), (0.032, Y_MID)),
    ),
    "B": (
        ((X_LEFT, Y_BOTTOM), (X_LEFT, Y_TOP)),
        ((X_LEFT, Y_TOP), (X_RIGHT, Y_TOP)),
        ((X_LEFT, Y_MID), (X_RIGHT, Y_MID)),
        ((X_LEFT, Y_BOTTOM), (X_RIGHT, Y_BOTTOM)),
        ((X_RIGHT, Y_TOP), (X_RIGHT, Y_MID)),
        ((X_RIGHT, Y_MID), (X_RIGHT, Y_BOTTOM)),
    ),
    "C": (
        ((X_RIGHT, Y_TOP), (X_LEFT, Y_TOP)),
        ((X_LEFT, Y_TOP), (X_LEFT, Y_BOTTOM)),
        ((X_LEFT, Y_BOTTOM), (X_RIGHT, Y_BOTTOM)),
    ),
    "D": (
        ((X_LEFT, Y_BOTTOM), (X_LEFT, Y_TOP)),
        ((X_LEFT, Y_TOP), (X_RIGHT, Y_UPPER)),
        ((X_RIGHT, Y_UPPER), (X_RIGHT, Y_LOWER)),
        ((X_RIGHT, Y_LOWER), (X_LEFT, Y_BOTTOM)),
    ),
    "E": (
        ((X_LEFT, Y_BOTTOM), (X_LEFT, Y_TOP)),
        ((X_LEFT, Y_TOP), (X_RIGHT, Y_TOP)),
        ((X_LEFT, Y_MID), (0.045, Y_MID)),
        ((X_LEFT, Y_BOTTOM), (X_RIGHT, Y_BOTTOM)),
    ),
    "F": (
        ((X_LEFT, Y_BOTTOM), (X_LEFT, Y_TOP)),
        ((X_LEFT, Y_TOP), (X_RIGHT, Y_TOP)),
        ((X_LEFT, Y_MID), (0.045, Y_MID)),
    ),
    "G": (
        ((X_RIGHT, Y_TOP), (X_LEFT, Y_TOP)),
        ((X_LEFT, Y_TOP), (X_LEFT, Y_BOTTOM)),
        ((X_LEFT, Y_BOTTOM), (X_RIGHT, Y_BOTTOM)),
        ((X_RIGHT, Y_BOTTOM), (X_RIGHT, Y_LOWER)),
        ((X_RIGHT, Y_LOWER), (X_MID, Y_LOWER)),
    ),
    "H": (
        ((X_LEFT, Y_BOTTOM), (X_LEFT, Y_TOP)),
        ((X_RIGHT, Y_BOTTOM), (X_RIGHT, Y_TOP)),
        ((X_LEFT, Y_MID), (X_RIGHT, Y_MID)),
    ),
    "I": (
        ((X_LEFT, Y_TOP), (X_RIGHT, Y_TOP)),
        ((X_MID, Y_TOP), (X_MID, Y_BOTTOM)),
        ((X_LEFT, Y_BOTTOM), (X_RIGHT, Y_BOTTOM)),
    ),
    "J": (
        ((X_LEFT, Y_TOP), (X_RIGHT, Y_TOP)),
        ((X_RIGHT, Y_TOP), (X_RIGHT, Y_BOTTOM)),
        ((X_RIGHT, Y_BOTTOM), (X_LEFT, Y_BOTTOM)),
        ((X_LEFT, Y_BOTTOM), (X_LEFT, Y_LOWER)),
    ),
    "K": (
        ((X_LEFT, Y_BOTTOM), (X_LEFT, Y_TOP)),
        ((X_LEFT, Y_MID), (X_RIGHT, Y_TOP)),
        ((X_LEFT, Y_MID), (X_RIGHT, Y_BOTTOM)),
    ),
    "L": (((X_LEFT, Y_TOP), (X_LEFT, Y_BOTTOM)), ((X_LEFT, Y_BOTTOM), (X_RIGHT, Y_BOTTOM))),
    "M": (
        ((X_LEFT, Y_BOTTOM), (X_LEFT, Y_TOP)),
        ((X_LEFT, Y_TOP), (X_MID, Y_MID)),
        ((X_MID, Y_MID), (X_RIGHT, Y_TOP)),
        ((X_RIGHT, Y_TOP), (X_RIGHT, Y_BOTTOM)),
    ),
    "N": (
        ((X_LEFT, Y_BOTTOM), (X_LEFT, Y_TOP)),
        ((X_LEFT, Y_TOP), (X_RIGHT, Y_BOTTOM)),
        ((X_RIGHT, Y_BOTTOM), (X_RIGHT, Y_TOP)),
    ),
    "O": (
        ((X_LEFT, Y_BOTTOM), (X_LEFT, Y_TOP)),
        ((X_LEFT, Y_TOP), (X_RIGHT, Y_TOP)),
        ((X_RIGHT, Y_TOP), (X_RIGHT, Y_BOTTOM)),
        ((X_RIGHT, Y_BOTTOM), (X_LEFT, Y_BOTTOM)),
    ),
    "P": (
        ((X_LEFT, Y_BOTTOM), (X_LEFT, Y_TOP)),
        ((X_LEFT, Y_TOP), (X_RIGHT, Y_TOP)),
        ((X_RIGHT, Y_TOP), (X_RIGHT, Y_MID)),
        ((X_RIGHT, Y_MID), (X_LEFT, Y_MID)),
    ),
    "Q": (
        ((X_LEFT, Y_BOTTOM), (X_LEFT, Y_TOP)),
        ((X_LEFT, Y_TOP), (X_RIGHT, Y_TOP)),
        ((X_RIGHT, Y_TOP), (X_RIGHT, Y_BOTTOM)),
        ((X_RIGHT, Y_BOTTOM), (X_LEFT, Y_BOTTOM)),
        ((0.020, -0.044), (0.070, -0.095)),
    ),
    "R": (
        ((X_LEFT, Y_BOTTOM), (X_LEFT, Y_TOP)),
        ((X_LEFT, Y_TOP), (X_RIGHT, Y_TOP)),
        ((X_RIGHT, Y_TOP), (X_RIGHT, Y_MID)),
        ((X_RIGHT, Y_MID), (X_LEFT, Y_MID)),
        ((X_LEFT, Y_MID), (X_RIGHT, Y_BOTTOM)),
    ),
    "S": (
        ((X_RIGHT, Y_TOP), (X_LEFT, Y_TOP)),
        ((X_LEFT, Y_TOP), (X_LEFT, Y_MID)),
        ((X_LEFT, Y_MID), (X_RIGHT, Y_MID)),
        ((X_RIGHT, Y_MID), (X_RIGHT, Y_BOTTOM)),
        ((X_RIGHT, Y_BOTTOM), (X_LEFT, Y_BOTTOM)),
    ),
    "T": (((X_LEFT, Y_TOP), (X_RIGHT, Y_TOP)), ((X_MID, Y_TOP), (X_MID, Y_BOTTOM))),
    "U": (
        ((X_LEFT, Y_TOP), (X_LEFT, Y_BOTTOM)),
        ((X_LEFT, Y_BOTTOM), (X_RIGHT, Y_BOTTOM)),
        ((X_RIGHT, Y_BOTTOM), (X_RIGHT, Y_TOP)),
    ),
    "V": (((X_LEFT, Y_TOP), (X_MID, Y_BOTTOM)), ((X_MID, Y_BOTTOM), (X_RIGHT, Y_TOP))),
    "W": (
        ((X_LEFT, Y_TOP), (-0.032, Y_BOTTOM)),
        ((-0.032, Y_BOTTOM), (X_MID, Y_MID)),
        ((X_MID, Y_MID), (0.032, Y_BOTTOM)),
        ((0.032, Y_BOTTOM), (X_RIGHT, Y_TOP)),
    ),
    "X": (((X_LEFT, Y_TOP), (X_RIGHT, Y_BOTTOM)), ((X_RIGHT, Y_TOP), (X_LEFT, Y_BOTTOM))),
    "Y": (
        ((X_LEFT, Y_TOP), (X_MID, Y_MID)),
        ((X_RIGHT, Y_TOP), (X_MID, Y_MID)),
        ((X_MID, Y_MID), (X_MID, Y_BOTTOM)),
    ),
    "Z": (
        ((X_LEFT, Y_TOP), (X_RIGHT, Y_TOP)),
        ((X_RIGHT, Y_TOP), (X_LEFT, Y_BOTTOM)),
        ((X_LEFT, Y_BOTTOM), (X_RIGHT, Y_BOTTOM)),
    ),
}


def _fmt(values: Iterable[float]) -> str:
    return " ".join(f"{float(v):.8g}" for v in values)


def _box_part_from_segment(
    letter: str,
    index: int,
    segment: Segment,
    thickness: float = DEFAULT_THICKNESS,
    half_height: float = DEFAULT_HALF_HEIGHT,
) -> BoxPart:
    p0 = np.array(segment[0], dtype=np.float64)
    p1 = np.array(segment[1], dtype=np.float64)
    delta = p1 - p0
    length = float(np.linalg.norm(delta))
    if length <= 0:
        raise ValueError(f"Letter {letter} has a zero-length segment at index {index}")
    center = (p0 + p1) / 2.0
    yaw = float(math.atan2(delta[1], delta[0]))
    # Extend each stroke by half a stroke width at both ends.  Adjacent
    # perpendicular strokes then overlap by a full stroke-width square at their
    # joint, eliminating concave/notched corners between letter components.
    return BoxPart(
        name=f"{letter.lower()}_part_{index}",
        size=(length / 2.0 + thickness / 2.0, thickness / 2.0, half_height),
        pos=(float(center[0]), float(center[1]), 0.0),
        yaw=yaw,
    )


def make_letter_spec(letter: str) -> PlanarObjectSpec:
    """Create a block-letter object spec from its stroke definition."""
    normalized = letter.upper()
    if normalized not in LETTER_SEGMENTS:
        raise ValueError(f"Unknown planar letter '{letter}'. Available: {available_shapes()}")
    parts = tuple(
        _box_part_from_segment(normalized, i, segment)
        for i, segment in enumerate(LETTER_SEGMENTS[normalized])
    )
    return PlanarObjectSpec(name=normalized, parts=parts)


PLANAR_OBJECT_SPECS: dict[str, PlanarObjectSpec] = {
    letter: make_letter_spec(letter) for letter in LETTER_SEGMENTS
}


def available_shapes() -> tuple[str, ...]:
    """Return available procedural planar shape names."""
    return tuple(sorted(LETTER_SEGMENTS))


def get_planar_object_spec(shape: str | PlanarObjectSpec) -> PlanarObjectSpec:
    """Resolve a letter name or already-built spec to a spec object."""
    if isinstance(shape, PlanarObjectSpec):
        return shape
    normalized = shape.upper()
    if normalized not in PLANAR_OBJECT_SPECS:
        raise ValueError(f"Unknown planar shape '{shape}'. Available: {available_shapes()}")
    return PLANAR_OBJECT_SPECS[normalized]


def sample_planar_object_pose(shape: str | PlanarObjectSpec = "T", seed=None) -> np.ndarray:
    """Sample a centered free-joint pose [x, y, z, qw, qx, qy, qz].

    Keep spawn randomness small and centered.  This avoids edge cases while not
    using radius-dependent spawn limits, so all letters share the same initial
    position distribution.
    """
    spec = get_planar_object_spec(shape)
    rng = np.random.RandomState(seed)
    x_limit = 0.035
    y_limit = 0.030
    position = np.array(
        [
            rng.uniform(-x_limit, x_limit),
            rng.uniform(-y_limit, y_limit),
            spec.spawn_z,
        ],
        dtype=np.float64,
    )
    theta = rng.uniform(0.0, 2.0 * np.pi)
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    quat = transforms3d.quaternions.mat2quat(rot)
    return np.concatenate([position, quat])


def _object_body_xml(spec: PlanarObjectSpec) -> str:
    rgba = _fmt(spec.color)
    friction = _fmt(spec.friction)
    inertial = _fmt(spec.inertial_diagonal)
    lines = [
        f'        <body name="push_object" pos="0 0 {spec.spawn_z:.8g}">',
        '            <joint name="push_object_joint" type="free" frictionloss="0.002" />',
        f'            <inertial pos="0 0 0" mass="{spec.mass:.8g}" diaginertia="{inertial}" />',
    ]
    for part in spec.parts:
        lines.append(
            "            "
            f'<geom name="{part.name}" type="box" '
            f'size="{_fmt(part.size)}" pos="{_fmt(part.pos)}" euler="0 0 {part.yaw:.8g}" '
            f'rgba="{rgba}" contype="1" conaffinity="1" condim="4" '
            'solimp="2 1 0.01" solref="0.01 1" '
            f'friction="{friction}" />'
        )
    lines.append("        </body>")
    return "\n".join(lines)


def build_planar_push_xml(spec: PlanarObjectSpec) -> str:
    """Build a complete MJCF XML string for the ALOHA planar-push task."""
    object_pose = [0.0, 0.0, spec.spawn_z, 1.0, 0.0, 0.0, 0.0]
    key_qpos = _fmt([*START_ARM_POSE, *object_pose])
    return f"""<mujoco model="aloha_planar_push_{spec.name.lower()}">
    <include file="scene_push.xml"/>

    <worldbody>
{_object_body_xml(spec)}
    </worldbody>

    <keyframe>
        <key qpos="{key_qpos}"/>
    </keyframe>
</mujoco>
"""


def planar_push_xml_path(shape: str | PlanarObjectSpec, write: bool = True) -> Path:
    """Return the generated MJCF file path for a planar push shape.

    The file is generated next to the other ALOHA XML files so relative includes
    and mesh directories in `scene_push.xml` continue to resolve correctly.
    """
    spec = get_planar_object_spec(shape)
    path = ASSETS_DIR / "aloha" / f"bimanual_viperx_planar_push_{spec.name.lower()}.xml"
    if write:
        xml = build_planar_push_xml(spec)
        if not path.exists() or path.read_text() != xml:
            path.write_text(xml)
    return path
