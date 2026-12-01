"""
python/wdb/opponents.py

Standalone opponent policies.
Ticket: CG-2
Role: Mechanics Programmer (Co-Driver).

Ownership boundary:
    This module owns isolated opponent mechanics only.
    It does not modify the core PPO pipeline, observation system,
    action codec, or training loops.

Coordinate convention:
    +x = RIGHT
    -x = LEFT
    +y = DOWN
    -y = UP

World units:
    PPM = 12.0
    Default map center = (0.0, 9.4944)
    Default map radius = 68.7207
    DeathBall radius = 1.0417

Dependencies:
    Python standard library.
    wdb.action_codec (optional import for canonical action masks).
"""

from math import hypot, isfinite


# ============================================================
# Canonical action codec integration
# ============================================================

try:
    from .action_codec import tuple_to_mask

except ImportError:
    try:
        from wdb.action_codec import tuple_to_mask

    except ImportError:
        tuple_to_mask = None


def _fallback_tuple_to_mask(action_tuple: tuple[int, int, int, int]) -> int:
    """
    Fallback implementation of vocab.v2 tuple-to-mask conversion.

    Used only when wdb.action_codec cannot be imported.

    Bit assignments:
        bit 0 = left
        bit 1 = right
        bit 2 = up
        bit 3 = down
        bit 4 = heavy
        bit 5 = grapple
    """

    move_dir, jump_dir, heavy, grapple = action_tuple

    mask = 0

    if move_dir == 0:
        mask |= 1
    elif move_dir == 2:
        mask |= 2

    if jump_dir == 0:
        mask |= 8
    elif jump_dir == 2:
        mask |= 4

    if heavy:
        mask |= 16

    if grapple:
        mask |= 32

    return mask


# ============================================================
# Default verified WDB map configuration
# ============================================================

DEFAULT_PPM = 12.0

DEFAULT_MAP_CENTER = (0.0, 9.4944)
DEFAULT_MAP_RADIUS = 68.7207

DEFAULT_DEATHBALL_RADIUS = 1.0417

# Proportional safety thresholds.
#
# The edge threshold is 90% of map_radius.
# The ball danger threshold preserves the original 2.5-unit
# threshold on the verified 68.7207-unit WDB map.
#
# Both automatically scale with different map sizes.

EDGE_CENTER_LIMIT_RATIO = 0.90
EDGE_MARGIN_RATIO = 0.10

BALL_DANGER_RATIO = 2.5 / DEFAULT_MAP_RADIUS


# ============================================================
# Raw-state adapter utilities
# ============================================================

def _safe_float(value, default: float = 0.0) -> float:
    """Convert a value into a finite float."""

    try:
        result = float(value)

        if not isfinite(result):
            return default

        return result

    except (TypeError, ValueError, OverflowError):
        return default


def _first(mapping, *keys, default=None):
    """Return the first present, non-None dictionary value."""

    if not isinstance(mapping, dict):
        return default

    for key in keys:
        value = mapping.get(key)

        if value is not None:
            return value

    return default


def _vector(value, default=(0.0, 0.0)):
    """Extract a two-dimensional vector."""

    if value is None:
        return default

    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return (
            _safe_float(value[0], default[0]),
            _safe_float(value[1], default[1]),
        )

    if isinstance(value, dict):
        return (
            _safe_float(
                _first(value, "x", "vx", default=default[0]),
                default[0],
            ),
            _safe_float(
                _first(value, "y", "vy", default=default[1]),
                default[1],
            ),
        )

    return default


def _get_position(entity):
    """Extract an entity position from common Bonk state formats."""

    if entity is None:
        return 0.0, 0.0

    if isinstance(entity, (list, tuple)):
        return _vector(entity)

    if not isinstance(entity, dict):
        return 0.0, 0.0

    # Direct coordinates.
    if "x" in entity or "y" in entity:
        return (
            _safe_float(entity.get("x")),
            _safe_float(entity.get("y")),
        )

    # Nested position representations.
    position = _first(
        entity,
        "p",
        "pos",
        "position",
    )

    return _vector(position)


def _get_velocity(entity):
    """Extract an entity velocity from common Bonk state formats."""

    if entity is None:
        return 0.0, 0.0

    if not isinstance(entity, dict):
        return 0.0, 0.0

    # Direct velocity coordinates.
    if any(
        key in entity
        for key in ("vx", "vy", "xv", "yv", "velX", "velY")
    ):
        return (
            _safe_float(
                _first(entity, "vx", "xv", "velX", default=0.0)
            ),
            _safe_float(
                _first(entity, "vy", "yv", "velY", default=0.0)
            ),
        )

    # Nested velocity representations.
    velocity = _first(
        entity,
        "v",
        "vel",
        "velocity",
        "lv",
    )

    return _vector(velocity)


def _normalize_entity(entity, ppm: float = 1.0):
    """
    Normalize an entity into the ScriptedChaser state representation.

    Positions and velocities are converted from raw map coordinates
    into Box2D world units using PPM.

    Missing entities receive zero coordinates and _available=False.
    """

    if entity is None:
        return {
            "x": 0.0,
            "y": 0.0,
            "vx": 0.0,
            "vy": 0.0,
            "_available": False,
        }

    x, y = _get_position(entity)
    vx, vy = _get_velocity(entity)

    scale = ppm if ppm > 0 else DEFAULT_PPM

    return {
        "x": x / scale,
        "y": y / scale,
        "vx": vx / scale,
        "vy": vy / scale,
        "_available": True,
    }


def _get_slot_disc(discs, slot: int):
    """
    Safely retrieve a player's disc by slot.

    Supports:
        - List-based discs.
        - Tuple-based discs.
        - Integer-keyed dictionaries.
        - String-keyed dictionaries.
        - Nested dictionaries containing a discs/items collection.
    """

    if discs is None:
        return None

    if isinstance(slot, bool) or not isinstance(slot, int):
        return None

    if isinstance(discs, dict):

        # Nested collection.
        nested = _first(
            discs,
            "discs",
            "items",
            "players",
        )

        if nested is not None:
            return _get_slot_disc(nested, slot)

        # Integer or string index.
        return discs.get(slot, discs.get(str(slot)))

    if isinstance(discs, (list, tuple)):

        if 0 <= slot < len(discs):
            return discs[slot]

    return None


def _find_deathball_body(raw_state):
    """
    Locate the DeathBall body in raw_state.physics.bodies.

    Official WDB map representation:
        body["s"]["n"] == "DeathBall"
        body["p"]  = position
        body["lv"] = linear velocity
        body["av"] = angular velocity
    """

    if not isinstance(raw_state, dict):
        return None

    physics = raw_state.get("physics")

    if not isinstance(physics, dict):
        return None

    bodies = physics.get("bodies")

    if isinstance(bodies, dict):
        body_values = bodies.values()

    elif isinstance(bodies, (list, tuple)):
        body_values = bodies

    else:
        body_values = []

    for body in body_values:

        if not isinstance(body, dict):
            continue

        body_state = body.get("s")

        if not isinstance(body_state, dict):
            body_state = {}

        name = str(
            _first(
                body_state,
                "n",
                "name",
                default=_first(
                    body,
                    "n",
                    "name",
                    default="",
                ),
            )
        )

        if "deathball" in name.lower():
            return body

    return None


def _get_map_configuration(raw_state, map_bounds=None):
    """
    Resolve map center and radius.

    Accepts:
        - Explicit map_center and map_radius.
        - map_center_world_units and map_radius_world_units
          from map_parser.parse_map().
        - arena_bounds dictionaries.
        - Default verified WDB geometry.

    When using map_parser output, normalized world-unit fields
    take precedence over source-coordinate fields.
    """

    if not isinstance(map_bounds, dict):
        map_bounds = {}

    # Also accept map configuration embedded in the raw state.
    embedded = (
        raw_state.get("map_bounds")
        if isinstance(raw_state, dict)
        else None
    )

    if isinstance(embedded, dict):
        configuration = dict(embedded)
        configuration.update(map_bounds)
        map_bounds = configuration

    ppm = _safe_float(
        _first(
            map_bounds,
            "pixels_per_meter",
            "ppm",
            default=DEFAULT_PPM,
        ),
        DEFAULT_PPM,
    )

    if ppm <= 0:
        ppm = DEFAULT_PPM

    # Prefer explicit normalized values from map_parser.
    normalized_center = map_bounds.get(
        "map_center_world_units"
    )

    normalized_radius = map_bounds.get(
        "map_radius_world_units"
    )

    if normalized_center is not None:
        center = _vector(normalized_center)

    else:
        center_value = map_bounds.get("map_center")

        if center_value is not None:
            center = _vector(center_value)

        elif (
            "map_center_x" in map_bounds
            or "map_center_y" in map_bounds
        ):
            center = (
                _safe_float(map_bounds.get("map_center_x")),
                _safe_float(map_bounds.get("map_center_y")),
            )

        else:
            center = DEFAULT_MAP_CENTER

    radius_value = (
        normalized_radius
        if normalized_radius is not None
        else map_bounds.get("map_radius")
    )

    if radius_value is not None:
        radius = _safe_float(radius_value)

    else:
        # Derive the circular bounding radius from arena_bounds.
        bounds = map_bounds.get("arena_bounds")

        if isinstance(bounds, dict):

            min_x = _safe_float(bounds.get("min_x"))
            min_y = _safe_float(bounds.get("min_y"))
            max_x = _safe_float(bounds.get("max_x"))
            max_y = _safe_float(bounds.get("max_y"))

            source_center = (
                (min_x + max_x) / 2.0,
                (min_y + max_y) / 2.0,
            )

            # Arena bounds from map_parser are source coordinates.
            center = (
                source_center[0] / ppm,
                source_center[1] / ppm,
            )

            radius = hypot(
                (max_x - min_x) / 2.0,
                (max_y - min_y) / 2.0,
            ) / ppm

        else:
            radius = DEFAULT_MAP_RADIUS

    if not isfinite(radius) or radius <= 0:
        radius = DEFAULT_MAP_RADIUS
        center = DEFAULT_MAP_CENTER

    return center, radius


# ============================================================
# Public raw-state adapter
# ============================================================

def state_to_chaser_dict(
    raw_state,
    ego_slot: int,
    opp_slot: int,
    map_bounds: dict | None = None,
) -> dict:
    """
    Translate a raw Bonk engine/replay state into ScriptedChaser input.

    Parameters:
        raw_state:
            Raw engine or replay state containing:
                discs
                physics.bodies

        ego_slot:
            Slot/index belonging to our training agent.

        opp_slot:
            Slot/index belonging to the scripted opponent.

        map_bounds:
            Optional map configuration or map_parser summary.

    Returns:
        {
            "p1": {"x", "y", "vx", "vy"},
            "p2": {"x", "y", "vx", "vy"},
            "ball": {"x", "y", "vx", "vy"} | None,
            "map_center": (cx, cy),
            "map_radius": radius,
            "map_center_x": cx,
            "map_center_y": cy,
        }

    Missing discs are represented by zero-valued entities with
    _available=False.

    Missing DeathBall bodies produce ball=None.

    Raw position and velocity coordinates are converted from map
    units to Box2D meters using physics.ppm (default 12).
    """

    if not isinstance(raw_state, dict):
        raw_state = {}

    physics = raw_state.get("physics")

    if not isinstance(physics, dict):
        physics = {}

    ppm = _safe_float(
        _first(
            physics,
            "ppm",
            default=_first(
                raw_state,
                "ppm",
                default=DEFAULT_PPM,
            ),
        ),
        DEFAULT_PPM,
    )

    if ppm <= 0:
        ppm = DEFAULT_PPM

    # Explicitly allow inputs already expressed in Box2D meters.
    units = str(
        _first(
            raw_state,
            "coordinate_units",
            "units",
            default="",
        )
    ).lower()

    if units in ("m", "meter", "meters", "box2d"):
        ppm = 1.0

    discs = raw_state.get("discs")

    # --------------------------------------------------------
    # Player entities
    # --------------------------------------------------------

    ego_disc = _get_slot_disc(discs, ego_slot)
    opp_disc = _get_slot_disc(discs, opp_slot)

    p1 = _normalize_entity(ego_disc, ppm)
    p2 = _normalize_entity(opp_disc, ppm)

    # --------------------------------------------------------
    # DeathBall entity
    # --------------------------------------------------------

    deathball_body = _find_deathball_body(raw_state)

    if deathball_body is not None:

        ball = _normalize_entity(
            deathball_body,
            ppm,
        )

        # Body velocity may use lv even if direct fields are absent.
        ball["angular_velocity"] = _safe_float(
            deathball_body.get("av")
        )

    else:

        # Optional direct ball representation.
        raw_ball = _first(
            raw_state,
            "ball",
            "deathBall",
            "deathball",
        )

        ball = (
            _normalize_entity(raw_ball, ppm)
            if raw_ball is not None
            else None
        )

    # --------------------------------------------------------
    # Map configuration
    # --------------------------------------------------------

    map_center, map_radius = _get_map_configuration(
        raw_state,
        map_bounds,
    )

    return {
        "p1": p1,
        "p2": p2,
        "ball": ball,

        "map_center": map_center,
        "map_radius": map_radius,

        # Explicit aliases for compatibility with older consumers.
        "map_center_x": map_center[0],
        "map_center_y": map_center[1],
    }


# ============================================================
# Scripted Chaser
# ============================================================

class ScriptedChaser:
    """
    Safety-filtered opponent that avoids hazards before pursuing P1.

    Priority:
        1. Stay inside the playable arena.
        2. Retreat from the DeathBall.
        3. Pursue Player 1.
        4. Activate attacks only when safe.

    Action representation:
        [move_dir, jump_dir, heavy, grapple]

    Movement:
        move_dir:
            0 = LEFT
            1 = NEUTRAL
            2 = RIGHT

        jump_dir:
            0 = DOWN
            1 = NEUTRAL
            2 = UP

        heavy:
            0 = OFF
            1 = ON

        grapple:
            0 = OFF
            1 = ON
    """

    DEFAULT_MAP_RADIUS = DEFAULT_MAP_RADIUS
    DEFAULT_MAP_CENTER = DEFAULT_MAP_CENTER

    EDGE_CENTER_LIMIT = (
        DEFAULT_MAP_RADIUS * EDGE_CENTER_LIMIT_RATIO
    )

    EDGE_MARGIN = (
        DEFAULT_MAP_RADIUS * EDGE_MARGIN_RATIO
    )

    BALL_DANGER_RADIUS = 2.5

    GRAPPLE_RANGE = 5.0
    HEAVY_RANGE = 3.0

    HORIZONTAL_DEADZONE = 0.25
    VERTICAL_DEADZONE = 0.5

    # --------------------------------------------------------
    # Initialization
    # --------------------------------------------------------

    def __init__(
        self,
        map_radius: float | None = None,
        map_center: tuple[float, float] | None = None,
    ):
        """
        Initialize the chaser.

        Optional map configuration allows a custom arena to be used
        without changing any global constants.
        """

        self.map_radius = self._valid_radius(
            map_radius,
            self.DEFAULT_MAP_RADIUS,
        )

        self.map_center = (
            map_center
            if map_center is not None
            else self.DEFAULT_MAP_CENTER
        )

    @staticmethod
    def _valid_radius(value, default):
        value = _safe_float(value, default)

        if value <= 0:
            return default

        return value

    # --------------------------------------------------------
    # Dynamic safety calibration
    # --------------------------------------------------------

    def _get_safety_thresholds(self, map_radius: float):
        """
        Scale safety thresholds proportionally to map_radius.

        Verified WDB baseline:
            map_radius = 68.7207
            edge threshold = 90% of map_radius
            ball danger radius = 2.5

        Smaller and larger maps retain the same proportions.
        """

        radius = self._valid_radius(
            map_radius,
            self.DEFAULT_MAP_RADIUS,
        )

        scale = radius / self.DEFAULT_MAP_RADIUS

        edge_center_limit = (
            self.EDGE_CENTER_LIMIT * scale
        )

        edge_margin = (
            self.EDGE_MARGIN * scale
        )

        ball_danger_radius = (
            self.BALL_DANGER_RADIUS * scale
        )

        return (
            edge_center_limit,
            edge_margin,
            ball_danger_radius,
        )

    # --------------------------------------------------------
    # Direction converter
    # --------------------------------------------------------

    def _get_directions(
        self,
        dx: float,
        dy: float,
    ) -> tuple[int, int]:
        """
        Convert a desired movement vector into canonical directions.

        IMPORTANT:
            Bonk coordinate system has +y DOWN and -y UP.

            Therefore:
                dy < 0 -> target is ABOVE -> jump UP (2)
                dy > 0 -> target is BELOW -> jump DOWN (0)
        """

        # Horizontal movement.
        if dx < -self.HORIZONTAL_DEADZONE:
            move_dir = 0

        elif dx > self.HORIZONTAL_DEADZONE:
            move_dir = 2

        else:
            move_dir = 1

        # Vertical movement.
        if dy < -self.VERTICAL_DEADZONE:
            jump_dir = 2  # UP

        elif dy > self.VERTICAL_DEADZONE:
            jump_dir = 0  # DOWN

        else:
            jump_dir = 1

        return move_dir, jump_dir

    # --------------------------------------------------------
    # Main action policy
    # --------------------------------------------------------

    def get_action(self, state_dict) -> list[int]:
        """
        Compute the safety-filtered opponent action.

        Expected state_dict:
            {
                "p1": {"x", "y", "vx", "vy"},
                "p2": {"x", "y", "vx", "vy"},
                "ball": {"x", "y", "vx", "vy"} | None,
                "map_center": (cx, cy),
                "map_radius": radius,
            }

        Safety behavior:
            1. Retreat toward center if near map boundary.
            2. Retreat from DeathBall inside its danger radius.
            3. Pursue P1 if the environment is safe.

        Missing p2:
            Return neutral action.

        Missing p1:
            Continue safety checks, then stay neutral.

        Missing ball:
            Skip ball avoidance.
        """

        if not isinstance(state_dict, dict):
            return [1, 1, 0, 0]

        p1 = state_dict.get("p1")
        p2 = state_dict.get("p2")
        ball = state_dict.get("ball")

        # ----------------------------------------------------
        # Validate P2
        # ----------------------------------------------------

        if not isinstance(p2, dict):
            return [1, 1, 0, 0]

        if p2.get("_available", True) is False:
            return [1, 1, 0, 0]

        p2_x = _safe_float(p2.get("x"))
        p2_y = _safe_float(p2.get("y"))

        # ----------------------------------------------------
        # Resolve map geometry
        # ----------------------------------------------------

        map_center = state_dict.get(
            "map_center",
            self.map_center,
        )

        if map_center is None:
            map_center = self.map_center

        center_x, center_y = _vector(
            map_center,
            self.map_center,
        )

        # Legacy aliases take precedence when explicitly present.
        center_x = _safe_float(
            state_dict.get("map_center_x", center_x),
            center_x,
        )

        center_y = _safe_float(
            state_dict.get("map_center_y", center_y),
            center_y,
        )

        map_radius = self._valid_radius(
            state_dict.get("map_radius", self.map_radius),
            self.DEFAULT_MAP_RADIUS,
        )

        (
            edge_center_limit,
            edge_margin,
            ball_danger_radius,
        ) = self._get_safety_thresholds(map_radius)

        # ----------------------------------------------------
        # 1. Map-edge safety filter
        # ----------------------------------------------------

        center_dx = center_x - p2_x
        center_dy = center_y - p2_y

        center_distance = hypot(
            center_dx,
            center_dy,
        )

        distance_to_edge = (
            map_radius - center_distance
        )

        near_edge = (
            center_distance >= edge_center_limit
            or distance_to_edge <= edge_margin
        )

        if near_edge:

            move_dir, jump_dir = self._get_directions(
                center_dx,
                center_dy,
            )

            # Disable attacks while executing a safety override.
            return [
                move_dir,
                jump_dir,
                0,
                0,
            ]

        # ----------------------------------------------------
        # 2. DeathBall safety filter
        # ----------------------------------------------------

        if isinstance(ball, dict) and ball.get("_available", True):

            ball_x = _safe_float(ball.get("x"))
            ball_y = _safe_float(ball.get("y"))

            # Vector AWAY from the ball.
            ball_dx = p2_x - ball_x
            ball_dy = p2_y - ball_y

            ball_distance = hypot(
                ball_dx,
                ball_dy,
            )

            if ball_distance < ball_danger_radius:

                # Overlapping positions need a deterministic fallback.
                if ball_distance == 0.0:

                    # Move opposite the ball's current velocity.
                    ball_dx = -_safe_float(
                        ball.get("vx", 0.0)
                    )

                    ball_dy = -_safe_float(
                        ball.get("vy", 0.0)
                    )

                    # If stationary, retreat away from map center.
                    if ball_dx == 0.0 and ball_dy == 0.0:

                        ball_dx = p2_x - center_x
                        ball_dy = p2_y - center_y

                    # Final deterministic fallback.
                    if ball_dx == 0.0 and ball_dy == 0.0:
                        ball_dx = -1.0

                move_dir, jump_dir = self._get_directions(
                    ball_dx,
                    ball_dy,
                )

                # No grapple or heavy attack while retreating.
                return [
                    move_dir,
                    jump_dir,
                    0,
                    0,
                ]

        # ----------------------------------------------------
        # 3. Safe state: pursue Player 1
        # ----------------------------------------------------

        if not isinstance(p1, dict):
            return [1, 1, 0, 0]

        if p1.get("_available", True) is False:
            return [1, 1, 0, 0]

        p1_x = _safe_float(p1.get("x"))
        p1_y = _safe_float(p1.get("y"))

        p1_dx = p1_x - p2_x
        p1_dy = p1_y - p2_y

        p1_distance = hypot(
            p1_dx,
            p1_dy,
        )

        move_dir, jump_dir = self._get_directions(
            p1_dx,
            p1_dy,
        )

        # ----------------------------------------------------
        # 4. Attack controls
        # ----------------------------------------------------

        heavy = int(
            p1_distance <= self.HEAVY_RANGE
        )

        # Grapple only when:
        #   - The chaser is pursuing P1.
        #   - Its distance to P1 is less than 5 units.
        #   - Neither safety override is active.
        is_moving_toward_p1 = (
            move_dir != 1 or jump_dir != 1
        )

        grapple = int(
            is_moving_toward_p1
            and p1_distance < self.GRAPPLE_RANGE
        )

        return [
            move_dir,
            jump_dir,
            heavy,
            grapple,
        ]

    # --------------------------------------------------------
    # Canonical engine action mask
    # --------------------------------------------------------

    def get_action_mask(self, state_dict) -> int:
        """
        Return the canonical vocab.v2 6-bit engine mask.

        Uses wdb.action_codec.tuple_to_mask when available.

        Example:
            [2, 2, 1, 1] -> 38

        This allows bridge_worker.mjs and node_env.py to consume
        opponent actions directly without translating tuples again.
        """

        action_tuple = self.get_action(state_dict)

        if tuple_to_mask is not None:
            return tuple_to_mask(action_tuple)

        return _fallback_tuple_to_mask(action_tuple)

    # --------------------------------------------------------
    # Raw-state convenience interface
    # --------------------------------------------------------

    def act_from_raw_state(
        self,
        raw_state,
        ego_slot: int,
        opp_slot: int,
        map_bounds: dict | None = None,
    ) -> int:
        """
        Convert a raw engine/replay state into an action mask.

        This is the direct interface for external engine bridges.

        Example:
            action_mask = chaser.act_from_raw_state(
                raw_state,
                ego_slot=0,
                opp_slot=1,
                map_bounds=map_summary,
            )
        """

        state_dict = state_to_chaser_dict(
            raw_state=raw_state,
            ego_slot=ego_slot,
            opp_slot=opp_slot,
            map_bounds=map_bounds,
        )

        return self.get_action_mask(state_dict)