"""Fixed-step bridge to the esminiLib 3.12.1 C ABI."""

import ctypes as C
from threading import Lock

from .scene import file_sha256


ESMINI_RELEASE = "v3.12.1"
_ESMINI_LINUX_SHA256 = "a0eaf13045a6f0f5b5ff30d516f7f15394d25cd0404d78f9d2d90bbaa4d99119"
_EXTERNAL_CONTROLLER = 1
# SE_PositionMode in v3.12.1: Z relative to road, absolute heading/pitch/roll.
_HOST_ATTITUDE = 7 | (3 << 4) | (3 << 8) | (3 << 12)
_SESSION = Lock()
_Int = C.c_int
_RoadId = C.c_uint32
_Double = C.c_double
_Condition = C.CFUNCTYPE(None, C.c_char_p, _Double)
_Storyboard = C.CFUNCTYPE(None, C.c_char_p, _Int, _Int, C.c_char_p)


class ObjectState(C.Structure):
    # Match SE_ScenarioObjectState in the pinned release header.
    _fields_ = [
        ("id", _Int), ("model_id", _Int), ("controller", _Int), ("timestamp", _Double),
        ("x", _Double), ("y", _Double), ("z", _Double), ("yaw", _Double), ("pitch", _Double), ("roll", _Double),
        ("road_id", _RoadId), ("junction_id", _RoadId), ("t", _Double), ("lane_id", _Int),
        ("lane_offset", _Double), ("s", _Double), ("speed", _Double),
        ("center_x", _Double), ("center_y", _Double), ("center_z", _Double),
        ("width", _Double), ("length", _Double), ("height", _Double),
        ("object_type", _Int), ("category", _Int), ("wheel_angle", _Double), ("wheel_rotation", _Double),
        ("visibility_mask", _Int),
    ]


class RoadInfo(C.Structure):
    _fields_ = [
        ("x", _Double), ("y", _Double), ("z", _Double),
        ("local_x", _Double), ("local_y", _Double), ("local_z", _Double),
        ("angle", _Double), ("heading", _Double), ("pitch", _Double), ("roll", _Double),
        ("trail_heading", _Double), ("curvature", _Double), ("speed_limit", _Double),
        ("road_id", _RoadId), ("junction_id", _RoadId), ("lane_id", _Int), ("lane_offset", _Double),
        ("s", _Double), ("t", _Double), ("road_type", _Int), ("road_rule", _Int), ("lane_type", _Int),
        ("trail_wheel_angle", _Double),
    ]


class EsminiRuntime:
    """One process-wide scene. The caller chooses and owns the simulation clock."""

    def __init__(self, library, scenario, *, seed=1):
        library = library.resolve(strict=True)
        # Calling a different ABI can write past a ctypes structure.
        if file_sha256(library) != _ESMINI_LINUX_SHA256:
            raise ValueError(f"expected the official {ESMINI_RELEASE} Linux demo libesminiLib.so")
        self.library = C.CDLL(str(library))
        definitions = {
            "SE_Init": (_Int, (C.c_char_p, _Int, _Int, _Int, _Int)),
            "SE_Close": (None, ()),
            "SE_SetSeed": (None, (C.c_uint,)),
            "SE_LogToConsole": (None, (C.c_bool,)),
            "SE_SetLogFilePath": (None, (C.c_char_p,)),
            "SE_GetIdByName": (_Int, (C.c_char_p,)),
            "SE_GetObjectState": (_Int, (_Int, C.POINTER(ObjectState))),
            "SE_GetRoadInfoAtDistance": (_Int, (_Int, _Double, C.POINTER(RoadInfo), _Int, C.c_bool)),
            "SE_GetSimulationTime": (_Double, ()),
            "SE_GetQuitFlag": (_Int, ()),
            "SE_StepDT": (_Int, (_Double,)),
            "SE_ReportObjectPosXYH": (_Int, (_Int, _Double, _Double, _Double)),
            "SE_ReportObjectPosMode": (_Int, (_Int, _Double, _Double, _Double, _Double, _Double, _Double, _Int)),
            "SE_ReportObjectSpeed": (_Int, (_Int, _Double)),
            "SE_RegisterConditionCallback": (None, (_Condition,)),
            "SE_RegisterStoryBoardElementStateChangeCallback": (None, (_Storyboard,)),
        }
        for name, (result, arguments) in definitions.items():
            function = getattr(self.library, name)
            function.restype, function.argtypes = result, arguments
        self.conditions, self.storyboard = [], []
        self._condition_cb = _Condition(lambda name, time: self.conditions.append((name.decode(), time)))
        self._storyboard_cb = _Storyboard(self._record_storyboard)
        scenario_path = str(scenario.resolve(strict=True)).encode()
        if not _SESSION.acquire(blocking=False):
            raise RuntimeError("esminiLib allows one open scenario per process")
        self._open = True
        try:
            self.library.SE_LogToConsole(False)
            self.library.SE_SetLogFilePath(b"")
            self.library.SE_SetSeed(seed)
            self._check(self.library.SE_Init(scenario_path, 0, 0, 0, 0), "load scenario")
            self.library.SE_RegisterConditionCallback(self._condition_cb)
            self.library.SE_RegisterStoryBoardElementStateChangeCallback(self._storyboard_cb)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _check(result, action):
        if result != 0:
            raise RuntimeError(f"esmini could not {action} (code {result})")

    def _require_open(self):
        if not self._open:
            raise RuntimeError("esmini scenario is closed")

    def _record_storyboard(self, name, element, state, path):
        self.storyboard.append((self.time, name.decode(), element, state, path.decode()))

    @property
    def time(self):
        self._require_open()
        return self.library.SE_GetSimulationTime()

    @property
    def finished(self):
        self._require_open()
        return self.library.SE_GetQuitFlag() == 1

    def object_id(self, name):
        self._require_open()
        value = self.library.SE_GetIdByName(name.encode())
        if value < 0:
            raise ValueError(f"scenario has no actor {name}")
        return value

    def state(self, actor_id):
        self._require_open()
        state = ObjectState()
        self._check(self.library.SE_GetObjectState(actor_id, C.byref(state)), "read actor state")
        return state

    def lane_ahead(self, actor_id, distance_m):
        """Read the centre of the actor's current lane using the loaded OpenDRIVE road."""
        self._require_open()
        info = RoadInfo()
        self._check(self.library.SE_GetRoadInfoAtDistance(actor_id, distance_m, C.byref(info), 0, True),
                    "sample the current lane")
        return info

    def report_external_ego(self, actor_id, rear_x, rear_y, yaw, speed_mps, *, pitch_roll=None):
        """Publish the host's rear-axle XY/yaw and speed. OpenDRIVE supplies road Z."""
        if self.state(actor_id).controller != _EXTERNAL_CONTROLLER:
            raise ValueError("only an actor owned by ExternalController may receive a host state")
        if pitch_roll is None:
            result = self.library.SE_ReportObjectPosXYH(actor_id, rear_x, rear_y, yaw)
        else:
            # Mixing world yaw with road-aligned pitch/roll can rotate the
            # reported heading on banked roads. Keep the host attitude intact.
            pitch, roll = pitch_roll
            result = self.library.SE_ReportObjectPosMode(actor_id, rear_x, rear_y, 0., yaw,
                                                         pitch, roll, _HOST_ATTITUDE)
        self._check(result, "publish external ego pose")
        self._check(self.library.SE_ReportObjectSpeed(actor_id, speed_mps), "publish external ego speed")

    def step(self, delta_s):
        if not self._open or self.finished:
            raise RuntimeError("esmini scenario is closed or complete")
        self._check(self.library.SE_StepDT(delta_s), "advance simulation")

    def close(self):
        if self._open:
            try:
                self.library.SE_Close()
            finally:
                self._open = False
                _SESSION.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
