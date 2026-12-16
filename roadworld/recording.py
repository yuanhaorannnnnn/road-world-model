"""Write captured camera JPEGs and timing metadata outside the web root."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import TemporaryFile
from threading import Event, Lock, Thread
from uuid import uuid4
from zipfile import ZipFile

from .protocol import simulation_header


LOG = logging.getLogger(__name__)
MAX_PENDING_FRAMES = 32


class CameraRecording:
    def __init__(self, root, *, session_id, run_id, scenario, view, start_time_s, road_id,
                 world_version=None, camera=None):
        self.ident = uuid4().hex
        self.path = Path(root).resolve() / self.ident
        self.path.mkdir(parents=True)
        self.data = {
            "schema": "roadworld.camera-recording.v1",
            "id": self.ident, **simulation_header(session_id, run_id),
            "scenario": scenario, "view": view, "road_id": road_id,
            "world_version": world_version,
            "renderer": {k: camera[k] for k in (
                "provider", "width", "height", "appearance_sha256", "checkpoint_sha256", "asset_sha256",
                "scenery_sha256"
            ) if camera and k in camera},
            "started_at": datetime.now(timezone.utc).isoformat(),
            "start_time_s": start_time_s, "frame_count": 0, "status": "recording",
        }
        (self.path / "frames.jsonl").touch()
        self._write_manifest(self.data)
        self._lock = Lock()
        self._pending = Queue(maxsize=MAX_PENDING_FRAMES)
        self._closing = Event()
        self._writer = Thread(target=self._write_frames, name=f"camera-recording-{self.ident[:8]}", daemon=True)
        self._writer.start()

    def _write_manifest(self, data):
        temporary = self.path / "manifest.tmp"
        temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path / "manifest.json")

    @property
    def active(self):
        with self._lock:
            return self.data["status"] == "recording"

    @property
    def view(self):
        return self.data["view"]

    def append(self, stamp, jpeg):
        with self._lock:
            if self.data["status"] != "recording":
                return
            try:
                self._pending.put_nowait((stamp, jpeg))
            except Full:
                self._request_finish_locked(stamp["sample_end_s"], "write_queue_full")

    def finish(self, end_time_s, reason):
        with self._lock:
            if self.data["status"] == "recording":
                self._request_finish_locked(end_time_s, reason)

    def _request_finish_locked(self, end_time_s, reason):
        self.data.update(status="saving", end_time_s=end_time_s, reason=reason)
        self._closing.set()

    def wait(self):
        self._writer.join()

    def _write_frame(self, stamp, jpeg):
        name = f"{stamp['sequence']:08d}.jpg"
        entry = {key: value for key, value in stamp.items() if key != "url"}
        entry["file"] = name
        line = json.dumps(entry, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        temporary = self.path / "frame.tmp"
        temporary.write_bytes(jpeg)
        temporary.replace(self.path / name)
        with (self.path / "frames.jsonl").open("a", encoding="utf-8") as index:
            index.write(line)

    def _write_frames(self):
        try:
            while not (self._closing.is_set() and self._pending.empty()):
                try:
                    stamp, jpeg = self._pending.get(timeout=.1)
                except Empty:
                    continue
                self._write_frame(stamp, jpeg)
                with self._lock:
                    self.data["frame_count"] += 1
            with self._lock:
                result = {**self.data, "status": "failed" if self.data["reason"] == "write_queue_full" else "saved"}
        except (OSError, ValueError):
            LOG.exception("Could not write camera recording frame")
            with self._lock:
                self._request_finish_locked(stamp["sample_end_s"], "frame_write_failed")
                result = {**self.data, "status": "failed"}
            while not self._pending.empty():
                self._pending.get_nowait()

        try:
            self._write_manifest(result)
        except OSError:
            LOG.exception("Could not finalize camera recording")
            result.update(status="failed", reason="manifest_write_failed")
        with self._lock:
            self.data.update(result)

    def snapshot(self):
        with self._lock:
            info = {**self.data, "directory": str(self.path)}
        if info["status"] == "saved":
            info["download_url"] = f"/api/recordings/{self.ident}/download"
        return info


def recording_zip(directory):
    """Return a temporary archive of the finalized recording."""
    archive = TemporaryFile()
    try:
        with ZipFile(archive, "w") as output:
            for name in ("manifest.json", "frames.jsonl"):
                output.write(directory / name, name)
            with (directory / "frames.jsonl").open(encoding="utf-8") as index:
                for line in index:
                    name = f"{int(json.loads(line)['sequence']):08d}.jpg"
                    output.write(directory / name, name)
        size = archive.tell()
        archive.seek(0)
        return archive, size
    except BaseException:
        archive.close()
        raise
