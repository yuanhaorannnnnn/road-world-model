"""Write captured camera JPEGs and timing metadata outside the web root."""

from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryFile
from uuid import uuid4
from zipfile import ZipFile


class CameraRecording:
    def __init__(self, root, *, session_id, run_id, scenario, view, start_time_s, road_id):
        self.ident = uuid4().hex
        self.path = Path(root) / self.ident
        self.path.mkdir(parents=True)
        self.data = {
            "schema": "roadworld.camera-recording.v1",
            "id": self.ident, "session_id": session_id, "run_id": run_id,
            "scenario": scenario, "view": view, "road_id": road_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "start_time_s": start_time_s, "frame_count": 0, "status": "recording",
        }
        (self.path / "frames.jsonl").touch()
        self._manifest()

    def _manifest(self):
        temporary = self.path / "manifest.tmp"
        temporary.write_text(json.dumps(self.data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        temporary.replace(self.path / "manifest.json")

    @property
    def active(self):
        return self.data["status"] == "recording"

    def append(self, stamp, jpeg):
        name = f"{stamp['sequence']:08d}.jpg"
        entry = {key: value for key, value in stamp.items() if key != "url"}
        entry["file"] = name
        line = json.dumps(entry, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        temporary = self.path / "frame.tmp"
        temporary.write_bytes(jpeg)
        temporary.replace(self.path / name)
        with (self.path / "frames.jsonl").open("a") as index:
            index.write(line)
        self.data["frame_count"] += 1

    def finish(self, end_time_s, reason, *, failed=False):
        if not self.active:
            return
        self.data.update(status="failed" if failed else "saved", end_time_s=end_time_s, reason=reason)
        try:
            self._manifest()
        except OSError:
            self.data.update(status="failed", reason="manifest_write_failed")
            raise

    def snapshot(self):
        info = {**self.data, "directory": str(self.path.resolve())}
        if self.data["status"] == "saved":
            info["download_url"] = f"/api/recordings/{self.ident}/download"
        return info


def recording_zip(directory):
    """Return a temporary archive of the finalized recording."""
    archive = TemporaryFile()
    try:
        with ZipFile(archive, "w") as output:
            for name in ("manifest.json", "frames.jsonl"):
                output.write(directory / name, name)
            with (directory / "frames.jsonl").open() as index:
                for line in index:
                    name = f"{int(json.loads(line)['sequence']):08d}.jpg"
                    output.write(directory / name, name)
        size = archive.tell()
        archive.seek(0)
        return archive, size
    except BaseException:
        archive.close()
        raise
