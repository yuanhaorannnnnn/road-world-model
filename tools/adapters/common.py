"""Local ModelHub transport. Only the signals-only observation enters step()."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
import math
from pathlib import Path

from PIL import Image


def rgb(packet, size):
    camera = packet["camera"]
    data = camera.get("jpeg")
    if data is None:
        data = base64.b64decode(camera["jpeg_base64"], validate=True)
    with Image.open(BytesIO(data), formats=["JPEG"]) as image:
        if max(image.size) > 4096:
            raise ValueError("oversized camera image")
        return image.convert("RGB").resize(size, Image.Resampling.BILINEAR)


def speed(packet):
    v = float(packet["vehicle"]["bus"]["speed_mps"])
    if not math.isfinite(v) or v < 0:
        raise ValueError("invalid speed")
    return v


def track(curvature, acceleration):
    """Bicycle steer, 2.8 m wheelbase. Linear pedals with 3/6 m/s² saturation."""
    if not math.isfinite(curvature) or not math.isfinite(acceleration):
        raise ValueError("nonfinite prediction")
    angle = math.atan(2.8 * curvature)
    return dict(
        steering_rad=max(-math.pi / 6, min(math.pi / 6, angle)),
        throttle=max(0.0, min(1.0, float(acceleration) / 3)),
        brake=max(0.0, min(1.0, -float(acceleration) / 6)),
    )


def handler(policy, version):
    class Step(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/step":
                return self.send_error(404)
            if (
                self.client_address[0] != "127.0.0.1"
                or self.headers.get("Origin")
                or self.headers.get("Host")
                not in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")
            ):
                return self.send_error(403)
            if self.headers.get_content_type() != "application/json":
                return self.send_error(415)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16 * 1024**2:
                    return self.send_error(413)
                body = json.loads(self.rfile.read(size))
                if set(body) != {"version", "observation"} or body["version"] != version:
                    return self.send_error(400)
                control = policy.step(
                    body["observation"], session_id=self.headers.get("X-Roadworld-Stream")
                )
                response = json.dumps(dict(version=version, control=control), allow_nan=False).encode()
            except (KeyError, TypeError, ValueError, OSError, AttributeError, OverflowError):
                return self.send_error(400)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    return Step


def serve(cls):
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"])
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    policy = cls(args.model_dir, device=args.device)
    with HTTPServer((args.host, args.port), handler(policy, args.version)) as server:
        server.serve_forever()
