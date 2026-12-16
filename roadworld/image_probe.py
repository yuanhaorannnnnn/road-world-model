"""Input-path stimulus for simulations. Image brightness drives a test signal."""

from io import BytesIO
from PIL import Image, ImageStat

from .protocol import VehicleControl


def controller():
    """Consume only the delivered JPEG. No perception or driving objective."""

    def step(observation):
        with Image.open(BytesIO(observation["camera"]["jpeg"]), formats=("JPEG",)) as image:
            brightness = ImageStat.Stat(image.convert("L")).mean[0] / 255.0
        return VehicleControl(throttle=0.28 + 0.32 * brightness)

    return step
