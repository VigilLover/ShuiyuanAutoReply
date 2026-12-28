"""Read packaged stickers directly from the wheel, outside the editable install."""

import sys
from importlib.resources import files
from pathlib import Path
from zipfile import ZipFile

from PIL import Image


def check_wheel(wheel: Path) -> None:
    prefix = "shuiyuan_auto_reply/assets/annual_emojis/"
    with ZipFile(wheel) as archive:
        names = [n[len(prefix) :] for n in archive.namelist() if n.startswith(prefix)]
    assert len(names) == len(set(names)) == 20
    sys.path.insert(0, str(wheel))
    import shuiyuan_auto_reply

    assert str(shuiyuan_auto_reply.__file__).startswith(str(wheel))
    directory = files("shuiyuan_auto_reply").joinpath("assets", "annual_emojis")
    for name in names:
        assert "/" not in name and not name.startswith(".") and name.endswith(".png")
        with directory.joinpath(name).open("rb") as f, Image.open(f) as image:
            assert (
                image.format == "PNG"
                and image.mode == "RGBA"
                and max(image.size) <= 512
            )
            assert image.getchannel("A").getextrema() == (0, 255)
            assert image.getbbox() == (0, 0, *image.size)
    print("All 20 packaged annual recap stickers passed")


if __name__ == "__main__":
    check_wheel(Path(sys.argv[1]).resolve())
