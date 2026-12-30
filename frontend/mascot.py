"""Animated mascots. Each one is a few stacked images (body, waving hand, closed eyes) moved by style.css."""
import base64
from functools import lru_cache
from pathlib import Path

FOLDER = Path(__file__).parent / "maskot"

# name -> (width / height, pivot of the waving hand in %, description)
MASCOTS = {
    "bidan_berhijab": (0.4637, None, "Bidan berhijab membawa buku"),
    "bidan_tanpa_hijab": (0.404, None, "Bidan membawa buku"),
    "ibu_berhijab": (0.4632, None, "Ibu hamil berhijab"),
    "ibu_tanpa_hijab": (0.4515, None, "Ibu hamil"),
    "kader_berhijab": (0.652, (11.9, 49.1), "Kader berhijab melambaikan tangan"),
    "kader_tanpa_hijab": (0.5481, (26.9, 56.0), "Kader melambaikan tangan"),
}


@lru_cache(maxsize=None)
def data_uri(file_name: str) -> str | None:
    path = FOLDER / file_name
    if not path.exists():
        return None
    return "data:image/webp;base64," + base64.b64encode(path.read_bytes()).decode()


def mascot(name: str, order: int = 0) -> str:
    """HTML of one mascot. `order` shifts its timing so that a group does not move in step."""
    ratio, pivot, description = MASCOTS[name]
    layers = ""
    if pivot:
        layers += (
            f'<img class="hand" alt="" src="{data_uri(f"{name}_tangan.webp")}" '
            f'style="transform-origin:{pivot[0]}% {pivot[1]}%">'
        )
    layers += f'<img alt="{description}" src="{data_uri(f"{name}.webp")}">'
    if closed_eyes := data_uri(f"{name}_kedip.webp"):
        layers += f'<img class="blink" alt="" src="{closed_eyes}">'
    return f'<div class="mascot m{order % 4}" style="aspect-ratio:{ratio}"><div class="body">{layers}</div></div>'


def mascots(*names: str) -> str:
    return f'<div class="mascots">{"".join(mascot(name, i) for i, name in enumerate(names))}</div>'
