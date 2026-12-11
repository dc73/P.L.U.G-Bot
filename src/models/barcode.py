"""EAN-13 bottle labels for the demo pill vials: rendering and decoding."""

import cv2
import numpy as np

L_CODES = (
    "0001101", "0011001", "0010011", "0111101", "0100011",
    "0110001", "0101111", "0111011", "0110111", "0001011",
)  # fmt: skip
PARITY = (
    "LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG",
    "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL",
)  # fmt: skip
QUIET = 11
COLORS = {
    "red": (40, 40, 205),
    "blue": (190, 95, 25),
    "purple": (150, 45, 135),
    "green": (55, 150, 35),
}


def check_digit(digits: str) -> int:
    """Return the EAN-13 check digit for the first twelve digits."""
    total = sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate(digits[:12]))
    return (10 - total % 10) % 10


def _ean(body: str) -> str:
    return body + str(check_digit(body))


PILLS = {
    letter: {
        "ean13": _ean(f"20000000000{index}"),
        "label": f"demo-pill-{letter.lower()}",
        "name": name,
        "dose": dose,
        "color": color,
        "count": 6,
    }
    for index, (letter, name, dose, color) in enumerate(
        (
            ("A", "Demo Vitamin D3", "1000 IU", "red"),
            ("B", "Demo Metformin", "500 mg", "blue"),
            ("C", "Demo Magnesium", "250 mg", "purple"),
            ("D", "Demo Vitamin C", "500 mg", "green"),
        ),
        start=1,
    )
}
BY_CODE = {pill["ean13"]: letter for letter, pill in PILLS.items()}
assert all(
    len(c) == 13 and c.isdigit() and int(c[12]) == check_digit(c) for c in BY_CODE
)


def ean13_modules(code: str) -> list[int]:
    """Return the 95 bar (1) and space (0) modules of an EAN-13 code."""
    if len(code) != 13 or not code.isdigit():
        raise ValueError("EAN-13 code must have 13 digits")
    if int(code[12]) != check_digit(code):
        raise ValueError(f"Invalid EAN-13 check digit in {code}")
    bits = "101"
    for digit, parity in zip(code[1:7], PARITY[int(code[0])]):
        pattern = L_CODES[int(digit)]
        bits += pattern if parity == "L" else _invert(pattern)[::-1]
    bits += "01010"
    bits += "".join(_invert(L_CODES[int(d)]) for d in code[7:])
    bits += "101"
    return [int(b) for b in bits]


def _invert(pattern: str) -> str:
    return pattern.translate(str.maketrans("01", "10"))


def _text(image, text, origin, scale, color, thickness, center=False):
    font = cv2.FONT_HERSHEY_DUPLEX
    if center:
        (width, _), _ = cv2.getTextSize(text, font, scale, thickness)
        origin = (int(origin[0] - width / 2), int(origin[1]))
    cv2.putText(image, text, origin, font, scale, color, thickness, cv2.LINE_AA)


def render_label(letter: str, width_px: int = 1200, height_px: int = 720) -> np.ndarray:
    """Render a pharmacy-style BGR label with a crisp EAN-13 barcode."""
    pill = PILLS[letter]
    image = np.full((height_px, width_px, 3), 255, dtype=np.uint8)
    s = height_px / 720
    band = int(150 * s)
    image[:band] = COLORS[pill["color"]]
    white, ink = (255, 255, 255), (20, 20, 20)
    lines = (
        (letter, 30, 120, 4, white, 8),
        (pill["name"], 190, 95, 2, white, 4),
        (f"{pill['dose']}   {pill['count']} tablets", 40, 225, 1.8, ink, 3),
        (f"{pill['label']}  |  bottle {letter}", 40, 290, 1.1, ink, 2),
    )
    for text, x, y, size, color, weight in lines:
        origin = (int(x * s), int(y * s))
        _text(image, text, origin, size * s, color, max(1, int(weight * s)))

    modules = ean13_modules(pill["ean13"])
    px = width_px // (len(modules) + 2 * QUIET)
    if px < 1:
        raise ValueError("Label is too narrow for an EAN-13 barcode")
    left = (width_px - px * len(modules)) // 2
    top, bottom = int(330 * s), int(640 * s)
    guards = {0, 1, 2, 45, 46, 47, 48, 49, 92, 93, 94}
    for i, bar in enumerate(modules):
        if bar:
            end = bottom + (int(25 * s) if i in guards else 0)
            image[top:end, left + i * px : left + (i + 1) * px] = 0
    code, digit_y, scale = pill["ean13"], int(690 * s), 1.6 * s
    thick = max(1, int(3 * s))
    _text(image, code[0], (left - 5 * px, digit_y), scale, ink, thick, center=True)
    for group, start in ((code[1:7], 3), (code[7:], 50)):
        for j, digit in enumerate(group):
            x = left + (start + 7 * j + 3.5) * px
            _text(image, digit, (x, digit_y), scale, ink, thick, center=True)
    return image


def _detect(image: np.ndarray) -> tuple[list[tuple[str, np.ndarray]], int]:
    result = cv2.barcode.BarcodeDetector().detectAndDecodeMulti(image)
    infos, points = (), None
    for item in result[1:]:
        if isinstance(item, np.ndarray) and item.size and item.shape[-1] == 2:
            points = item
        elif isinstance(item, (list, tuple)) and item and isinstance(item[0], str):
            infos = item
    if points is None:
        return [], 0
    points = points.reshape(-1, 4, 2)
    decoded = [(c, p) for c, p in zip(infos, points) if c] if result[0] else []
    return decoded, len(points) - len(decoded)


def _variants(crop: np.ndarray):
    yield crop, 1.0
    # The first frame after an idle RTX camera resumes can blur adjacent bars.
    yield cv2.addWeighted(crop, 2, cv2.GaussianBlur(crop, (0, 0), 1.5), -1, 0), 1.0
    yield cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), 2.0
    yield cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(crop), 1.0
    for scale in (1.0, 0.5, 0.25):
        frame = crop
        if scale < 1:
            if min(crop.shape) * scale < 48:
                break
            frame = cv2.resize(
                crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
        for sigma in (1.0, 1.5, 2.5):
            yield cv2.GaussianBlur(frame, (0, 0), sigma), scale


def decode(image: np.ndarray, roi: tuple[float, ...] = (0, 0, 1, 1)) -> list[dict]:
    """Decode EAN-13 labels in a normalized region and name the known pills."""
    if image is None or image.size == 0:
        return []
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    x0, y0 = int(roi[0] * width), int(roi[1] * height)
    crop = gray[y0 : int(roi[3] * height), x0 : int(roi[2] * width)]
    if crop.size == 0:
        return []
    found = []
    for frame, scale in _variants(crop):
        decoded, pending = _detect(frame)
        found += [(c, p / scale) for c, p in decoded]
        if found and not pending:
            break

    results = {}
    for code, corners in found:
        if code in results:
            continue
        corners = corners + (x0, y0)
        letter = BY_CODE.get(code)
        pill = PILLS.get(letter, {})
        xs, ys = corners[:, 0], corners[:, 1]
        results[code] = {
            "code": code,
            "letter": letter,
            "label": pill.get("label"),
            "name": pill.get("name"),
            "dose": pill.get("dose"),
            "box": (
                max(0, int(xs.min())),
                max(0, int(ys.min())),
                min(width, int(np.ceil(xs.max()))),
                min(height, int(np.ceil(ys.max()))),
            ),
            "corners": [(float(x), float(y)) for x, y in corners],
        }
    return sorted(results.values(), key=lambda r: r["box"][0])
