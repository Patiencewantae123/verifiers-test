"""Draw the GroundCheck icons (a white check mark on a blue rounded square) and the store images.

    py scripts/make_icons.py

Needs Pillow. Writes extension/icons/{16,32,48,128}.png and store/promo/edge-logo-300.png. The 128 px icon
keeps 16 px of transparent padding on each side, as the Chrome Web Store asks; the 300 px logo is the size
Microsoft Edge Add-ons recommends for the store logo. Shapes are drawn at 8x and scaled down for clean edges.
"""
from pathlib import Path

from PIL import Image, ImageDraw

BLUE = (35, 72, 201, 255)
WHITE = (255, 255, 255, 255)
ROOT = Path(__file__).resolve().parent.parent


def icon(size: int, padding: int) -> Image.Image:
    scale = 8
    big = size * scale
    image = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    inset = padding * scale
    side = big - 2 * inset
    draw.rounded_rectangle((inset, inset, big - inset, big - inset), radius=int(side * 0.22), fill=BLUE)
    points = [(0.25, 0.53), (0.43, 0.70), (0.76, 0.33)]
    line = [(inset + x * side, inset + y * side) for x, y in points]
    draw.line(line, fill=WHITE, width=max(scale, int(side * 0.12)), joint="curve")
    for x, y in (line[0], line[-1]):  # round line ends
        r = side * 0.06
        draw.ellipse((x - r, y - r, x + r, y + r), fill=WHITE)
    return image.resize((size, size), Image.LANCZOS)


def main() -> None:
    out = ROOT / "extension" / "icons"
    out.mkdir(parents=True, exist_ok=True)
    for size, padding in ((16, 0), (32, 1), (48, 2), (128, 16)):
        icon(size, padding).save(out / f"{size}.png", optimize=True)
        print(out / f"{size}.png")
    logo = ROOT / "store" / "promo" / "edge-logo-300.png"
    icon(300, 20).save(logo, optimize=True)
    print(logo)


if __name__ == "__main__":
    main()
