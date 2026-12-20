"""Crea ver.html (en output, o la carpeta que se pase al final): fotos con sus cajas, para revisar etiquetas.
Verde = cara de arriba con su numero; amarillo = punto de la cara de arriba."""
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / (sys.argv[-1] if sys.argv[-1].startswith("output") else "output")
html = []
fotos = sorted((OUT / "images").glob("*.png"))
for img in fotos[:: max(1, len(fotos) // 20)]:
    svg = f'<image href="images/{img.name}" width="640" height="640"/>'
    for linea in (OUT / "labels" / f"{img.stem}.txt").read_text().split("\n"):
        if not linea:
            continue
        c, x, y, w, h = map(float, linea.split())
        px, py = (x - w / 2) * 640, (y - h / 2) * 640
        if int(c) == 6:
            svg += f'<rect x="{px}" y="{py}" width="{w * 640}" height="{h * 640}" fill="none" stroke="yellow" stroke-width="1"/>'
        else:
            svg += (f'<rect x="{px}" y="{py}" width="{w * 640}" height="{h * 640}" fill="none" stroke="lime" stroke-width="2"/>'
                    f'<text x="{px}" y="{py - 4}" fill="lime" font-size="20">{int(c) + 1}</text>')
    html.append(f'<svg width="640" height="640">{svg}</svg>')
assert html, "no hay fotos, lanza antes generar.py"
(OUT / "ver.html").write_text("\n".join(html), encoding="utf-8")
print(len(html), "fotos en", OUT / "ver.html")
