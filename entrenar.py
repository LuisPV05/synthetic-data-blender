"""Separa fotos en entrenar/probar (80/20) y entrena YOLO."""
import random
from pathlib import Path

from ultralytics import YOLO

RAIZ = Path(__file__).resolve().parent
OUT = RAIZ / "output"


def main():
    fotos = sorted((OUT / "images").glob("*.png"))
    assert fotos, "no hay fotos, lanza antes generar.py"
    random.Random(0).shuffle(fotos)
    corte = int(len(fotos) * 0.8)
    for nombre, lista in (("train", fotos[:corte]), ("val", fotos[corte:])):
        (OUT / f"{nombre}.txt").write_text("\n".join(f.as_posix() for f in lista), encoding="utf-8")

    datos = OUT / "data.yaml"
    datos.write_text(
        f'path: "{OUT.as_posix()}"\ntrain: train.txt\nval: val.txt\nnames: ["1", "2", "3", "4", "5", "6"]\n',
        encoding="utf-8",
    )
    YOLO("yolo26n.pt").train(data=str(datos), epochs=50, imgsz=640, batch=16, device=0,
                             project=str(RAIZ / "runs"), name="dados")


if __name__ == "__main__":
    main()
