"""Separa fotos en entrenar/probar (80/20) y entrena YOLO."""
import random
import sys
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
        f'path: "{OUT.as_posix()}"\ntrain: train.txt\nval: val.txt\nnames: ["1", "2", "3", "4", "5", "6", "punto"]\n',
        encoding="utf-8",
    )
    # uso: python entrenar.py [modelo] [epocas] [lote]   ->   python entrenar.py yolo26s.pt 100 8
    modelo = sys.argv[1] if len(sys.argv) > 1 else "yolo26n.pt"
    epocas = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    lote = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    YOLO(modelo).train(data=str(datos), epochs=epocas, imgsz=640, batch=lote, device=0,
                             project=str(RAIZ / "runs"), name="dados")


if __name__ == "__main__":
    main()
