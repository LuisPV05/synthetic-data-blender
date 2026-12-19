"""Nota real: compara los numeros de tus fotos con lo que predice cada modelo.
Por foto se compara el conjunto de numeros (no la posicion), asi que es una nota algo generosa.
Uso: python evaluar_reales.py runs/dados-5/weights/best.pt [otro.pt ...]"""
import sys
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

CARPETA = Path(__file__).resolve().parent / "reales"
VERDAD = {  # inicio del nombre de la foto -> numeros reales de sus dados
    "dados-en-el-fondo-de-madera-de-la-tabla-del-vintage": [4, 5, 5, 6],
    "dados-en-el-vector-de-madera": [5, 3, 1, 4, 4, 3],
    "dados-en-la-mesa-de-madera-fondo-para-los-juegos-casino": [1, 1, 1, 4, 4, 4, 4, 1, 3],
    "game-7634718": [1, 6, 2, 4, 1],
    "game-chance-concept": [5, 5, 6, 4, 4],
    "imag1es": [3, 5],
    "images": [5, 2, 5, 6, 5],
    "white-dice-on-wooden-table": [5, 6, 3, 4, 5],
}


def foto_y_verdad():
    for foto in sorted(CARPETA.glob("*.*")):
        for clave, nums in VERDAD.items():
            if foto.stem.startswith(clave):
                yield foto, Counter(nums)


def main():
    pares = list(foto_y_verdad())
    assert len(pares) == len(VERDAD), f"faltan fotos en reales: {len(pares)} de {len(VERDAD)}"
    total = sum(sum(v.values()) for _, v in pares)
    for modelo in sys.argv[1:]:
        m = YOLO(modelo)
        bien = falsos = exactas = 0
        for foto, verdad in pares:
            r = m.predict(str(foto), conf=0.4, verbose=False, device="cpu")[0]
            pred = Counter(int(c) + 1 for c in r.boxes.cls.tolist())
            ok = sum((pred & verdad).values())
            bien += ok
            falsos += sum(pred.values()) - ok
            exactas += pred == verdad
        print(f"RESULTADO {modelo}: aciertan {bien}/{total} dados | sobran {falsos} | fotos exactas {exactas}/{len(pares)}")


if __name__ == "__main__":
    main()
