"""Nota real: compara los numeros de tus fotos con lo que predice cada modelo.
Por foto se compara el conjunto de numeros (no la posicion), asi que es una nota algo generosa.
Las fotos van en dos grupos: DESARROLLO (las mire mientras cambiaba el generador) y NUEVAS (no las use
para decidir nada). La nota honesta es la de NUEVAS.
Uso: python evaluar_reales.py runs/dados-5/weights/best.pt [otro.pt ...]"""
import sys
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

CARPETA = Path(__file__).resolve().parent / "reales"
# inicio del nombre de la foto -> numeros reales de sus dados
DESARROLLO = {
    "dados-en-el-fondo-de-madera-de-la-tabla-del-vintage": [4, 5, 5, 6],
    "dados-en-el-vector-de-madera": [5, 3, 1, 4, 4, 3],
    "dados-en-la-mesa-de-madera-fondo-para-los-juegos-casino": [1, 1, 1, 4, 4, 4, 4, 1, 3],
    "game-7634718": [1, 6, 2, 4, 1],
    "game-chance-concept": [5, 5, 6, 4, 4],
    "imag1es": [3, 5],
    "images": [5, 2, 5, 6, 5],
    "white-dice-on-wooden-table": [5, 6, 3, 4, 5],
}
NUEVAS = {
    "image1s": [5, 4, 1, 2, 6],
    "fondo rojo": [5, 2, 2, 6, 1],
    "white-game-dice-black-dots": [4, 6],
    "dices-isolated-on-red-background-260nw-2669020489": [2, 3, 2, 4, 2],
    "los-dados-para-arriba-se-cierran": [5, 6],
    "dados": [2, 3, 2, 3, 5],
    "il_570xN": [3, 4, 5, 6, 6],
}
VERDAD = {**DESARROLLO, **NUEVAS}


def foto_y_verdad():
    for foto in sorted(CARPETA.glob("*.*")):
        claves = [k for k in VERDAD if foto.stem.startswith(k)]
        if not claves:
            print(f"aviso: sin numeros para {foto.name}, se ignora")
            continue
        clave = max(claves, key=len)  # gana el nombre mas largo: "dados" no se confunde con "dados-en-el-..."
        yield foto, Counter(VERDAD[clave]), "desarrollo" if clave in DESARROLLO else "nuevas"


def main():
    pares = list(foto_y_verdad())
    assert len(pares) == len(VERDAD), f"faltan fotos en reales: {len(pares)} de {len(VERDAD)}"
    for modelo in sys.argv[1:]:
        m = YOLO(modelo)
        g = {k: {"bien": 0, "dados": 0, "fotos": 0} for k in ("desarrollo", "nuevas")}
        falsos = exactas = 0
        for foto, verdad, grupo in pares:
            r = m.predict(str(foto), conf=0.4, verbose=False, device="cpu")[0]
            pred = Counter(int(c) + 1 for c in r.boxes.cls.tolist())
            ok = sum((pred & verdad).values())
            g[grupo]["bien"] += ok
            g[grupo]["dados"] += sum(verdad.values())
            g[grupo]["fotos"] += 1
            falsos += sum(pred.values()) - ok
            exactas += pred == verdad
        bien = sum(v["bien"] for v in g.values())
        total = sum(v["dados"] for v in g.values())
        d, n = g["desarrollo"], g["nuevas"]
        print(f"RESULTADO {modelo}: desarrollo {d['bien']}/{d['dados']} | nuevas {n['bien']}/{n['dados']} | "
              f"total {bien}/{total} ({100 * bien / total:.0f}%) | sobran {falsos} | fotos exactas {exactas}/{len(pares)}")


if __name__ == "__main__":
    main()
