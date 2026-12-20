// Comprueba que la lectura en JavaScript da lo mismo que Python (web/tests/esperado.json lo genera exportar_web.py).
// Se prueba con onnxruntime-node (rapido) y con onnxruntime-web (el mismo motor wasm que usa el navegador).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { PNG } from "pngjs";
import { inferir, leer } from "../lector.js";

const web = join(dirname(fileURLToPath(import.meta.url)), "..");
const esperado = JSON.parse(readFileSync(join(web, "tests", "esperado.json"), "utf-8"));
const modelo = readFileSync(join(web, "modelo", "dados.onnx"));

const motores = {
  "onnxruntime-node": async (ort) => ort.InferenceSession.create(new Uint8Array(modelo)),
  "onnxruntime-web": async (ort) => {
    ort.env.wasm.numThreads = 1;
    return ort.InferenceSession.create(new Uint8Array(modelo), { executionProviders: ["wasm"] });
  },
};

let fallos = 0;
for (const [nombre, crear] of Object.entries(motores)) {
  const ort = await import(nombre);
  const sesion = await crear(ort);
  for (const e of esperado) {
    const png = PNG.sync.read(readFileSync(join(web, "ejemplos", e.archivo)));
    const filas = await inferir(sesion, ort.Tensor, png.data, png.width, png.height);
    const r = leer(filas);
    try {
      assert.equal(filas.length, e.filas, "numero de cajas");
      assert.deepEqual(r.porClase, e.clase, "numeros por clase");
      assert.deepEqual(r.porPuntos, e.puntos, "numeros contando puntos");
      console.log(`OK   ${nombre} ${e.archivo}: ${r.porPuntos.join(",")}`);
    } catch (err) {
      fallos++;
      console.log(`FALLO ${nombre} ${e.archivo}: ${err.message} | js ${JSON.stringify([filas.length, r.porClase, r.porPuntos])} | python ${JSON.stringify([e.filas, e.clase, e.puntos])}`);
    }
  }
}
process.exit(fallos ? 1 : 0);
