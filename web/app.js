// Pagina: carga el modelo, lee la foto elegida y dibuja las cajas. La logica de lectura esta en lector.js.
import { inferir, leer } from "./lector.js";

const LADO_MAX = 1280; // las fotos mas grandes se reducen antes (el navegador lo hace con buena calidad)
const estado = document.getElementById("estado");
const lienzo = document.getElementById("lienzo");
const resultado = document.getElementById("resultado");
let sesion = null;
let ocupado = false;

async function cargarModelo() {
  ort.env.wasm.wasmPaths = new URL("ort/", document.baseURI).href; // direccion absoluta: una relativa se cuenta desde el script
  ort.env.wasm.numThreads = 1; // GitHub Pages no permite hilos (faltan cabeceras COOP/COEP)
  sesion = await ort.InferenceSession.create("./modelo/dados.onnx", { executionProviders: ["wasm"] });
}

function abrirImagen(url) {
  return new Promise((ok, mal) => {
    const img = new Image();
    img.onload = () => ok(img);
    img.onerror = () => mal(new Error("I could not open that file as an image."));
    img.src = url;
  });
}

function dibujar(fuente, r) {
  const ancho = fuente.width;
  const grosor = Math.max(2, Math.round(ancho / 320));
  lienzo.width = ancho;
  lienzo.height = fuente.height;
  const g = lienzo.getContext("2d");
  g.drawImage(fuente, 0, 0);
  g.lineWidth = grosor;
  g.font = `bold ${Math.max(16, Math.round(ancho / 22))}px system-ui, sans-serif`;
  g.textBaseline = "bottom";
  for (const d of r.dados) {
    const [x1, y1, x2, y2] = d.caja;
    g.strokeStyle = "#22c55e";
    g.strokeRect(x1, y1, x2 - x1, y2 - y1);
    g.fillStyle = "#facc15";
    for (const p of d.puntos) {
      g.beginPath();
      g.arc((p[0] + p[2]) / 2, (p[1] + p[3]) / 2, Math.max(2, grosor * 1.2), 0, 2 * Math.PI);
      g.fill();
    }
    g.lineWidth = grosor * 2;
    g.strokeStyle = "#000";
    g.strokeText(String(d.valor), x1, y1 - 2);
    g.lineWidth = grosor;
    g.fillStyle = "#22c55e";
    g.fillText(String(d.valor), x1, y1 - 2);
  }
  lienzo.hidden = false;
}

async function leerFoto(url) {
  if (!sesion || ocupado) return;
  ocupado = true;
  estado.textContent = "Reading the photo\u2026";
  resultado.textContent = "";
  try {
    const img = await abrirImagen(url);
    const k = Math.min(1, LADO_MAX / Math.max(img.naturalWidth, img.naturalHeight));
    const fuente = document.createElement("canvas");
    fuente.width = Math.round(img.naturalWidth * k);
    fuente.height = Math.round(img.naturalHeight * k);
    const cf = fuente.getContext("2d", { willReadFrequently: true });
    cf.fillStyle = "#fff"; // las partes transparentes de un PNG pasan a blanco
    cf.fillRect(0, 0, fuente.width, fuente.height);
    cf.imageSmoothingQuality = "high";
    cf.drawImage(img, 0, 0, fuente.width, fuente.height);
    const datos = cf.getImageData(0, 0, fuente.width, fuente.height);

    const t0 = performance.now();
    const r = leer(await inferir(sesion, ort.Tensor, datos.data, fuente.width, fuente.height));
    const seg = ((performance.now() - t0) / 1000).toFixed(1);

    dibujar(fuente, r);
    if (r.dados.length === 0) {
      resultado.textContent = "I could not find any dice. Try a closer, well lit photo.";
    } else {
      const valores = r.dados.map((d) => d.valor);
      const total = valores.reduce((a, b) => a + b, 0);
      resultado.textContent = `Found ${valores.length} ${valores.length === 1 ? "die" : "dice"}: ${[...valores].sort((a, b) => a - b).join(", ")}. Total: ${total}.`;
    }
    estado.textContent = `Ready. Last photo read in ${seg} s.`;
  } catch (e) {
    estado.textContent = `Something went wrong: ${e.message}`;
  } finally {
    ocupado = false;
  }
}

document.getElementById("archivo").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (f) leerFoto(URL.createObjectURL(f));
  e.target.value = "";
});
for (const b of document.querySelectorAll("#ejemplos button")) b.addEventListener("click", () => leerFoto(b.dataset.src));
document.addEventListener("dragover", (e) => { e.preventDefault(); document.body.classList.add("arrastrando"); });
document.addEventListener("dragleave", () => document.body.classList.remove("arrastrando"));
document.addEventListener("drop", (e) => {
  e.preventDefault();
  document.body.classList.remove("arrastrando");
  const f = e.dataTransfer.files[0];
  if (f) leerFoto(URL.createObjectURL(f));
});

try {
  await cargarModelo();
  estado.textContent = "Ready.";
  await leerFoto("ejemplos/ejemplo-1.png"); // muestra algo nada mas abrir
} catch (e) {
  estado.textContent = `Could not load the model: ${e.message}`;
}
