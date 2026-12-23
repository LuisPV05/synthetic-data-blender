// Pagina: carga el modelo, lee la foto elegida y la dibuja con sus cajas. La logica de lectura esta en lector.js.
import { inferir, leer } from "./lector.js";

const LADO_MAX = 1280; // las fotos mas grandes se reducen antes (el navegador lo hace con buena calidad)
const PIPS = { 1: [4], 2: [0, 8], 3: [0, 4, 8], 4: [0, 2, 6, 8], 5: [0, 2, 4, 6, 8], 6: [0, 2, 3, 5, 6, 8] }; // casillas de una cuadricula 3x3
const $ = (id) => document.getElementById(id);
const el = {
  escena: $("escena"), lienzo: $("lienzo"), vacio: $("vacio"), vacioTitulo: $("vacio-titulo"), vacioDetalle: $("vacio-detalle"),
  barra: $("barra"), vacioAccion: $("vacio-accion"), elegir: $("elegir"), archivo: $("archivo"),
  caras: $("caras"), resumen: $("resumen"), nota: $("nota"), error: $("error"), resultadoVacio: $("resultado-vacio"),
  miniaturas: [...document.querySelectorAll(".miniaturas button")],
};
let sesion = null;
let ocupado = false;
let pendiente = null; // foto elegida mientras el modelo aun se descarga

/* ---------- estado ---------- */
function fijarEstado(estado) {
  document.body.dataset.estado = estado;
  const bloqueado = estado === "leyendo" || estado === "sin-modelo";
  el.elegir.disabled = bloqueado;
  for (const b of el.miniaturas) b.disabled = bloqueado;
}

function mostrarVacio({ titulo, detalle = "", progreso = "ind", accion = false }) {
  el.vacio.hidden = false;
  el.vacioTitulo.textContent = titulo;
  el.vacioDetalle.textContent = detalle;
  el.barra.hidden = progreso === null;
  el.barra.classList.toggle("indeterminada", progreso === "ind");
  if (typeof progreso === "number") {
    el.barra.firstElementChild.style.width = `${progreso}%`;
    el.barra.setAttribute("aria-valuenow", String(Math.round(progreso)));
  } else {
    el.barra.firstElementChild.style.width = "";
    el.barra.removeAttribute("aria-valuenow");
  }
  el.vacioAccion.hidden = !accion;
}

function pedirFoto() {
  mostrarVacio({ titulo: "Drop a photo here", detalle: "or use Choose a photo. JPG, PNG or WebP.", progreso: null });
}

function mostrarError(mensaje) {
  el.error.textContent = mensaje;
  el.error.hidden = false;
  el.caras.replaceChildren();
  el.resumen.replaceChildren();
  el.nota.textContent = "";
}

/* ---------- modelo ---------- */
const mb = (bytes) => (bytes / 1e6).toFixed(1);
const frase = (m) => (/[.!?]$/.test(m) ? m : `${m}.`); // los mensajes de error del navegador no siempre acaban en punto

async function cargarModelo() {
  if (typeof ort === "undefined") throw new Error("the ONNX Runtime script did not load.");
  ort.env.wasm.wasmPaths = new URL("ort/", document.baseURI).href; // direccion absoluta: una relativa se cuenta desde el script
  ort.env.wasm.numThreads = 1; // GitHub Pages no permite hilos (faltan cabeceras COOP/COEP)

  const resp = await fetch("./modelo/dados.onnx");
  if (!resp.ok) throw new Error(`the model file was not found (error ${resp.status}).`);
  const total = Number(resp.headers.get("content-length")) || 0;
  const lector = resp.body.getReader();
  const trozos = [];
  let recibido = 0;
  for (;;) {
    const { done, value } = await lector.read();
    if (done) break;
    trozos.push(value);
    recibido += value.length;
    mostrarVacio(total
      ? { titulo: "Loading the model\u2026", detalle: `${mb(recibido)} of ${mb(total)} MB`, progreso: Math.min(100, (recibido / total) * 100) }
      : { titulo: "Loading the model\u2026", detalle: `${mb(recibido)} MB` });
  }
  const bytes = new Uint8Array(recibido);
  let pos = 0;
  for (const t of trozos) { bytes.set(t, pos); pos += t.length; }
  mostrarVacio({ titulo: "Preparing the model\u2026" });
  sesion = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
}

/* ---------- foto ---------- */
function abrirImagen(url) {
  return new Promise((ok, mal) => {
    const img = new Image();
    img.onload = () => ok(img);
    img.onerror = () => mal(new Error("I could not open that file as an image. Try a JPG, PNG or WebP photo."));
    img.src = url;
  });
}

const pintar = () => new Promise((ok) => requestAnimationFrame(() => setTimeout(ok, 0))); // deja que el navegador dibuje antes del calculo pesado

function dibujar(fuente, r) {
  el.lienzo.hidden = false;
  el.escena.classList.add("con-foto");
  el.lienzo.width = fuente.width;
  el.lienzo.height = fuente.height;
  const g = el.lienzo.getContext("2d");
  g.drawImage(fuente, 0, 0);
  // medidas en pixeles de pantalla, para que se lean igual de grandes en movil que en escritorio
  const px = fuente.width / (el.lienzo.clientWidth || fuente.width);
  const linea = 2 * px;
  const tam = 15 * px;
  g.font = `600 ${tam}px system-ui, -apple-system, "Segoe UI", sans-serif`;
  g.textBaseline = "middle";
  for (const d of r.dados) {
    const [x1, y1, x2, y2] = d.caja;
    g.lineJoin = "round";
    g.strokeStyle = "rgba(0, 0, 0, .6)"; // borde oscuro por debajo: se ve sobre fondos claros y oscuros
    g.lineWidth = linea + 2 * px;
    g.strokeRect(x1, y1, x2 - x1, y2 - y1);
    g.strokeStyle = "#4ade80";
    g.lineWidth = linea;
    g.strokeRect(x1, y1, x2 - x1, y2 - y1);
    for (const p of d.puntos) {
      g.beginPath();
      g.arc((p[0] + p[2]) / 2, (p[1] + p[3]) / 2, 2.6 * px, 0, 2 * Math.PI);
      g.fillStyle = "#facc15";
      g.fill();
      g.lineWidth = px;
      g.strokeStyle = "rgba(0, 0, 0, .7)";
      g.stroke();
    }
    const texto = String(d.valor);
    const ancho = Math.max(g.measureText(texto).width + 14 * px, 24 * px);
    const alto = 24 * px;
    const x = Math.max(0, Math.min(x1, fuente.width - ancho));
    const y = y1 - alto - 3 * px >= 0 ? y1 - alto - 3 * px : y1 + 3 * px; // encima de la caja, o dentro si no cabe
    g.fillStyle = "#4ade80";
    g.beginPath();
    if (g.roundRect) g.roundRect(x, y, ancho, alto, 6 * px); else g.rect(x, y, ancho, alto);
    g.fill();
    g.fillStyle = "#052e16";
    g.textAlign = "center";
    g.fillText(texto, x + ancho / 2, y + alto / 2 + px);
  }
}

function caraDado(valor) {
  const c = document.createElement("span");
  c.className = "cara";
  c.setAttribute("role", "img");
  c.setAttribute("aria-label", String(valor));
  for (let i = 0; i < 9; i++) {
    const p = document.createElement("i");
    if (PIPS[valor].includes(i)) p.className = "on";
    c.append(p);
  }
  return c;
}

function mostrarResultado(r, esEjemplo, seg) {
  el.resultadoVacio.hidden = true;
  const valores = r.dados.map((d) => d.valor).sort((a, b) => a - b);
  if (valores.length === 0) {
    el.caras.replaceChildren();
    el.resumen.textContent = "I could not find any dice. Try a closer, well lit photo.";
    el.nota.textContent = `Read in\u00a0${seg}\u00a0s.`;
    return;
  }
  const total = valores.reduce((a, b) => a + b, 0);
  const palabra = valores.length === 1 ? "die" : "dice";
  el.caras.replaceChildren(...valores.map(caraDado));
  const lectores = document.createElement("span");
  lectores.className = "solo-lectores";
  lectores.textContent = `Found ${valores.length} ${palabra}: ${valores.join(", ")}. Total: ${total}.`;
  const visible = document.createElement("span");
  visible.setAttribute("aria-hidden", "true");
  visible.textContent = `${valores.length} ${palabra} \u00b7 Total ${total}`;
  el.resumen.replaceChildren(lectores, visible);
  el.nota.textContent = `${esEjemplo ? "This is a rendered example, which is easy for it. " : "Check the numbers against your photo. "}With real photos it makes mistakes. Read in\u00a0${seg}\u00a0s.`;
}

async function leerFoto(url, boton = null) {
  if (ocupado) return;
  if (!sesion) { // el modelo aun se descarga: la foto se lee en cuanto este listo
    pendiente = { url, boton };
    el.vacioDetalle.textContent = `${el.vacioDetalle.textContent} Your photo will be read as soon as the model is ready.`.trim();
    return;
  }
  ocupado = true;
  el.error.hidden = true;
  for (const b of el.miniaturas) b.setAttribute("aria-pressed", String(b === boton));
  fijarEstado("leyendo");
  if (!el.escena.classList.contains("con-foto")) mostrarVacio({ titulo: "Reading the photo\u2026" });
  try {
    await pintar();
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

    el.vacio.hidden = true;
    dibujar(fuente, r);
    mostrarResultado(r, boton !== null, seg);
  } catch (e) {
    mostrarError(e.message.startsWith("I could not") ? e.message : `Something went wrong while reading the photo: ${frase(e.message)} Try another photo or reload the page.`);
    if (!el.escena.classList.contains("con-foto")) pedirFoto();
  } finally {
    if (url.startsWith("blob:")) URL.revokeObjectURL(url);
    ocupado = false;
    fijarEstado("listo");
  }
}

/* ---------- eventos ---------- */
function elegirArchivo(f) {
  if (!f) return;
  if (!f.type.startsWith("image/")) {
    mostrarError("That file is not an image. Try a JPG, PNG or WebP photo.");
    return;
  }
  leerFoto(URL.createObjectURL(f));
}

el.elegir.addEventListener("click", () => el.archivo.click());
el.archivo.addEventListener("change", (e) => { elegirArchivo(e.target.files[0]); e.target.value = ""; });
for (const b of el.miniaturas) b.addEventListener("click", () => leerFoto(b.dataset.src, b));
el.vacioAccion.addEventListener("click", () => location.reload());

document.addEventListener("dragover", (e) => { e.preventDefault(); el.escena.classList.add("encima"); });
document.addEventListener("dragleave", (e) => { if (!e.relatedTarget) el.escena.classList.remove("encima"); });
document.addEventListener("drop", (e) => {
  e.preventDefault();
  el.escena.classList.remove("encima");
  elegirArchivo(e.dataTransfer.files[0]);
});

/* ---------- arranque ---------- */
try {
  await cargarModelo();
  fijarEstado("listo");
  if (pendiente) {
    const { url, boton } = pendiente;
    pendiente = null;
    await leerFoto(url, boton);
  } else {
    pedirFoto();
    await leerFoto("ejemplos/ejemplo-1.png", el.miniaturas[0]); // muestra algo nada mas abrir
  }
} catch (e) {
  fijarEstado("sin-modelo");
  mostrarVacio({ titulo: "The model could not be loaded", detalle: `${frase(e.message)} Try reloading the page.`, progreso: null, accion: true });
}
