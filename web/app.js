import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { SplatMesh } from "@sparkjsdev/spark";
import { LightingEditor, PRESETS, dirToUv } from "/static/lighting.js";
import { MESH_MODES, PBR_ONLY_MODES, makeFixedLights, prepareMesh, applyMeshMode } from "/static/mesh_view.js";

// ============================================================================
// Constants & Limits
// ============================================================================
const LITO_TO_THREE = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -Math.PI / 2);
const gltfLoader = new GLTFLoader();

const MAX_IMAGE_BYTES = 50 * 1024 * 1024;   // 50 MB
const MAX_3D_BYTES = 500 * 1024 * 1024;     // 500 MB
const BACKEND_PREPROCESS_CACHE_SIZE = 10;   // Matches fastapi_flito_demo.py preprocess_cache cap

const ASSET_3D_EXTS = [".ply", ".spz", ".glb", ".gltf"];
const IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".avif", ".heic", ".heif", ".tif", ".tiff"];
const BROWSER_DECODABLE_IMAGE_EXTS = new Set([".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".avif"]);

// ============================================================================
// State
// ============================================================================
const state = {
  models: [],                 // from /models
  switchableModels: [],       // from /available-models (single-slot hot-swap)
  singleSlotSwitching: false,
  switchingModel: false,
  activeModelName: null,      // e.g. "flito_1step" | "flito_4step_dmdinit"
  sdfInfo: null,              // server sdf_mesh capabilities
  pbrInfo: null,              // server pbr_mesh capabilities
  firstSplatFormat: "ply",
  viewMode: "single",         // "single" | "compare"
  activeModelId: null,        // when single
  activeRep: "splat",         // "splat" | "sdf" | "pbr"
  meshShading: "pbr",
  envPreset: "studio",
  envBackground: false,
  lightRotation: 0,

  // Current input & results
  sourceFile: null,
  preprocessId: null,
  cutoutDataUrl: null,
  envPhotoBase64: null,

  // Per-model settings & results keyed by modelId
  settings: new Map(),        // modelId -> { steps, cfg, mode, solver }
  results: new Map(),         // modelId -> { resultId, plyUrl, plyFilename, plySize, spzUrl, spzFilename, spzSize, totalTime, sdf, pbr }
  viewers: new Map(),         // modelId -> viewer instance

  // Concurrency, cancellation & GPU pause tracking
  busyCount: 0,
  pauseRender: false,
  sessionEpoch: 0,
  repEpoch: 0,
  pipelineAbort: null,
  meshAbort: null,
  decodingRep: null,

  // Track the backend's 10-entry preprocess_cache FIFO
  recentPreprocessIds: [],

  // Session history
  history: [],                // [{ id, thumb, preprocessId, sourceFile, removeBg, crop, envPhotoBase64, results }]
  activeHistoryId: null,
};

// ============================================================================
// DOM Elements
// ============================================================================
const $ = (id) => document.getElementById(id);
const dom = {
  progressRail: $("progressRail"),
  progressBar: $("progressBar"),
  stage: $("stage"),
  viewports: $("viewports"),
  emptyState: $("emptyState"),
  dropTarget: $("dropTarget"),
  loadingStage: $("loadingStage"),
  dragOverlay: $("dragOverlay"),
  fileInput: $("fileInput"),
  modelSwitcher: $("modelSwitcher"),
  statusPill: $("statusPill"),
  historyBtn: $("historyBtn"),
  settingsBtn: $("settingsBtn"),
  themeBtn: $("themeBtn"),
  recenterBtn: $("recenterBtn"),
  fullscreenBtn: $("fullscreenBtn"),
  dockWrap: $("dockWrap"),
  thumbBtn: $("thumbBtn"),
  thumbImg: $("thumbImg"),
  repSwitcher: $("repSwitcher"),
  repSdfBtn: $("repSdfBtn"),
  repPbrBtn: $("repPbrBtn"),
  lightSep: $("lightSep"),
  lightBtn: $("lightBtn"),
  lightingPopover: $("lightingPopover"),
  meshModePills: $("meshModePills"),
  pbrLightingSection: $("pbrLightingSection"),
  envPresetPills: $("envPresetPills"),
  envCanvas: $("envCanvas"),
  envExposure: $("envExposure"),
  envExposureVal: $("envExposureVal"),
  envRotate: $("envRotate"),
  envRotateVal: $("envRotateVal"),
  envBgToggle: $("envBgToggle"),
  exportBtn: $("exportBtn"),
  exportPopover: $("exportPopover"),
  exportList: $("exportList"),
  regenBtn: $("regenBtn"),
  settingsDrawer: $("settingsDrawer"),
  closeSettingsBtn: $("closeSettingsBtn"),
  cutoutPreview: $("cutoutPreview"),
  cutoutImg: $("cutoutImg"),
  optRemoveBg: $("optRemoveBg"),
  optCrop: $("optCrop"),
  modelControlsList: $("modelControlsList"),
  optMeshCells: $("optMeshCells"),
  pbrSimplifyRow: $("pbrSimplifyRow"),
  optPbrFaces: $("optPbrFaces"),
  pbrHolesRow: $("pbrHolesRow"),
  optFillHoles: $("optFillHoles"),
  drawerRegenBtn: $("drawerRegenBtn"),
  historyDrawer: $("historyDrawer"),
  closeHistoryBtn: $("closeHistoryBtn"),
  historyGrid: $("historyGrid"),
  toast: $("toast"),
};

// ============================================================================
// Theme
// ============================================================================
function getBgHex() {
  return document.documentElement.getAttribute("data-theme") === "light" ? 0xf5f5f3 : 0x0a0a0b;
}

function readStoredTheme() {
  try {
    return localStorage.getItem("flito_studio_theme") || "dark";
  } catch {
    return "dark";
  }
}

function setTheme(theme) {
  const normalized = theme === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", normalized);
  try {
    localStorage.setItem("flito_studio_theme", normalized);
  } catch {
    // Ignore storage errors in restricted contexts
  }
  const bg = new THREE.Color(getBgHex());
  state.viewers.forEach((v) => {
    v.themeBg.copy(bg);
    const isPbr = v.showsMesh && state.meshShading === "pbr";
    if (!isPbr || !state.envBackground) {
      v.scene.background = v.themeBg;
    }
    if (v.visible && !state.pauseRender && !v.contextLost && !document.hidden) {
      v.renderer.render(v.scene, v.camera);
    }
  });
}

setTheme(readStoredTheme());
dom.themeBtn.addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme");
  setTheme(cur === "dark" ? "light" : "dark");
});

// ============================================================================
// Toast, Progress & Compute Lifecycle
// ============================================================================
let toastTimer = null;
function showToast(msg) {
  dom.toast.textContent = msg;
  dom.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { dom.toast.hidden = true; }, 4200);
}

function setStatus(text, progress = null) {
  if (!text) {
    dom.statusPill.hidden = true;
    dom.progressRail.classList.remove("active", "indeterminate");
    dom.progressBar.style.width = "0%";
    return;
  }
  dom.statusPill.textContent = text;
  dom.statusPill.hidden = false;
  dom.progressRail.classList.add("active");
  if (progress === null) {
    dom.progressRail.classList.add("indeterminate");
  } else {
    dom.progressRail.classList.remove("indeterminate");
    dom.progressBar.style.width = `${Math.max(4, Math.min(100, progress))}%`;
  }
}

function recordPreprocessId(id) {
  if (!id) return;
  const idx = state.recentPreprocessIds.indexOf(id);
  if (idx !== -1) state.recentPreprocessIds.splice(idx, 1);
  state.recentPreprocessIds.push(id);
  while (state.recentPreprocessIds.length > BACKEND_PREPROCESS_CACHE_SIZE) {
    state.recentPreprocessIds.shift();
  }
}

function forgetPreprocessId(id) {
  if (!id) return;
  const idx = state.recentPreprocessIds.indexOf(id);
  if (idx !== -1) state.recentPreprocessIds.splice(idx, 1);
}

function isPreprocessFresh(id) {
  return Boolean(id) && state.recentPreprocessIds.includes(id);
}

function canRegenerate() {
  if (state.busyCount > 0 || state.switchingModel) return false;
  if (!state.preprocessId && !state.sourceFile) return false;
  return isPreprocessFresh(state.preprocessId) || Boolean(state.sourceFile);
}

function syncRegenButtons() {
  const enabled = canRegenerate();
  dom.regenBtn.disabled = !enabled;
  dom.drawerRegenBtn.disabled = !enabled;
  const expiredNoFile = Boolean(state.preprocessId) && !isPreprocessFresh(state.preprocessId) && !state.sourceFile;
  const tip = expiredNoFile ? "Image cache expired — re-upload image to regenerate" : "Regenerate";
  dom.regenBtn.title = tip;
  dom.drawerRegenBtn.title = tip;
}

function syncLoadingStage() {
  const isBusy = state.busyCount > 0;
  const hasVisibleAsset = getActiveModelIds().some((id) => state.viewers.get(id)?.hasContent);
  dom.loadingStage.classList.toggle("visible", isBusy);
  dom.loadingStage.classList.toggle("over-asset", isBusy && hasVisibleAsset);
  dom.loadingStage.setAttribute("aria-hidden", String(!isBusy));
  if (isBusy) dom.emptyState.hidden = true;
}

const activeComputes = new Set();

function syncPauseRender() {
  state.busyCount = activeComputes.size;
  state.pauseRender = [...activeComputes].some((t) => t.onAppleGpu);
}

function beginCompute(onAppleGpu = true) {
  const token = { onAppleGpu: Boolean(onAppleGpu) };
  activeComputes.add(token);
  syncPauseRender();
  syncRegenButtons();
  syncLoadingStage();
  return token;
}

function releaseAppleGpuPause(token) {
  if (!token) return;
  token.onAppleGpu = false;
  syncPauseRender();
}

function endCompute(token) {
  if (token) activeComputes.delete(token);
  syncPauseRender();
  syncRegenButtons();
  syncLoadingStage();
}

function abortControllerSafe(ctrl) {
  if (!ctrl) return;
  try {
    ctrl.abort();
  } catch {
    // Ignore abort errors
  }
}

function beginNewSession() {
  state.sessionEpoch += 1;
  state.repEpoch += 1;
  abortControllerSafe(state.pipelineAbort);
  abortControllerSafe(state.meshAbort);
  state.pipelineAbort = null;
  state.meshAbort = null;
  state.decodingRep = null;
  dom.repSdfBtn.classList.remove("loading");
  dom.repPbrBtn.classList.remove("loading");
  return state.sessionEpoch;
}

function isAbortError(err) {
  return Boolean(err && (err.name === "AbortError" || err.code === 20));
}

// ============================================================================
// HTTP & SSE Helpers
// ============================================================================
async function readErrorMessage(res, fallback) {
  try {
    const ct = res.headers.get("content-type") || "";
    if (ct.includes("application/json")) {
      const data = await res.json();
      if (data?.detail) {
        return typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      }
      if (data?.message) return String(data.message);
    } else {
      const text = (await res.text()).trim();
      if (text && text.length < 300) return text;
    }
  } catch {
    // Fall back to status message
  }
  return `${fallback} (${res.status})`;
}

async function consumeSSE(res, onEvent, signal) {
  if (!res.ok) {
    throw new Error(await readErrorMessage(res, "Request failed"));
  }
  if (!res.body) {
    throw new Error("Empty response stream from server");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";

  const processLine = async (rawLine) => {
    const line = rawLine.trim();
    if (!line || line.startsWith(":") || !line.startsWith("data:")) return;
    const payload = line.slice(5).trim();
    if (!payload || payload === "[DONE]") return;
    let ev;
    try {
      ev = JSON.parse(payload);
    } catch (err) {
      console.warn("Skipping malformed SSE JSON:", payload, err);
      return;
    }
    await onEvent(ev);
  };

  try {
    while (true) {
      if (signal?.aborted) {
        await reader.cancel().catch(() => {});
        throw new DOMException("Aborted", "AbortError");
      }
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split(/\r?\n/);
      buf = lines.pop() ?? "";
      for (const line of lines) {
        await processLine(line);
      }
    }
    // Flush multi-byte UTF-8 remainder and any trailing line lacking a final newline
    buf += decoder.decode();
    if (buf.trim()) {
      for (const line of buf.split(/\r?\n/)) {
        await processLine(line);
      }
    }
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // Ignore if already released
    }
  }
}

// ============================================================================
// Lighting Editor (for SDF & PBR Mesh View)
// ============================================================================
const lightingEditor = new LightingEditor({
  canvas: dom.envCanvas,
  onChange: () => {},
});
lightingEditor.setAxes(
  [["+X", [1, 0, 0]], ["−X", [-1, 0, 0]], ["+Y", [0, 1, 0]], ["−Y", [0, -1, 0]]].map(([label, axis]) => {
    const d = new THREE.Vector3(...axis).applyQuaternion(LITO_TO_THREE);
    return { label, u: dirToUv([d.x, d.y, d.z])[0] };
  })
);
lightingEditor.preset("studio");
lightingEditor.update();

let lightingListenersBound = false;
function initLightingControls(hasPbr) {
  dom.meshModePills.replaceChildren();
  MESH_MODES.filter(([val]) => hasPbr || !PBR_ONLY_MODES.has(val)).forEach(([val, label]) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "pill-btn" + (val === state.meshShading ? " active" : "");
    btn.dataset.mode = val;
    btn.textContent = label.split(",")[0];
    btn.addEventListener("click", () => {
      state.meshShading = val;
      dom.meshModePills.querySelectorAll(".pill-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === val));
      dom.pbrLightingSection.hidden = val !== "pbr";
      state.viewers.forEach((v) => v.meshList.forEach((m) => applyMeshMode(m, val)));
    });
    dom.meshModePills.appendChild(btn);
  });

  dom.envPresetPills.replaceChildren();
  Object.keys(PRESETS).forEach((name) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "pill-btn" + (name === state.envPreset ? " active" : "");
    btn.dataset.preset = name;
    btn.textContent = name;
    if (name === "photo") btn.disabled = !lightingEditor.hasPhoto;
    btn.addEventListener("click", () => selectEnvPreset(name));
    dom.envPresetPills.appendChild(btn);
  });

  if (!lightingListenersBound) {
    lightingListenersBound = true;
    dom.envExposure.addEventListener("input", () => {
      const v = Number(dom.envExposure.value);
      lightingEditor.set("exposure", v);
      dom.envExposureVal.textContent = `${v >= 0 ? "+" : ""}${v.toFixed(1)}`;
    });

    dom.envRotate.addEventListener("input", () => {
      const v = Number(dom.envRotate.value);
      lightingEditor.rotate(v - state.lightRotation);
      state.lightRotation = v;
      dom.envRotateVal.textContent = `${v}°`;
    });

    dom.envBgToggle.addEventListener("change", () => {
      state.envBackground = dom.envBgToggle.checked;
    });
  }
}

function selectEnvPreset(name) {
  lightingEditor.preset(name);
  state.envPreset = name;
  state.lightRotation = 0;
  dom.envRotate.value = "0";
  dom.envRotateVal.textContent = "0°";
  dom.envPresetPills.querySelectorAll(".pill-btn").forEach((b) => b.classList.toggle("active", b.dataset.preset === name));
}

function setEnvironmentPhoto(base64) {
  state.envPhotoBase64 = base64;
  const photoBtn = dom.envPresetPills.querySelector('[data-preset="photo"]');
  if (!base64) {
    lightingEditor.setPhoto(null);
    if (state.envPreset === "photo") selectEnvPreset("studio");
    if (photoBtn) photoBtn.disabled = true;
    return;
  }
  const img = new Image();
  img.onload = () => {
    if (state.envPhotoBase64 !== base64) return;
    const c = document.createElement("canvas");
    c.width = img.width;
    c.height = img.height;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(img, 0, 0);
    lightingEditor.setPhoto(ctx.getImageData(0, 0, c.width, c.height));
    if (photoBtn) photoBtn.disabled = false;
  };
  img.onerror = () => {
    if (state.envPhotoBase64 !== base64) return;
    lightingEditor.setPhoto(null);
    if (photoBtn) photoBtn.disabled = true;
  };
  img.src = "data:image/png;base64," + base64;
}

// ============================================================================
// 3D Viewers (Three.js + Spark SplatMesh + Synchronized OrbitControls)
// ============================================================================
let syncingCamera = false;

function captureCamera(v) {
  return {
    position: v.camera.position.clone(),
    quaternion: v.camera.quaternion.clone(),
    target: v.controls.target.clone(),
    zoom: v.camera.zoom,
  };
}

function applyCamera(v, cam) {
  v.camera.position.copy(cam.position);
  v.camera.quaternion.copy(cam.quaternion);
  v.controls.target.copy(cam.target);
  v.camera.zoom = cam.zoom;
  v.camera.updateProjectionMatrix();
  v.controls.update();
}

function syncCameras(source) {
  if (syncingCamera) return;
  syncingCamera = true;
  const cam = captureCamera(source);
  state.viewers.forEach((v) => {
    if (v !== source) applyCamera(v, cam);
  });
  syncingCamera = false;
}

const MATERIAL_TEXTURE_KEYS = [
  "map",
  "normalMap",
  "roughnessMap",
  "metalnessMap",
  "emissiveMap",
  "aoMap",
  "alphaMap",
];

function disposeObject(obj) {
  if (!obj) return;
  const disposedTextures = new Set();
  const disposedMaterials = new Set();
  obj.traverse((m) => {
    if (!m.isMesh) return;
    m.geometry?.dispose?.();
    const origMats = Array.isArray(m.userData?.orig) ? m.userData.orig : [m.userData?.orig];
    const modeMats = Object.values(m.userData?.modes || {});
    const activeMats = Array.isArray(m.material) ? m.material : [m.material];
    for (const mat of [...origMats, ...modeMats, ...activeMats]) {
      if (!mat || disposedMaterials.has(mat)) continue;
      disposedMaterials.add(mat);
      for (const key of MATERIAL_TEXTURE_KEYS) {
        const tex = mat[key];
        if (tex && !disposedTextures.has(tex)) {
          disposedTextures.add(tex);
          tex.dispose?.();
        }
      }
      mat.dispose?.();
    }
  });
}

function disposeSplat(splat, scene) {
  if (!splat) return;
  try {
    splat.dispose?.();
  } catch (err) {
    console.warn("SplatMesh dispose warning:", err);
  }
  scene.remove(splat);
}

function createViewer(modelInfo) {
  const pane = document.createElement("div");
  pane.className = "viewport-pane";
  pane.dataset.modelId = modelInfo.model_id;

  const canvas = document.createElement("canvas");
  const label = document.createElement("div");
  label.className = "pane-label";
  const nameSpan = document.createElement("span");
  nameSpan.textContent = modelInfo.display_name;
  const timingEl = document.createElement("span");
  timingEl.className = "pane-timing";
  label.append(nameSpan, timingEl);

  pane.append(canvas, label);
  dom.viewports.appendChild(pane);

  const scene = new THREE.Scene();
  const themeBg = new THREE.Color(getBgHex());
  scene.background = themeBg;

  const fixedLights = makeFixedLights();
  fixedLights.forEach((l) => { l.visible = false; scene.add(l); });

  const camera = new THREE.PerspectiveCamera(52, 1, 0.1, 1000);
  camera.position.set(2.85, 0.22, 0);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.target.set(0, 0, 0);
  controls.saveState();

  let currentSplat = null;
  let splatToken = 0;
  const meshes = { mesh: null, sdf: null, pbr: null };
  const meshUrls = { mesh: null, sdf: null, pbr: null };
  let displayed = "splat";
  const tokens = { mesh: 0, sdf: 0, pbr: 0 };

  function resize() {
    const w = pane.clientWidth;
    const h = pane.clientHeight;
    if (!w || !h) return;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  }

  new ResizeObserver(resize).observe(pane);

  function showRep(kind) {
    displayed = kind in meshes && meshes[kind] ? kind : "splat";
    if (currentSplat) currentSplat.visible = displayed === "splat";
    for (const k in meshes) {
      if (meshes[k]) meshes[k].visible = displayed === k;
    }
  }

  function clearMesh(kind) {
    tokens[kind] += 1;
    meshUrls[kind] = null;
    if (meshes[kind]) {
      scene.remove(meshes[kind]);
      disposeObject(meshes[kind]);
      meshes[kind] = null;
    }
    if (displayed === kind) showRep("splat");
  }

  function clearAll() {
    splatToken += 1;
    if (currentSplat) {
      disposeSplat(currentSplat, scene);
      currentSplat = null;
    }
    ["mesh", "sdf", "pbr"].forEach(clearMesh);
    displayed = "splat";
  }

  function loadSplat(init) {
    const tok = ++splatToken;
    if (currentSplat) {
      disposeSplat(currentSplat, scene);
      currentSplat = null;
    }
    const splat = new SplatMesh(init);
    splat.rotation.x = -Math.PI / 2;
    currentSplat = splat;
    scene.add(splat);
    showRep("splat");
    const other = [...state.viewers.values()].find((v) => v !== viewer && v.hasContent);
    if (other) applyCamera(viewer, captureCamera(other));

    const ready = splat.initialized || Promise.resolve();
    return Promise.resolve(ready).then(
      () => tok === splatToken,
      (err) => {
        if (tok === splatToken && currentSplat === splat) {
          disposeSplat(splat, scene);
          currentSplat = null;
        }
        throw err;
      }
    );
  }

  async function loadMesh(url, kind, { show = true } = {}) {
    if (meshes[kind] && meshUrls[kind] === url) {
      if (show) showRep(kind);
      return true;
    }
    const tok = ++tokens[kind];
    const gltf = await gltfLoader.loadAsync(url);
    if (tok !== tokens[kind]) {
      disposeObject(gltf.scene);
      return false;
    }
    if (meshes[kind]) {
      scene.remove(meshes[kind]);
      disposeObject(meshes[kind]);
    }
    const obj = gltf.scene;
    prepareMesh(obj);
    obj.quaternion.premultiply(LITO_TO_THREE);
    applyMeshMode(obj, state.meshShading);
    meshes[kind] = obj;
    meshUrls[kind] = url;
    scene.add(obj);
    if (show) {
      showRep(kind);
    } else {
      obj.visible = false;
    }
    return true;
  }

  const viewer = {
    modelId: modelInfo.model_id,
    pane,
    nameEl: nameSpan,
    timingEl,
    scene,
    camera,
    renderer,
    controls,
    fixedLights,
    themeBg,
    visible: true,
    contextLost: false,
    get displayedRep() { return displayed; },
    get hasContent() { return Boolean(currentSplat || meshes.mesh || meshes.sdf || meshes.pbr); },
    get showsMesh() { return displayed in meshes && meshes[displayed] !== null; },
    get meshList() { return Object.values(meshes).filter(Boolean); },
    hasMesh(kind, url = null) {
      return Boolean(meshes[kind]) && (!url || meshUrls[kind] === url);
    },
    loadSplat,
    loadMesh,
    showRep,
    clearMesh,
    clearAll,
    resize,
    setVisible(vis) {
      this.visible = vis;
      pane.hidden = !vis;
      if (vis) requestAnimationFrame(() => this.resize());
    },
  };

  // WebGL context loss & recovery
  canvas.addEventListener("webglcontextlost", (e) => {
    e.preventDefault();
    viewer.contextLost = true;
    showToast("WebGL context lost — attempting to restore…");
  });

  canvas.addEventListener("webglcontextrestored", async () => {
    viewer.contextLost = false;
    // Discard PMREM cache tied to the previous WebGL context
    const pmremEntry = lightingEditor.perRenderer?.get(renderer);
    if (pmremEntry) {
      try { pmremEntry.target?.dispose?.(); } catch {}
      try { pmremEntry.pmrem?.dispose?.(); } catch {}
      lightingEditor.perRenderer.delete(renderer);
    }
    viewer.resize();

    // Reload active server-backed asset so Spark/Three GPU buffers re-initialize cleanly
    const rec = state.results.get(modelInfo.model_id);
    if (rec) {
      const prevRep = displayed;
      const splatHref = rec.spzUrl || rec.plyUrl;
      if (splatHref) {
        try {
          await loadSplat({ url: new URL(splatHref, window.location.href).href });
        } catch (err) {
          console.warn("Failed to reload splat after context restore:", err);
        }
      }
      if ((prevRep === "sdf" || prevRep === "pbr") && rec[prevRep]?.glbUrl) {
        try {
          const url = new URL(rec[prevRep].glbUrl, window.location.href).href;
          clearMesh(prevRep);
          await loadMesh(url, prevRep);
        } catch (err) {
          console.warn("Failed to reload mesh after context restore:", err);
        }
      }
    }
    showToast("3D view restored");
  });

  controls.addEventListener("change", () => syncCameras(viewer));
  return viewer;
}

// ============================================================================
// Render Loop (paused automatically when tab is hidden)
// ============================================================================
let lastCamKey = "";
let rafId = null;
const _camDir = new THREE.Vector3();

function scheduleAnimate() {
  if (rafId !== null || document.hidden) return;
  rafId = requestAnimationFrame(animate);
}

function stopAnimate() {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}

function animate() {
  rafId = null;
  if (document.hidden) return;
  rafId = requestAnimationFrame(animate);
  if (state.pauseRender) return;

  lightingEditor.update();

  for (const v of state.viewers.values()) {
    if (!v.visible || v.contextLost) continue;
    const isMesh = v.showsMesh;
    const isPbr = isMesh && state.meshShading === "pbr";
    v.renderer.toneMapping = isPbr ? THREE.NeutralToneMapping : THREE.NoToneMapping;
    v.renderer.toneMappingExposure = isPbr ? Math.pow(2, lightingEditor.state.exposure) : 1;
    const env = isPbr ? lightingEditor.environmentFor(v.renderer) : null;
    v.scene.environment = env;
    v.scene.background = isPbr && state.envBackground ? env : v.themeBg;
    v.fixedLights.forEach((l) => { l.visible = isMesh && !isPbr; });

    if (isPbr) {
      _camDir.copy(v.camera.position).sub(v.controls.target).normalize();
      const key = `${_camDir.x.toFixed(3)},${_camDir.y.toFixed(3)},${_camDir.z.toFixed(3)}`;
      if (key !== lastCamKey) {
        lastCamKey = key;
        lightingEditor.setCamera([_camDir.x, _camDir.y, _camDir.z]);
      }
    }

    v.controls.update();
    v.renderer.render(v.scene, v.camera);
  }
}

document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    stopAnimate();
  } else {
    scheduleAnimate();
  }
});

scheduleAnimate();

// ============================================================================
// Active Model / Layout Management
// ============================================================================
function getActiveModelIds() {
  if (state.viewMode === "compare") return state.models.map((m) => m.model_id);
  return state.activeModelId ? [state.activeModelId] : [];
}

function updateLayout() {
  const activeIds = new Set(getActiveModelIds());
  dom.viewports.classList.toggle("comparing", state.viewMode === "compare" && state.models.length > 1);
  state.viewers.forEach((v, mid) => v.setVisible(activeIds.has(mid)));

  dom.modelSwitcher.querySelectorAll(".seg-btn").forEach((btn) => {
    if (state.singleSlotSwitching) {
      btn.classList.toggle("active", btn.dataset.modelName === state.activeModelName);
    } else {
      const val = btn.dataset.select;
      const active = state.viewMode === "compare" ? val === "__compare__" : val === state.activeModelId;
      btn.classList.toggle("active", active);
    }
  });

  updateDockState();
}

function updateDockState() {
  const activeIds = getActiveModelIds();
  const hasAnyResult = activeIds.some((id) => state.results.has(id) || state.viewers.get(id)?.hasContent);
  document.body.classList.toggle("has-asset", hasAnyResult);
  dom.emptyState.hidden = hasAnyResult || Boolean(state.preprocessId) || state.busyCount > 0;
  dom.dockWrap.hidden = !(hasAnyResult || state.preprocessId);

  const isMesh = state.activeRep === "sdf" || state.activeRep === "pbr" || activeIds.some((id) => state.viewers.get(id)?.showsMesh);
  dom.lightBtn.hidden = !isMesh;
  dom.lightSep.hidden = !isMesh;
  if (!isMesh) {
    dom.lightingPopover.hidden = true;
    dom.lightBtn.classList.remove("active");
  }

  dom.repSwitcher.querySelectorAll(".seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.rep === state.activeRep);
  });

  syncRegenButtons();

  // Refresh export menu items if open
  if (!dom.exportPopover.hidden) renderExportMenu();
}

// ============================================================================
// Server Initialization (/models + /available-models)
// ============================================================================
async function refreshModelsMetadata() {
  const res = await fetch("/models");
  if (!res.ok) throw new Error(await readErrorMessage(res, "Failed to load models"));
  const data = await res.json();
  state.models = data.models || [];
  state.sdfInfo = data.sdf_mesh || null;
  state.pbrInfo = data.pbr_mesh || null;
  state.firstSplatFormat = data.first_splat_format || "ply";

  state.models.forEach((m) => {
    state.settings.set(m.model_id, {
      steps: m.default_sampling_steps,
      cfg: m.default_cfg_scale,
      mode: m.default_inference_mode,
      solver: m.default_ode_sampling_method,
    });
    const viewer = state.viewers.get(m.model_id);
    if (viewer?.nameEl) viewer.nameEl.textContent = m.display_name;
  });
}

async function initModels() {
  try {
    await refreshModelsMetadata();
    try {
      const availRes = await fetch("/available-models");
      if (availRes.ok) {
        const avail = await availRes.json();
        state.singleSlotSwitching = Boolean(avail.single_slot_switching);
        state.switchableModels = avail.models || [];
        state.activeModelName = avail.active || null;
      }
    } catch {
      state.singleSlotSwitching = false;
    }

    if (!state.models.length) {
      showToast("No models loaded on server");
      return;
    }

    state.activeModelId = state.models[0].model_id;

    // Create viewers per loaded slot
    state.models.forEach((m) => {
      state.viewers.set(m.model_id, createViewer(m));
    });

    // Model switcher: either single-slot hot-swap (memory-safe) or multi-slot compare
    if (state.singleSlotSwitching && state.switchableModels.length > 1) {
      dom.modelSwitcher.hidden = false;
      dom.modelSwitcher.replaceChildren();
      state.switchableModels.forEach((m) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "seg-btn";
        btn.dataset.modelName = m.name;
        btn.textContent = m.label;
        btn.addEventListener("click", () => hotSwapModel(m.name, m.label));
        dom.modelSwitcher.appendChild(btn);
      });
    } else if (state.models.length > 1) {
      dom.modelSwitcher.hidden = false;
      dom.modelSwitcher.replaceChildren();
      state.models.forEach((m) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "seg-btn";
        btn.dataset.select = m.model_id;
        btn.textContent = m.display_name;
        btn.addEventListener("click", () => switchModelView("single", m.model_id));
        dom.modelSwitcher.appendChild(btn);
      });
      const cmp = document.createElement("button");
      cmp.type = "button";
      cmp.className = "seg-btn";
      cmp.dataset.select = "__compare__";
      cmp.textContent = "Compare";
      cmp.addEventListener("click", () => switchModelView("compare", null));
      dom.modelSwitcher.appendChild(cmp);
    }

    // SDF / PBR capabilities
    const hasSdf = Boolean(state.sdfInfo);
    const hasPbr = Boolean(state.pbrInfo);
    dom.repSdfBtn.hidden = !hasSdf;
    dom.repPbrBtn.hidden = !hasPbr;
    dom.pbrSimplifyRow.hidden = !hasPbr;
    dom.pbrHolesRow.hidden = !hasPbr;

    // Mesh cell options
    const cellSources = state.sdfInfo?.cell_sources || state.pbrInfo?.cell_sources || [["finetuned", "Fine-tuned"], ["original", "Original"]];
    dom.optMeshCells.replaceChildren();
    cellSources.forEach((entry) => {
      const [val, label] = Array.isArray(entry) ? entry : [entry, entry];
      const opt = document.createElement("option");
      opt.value = val;
      opt.textContent = label;
      dom.optMeshCells.appendChild(opt);
    });

    initLightingControls(hasPbr);
    buildSamplingControls();
    updateLayout();
  } catch (err) {
    showToast("Server unreachable");
    console.error(err);
  }
}

async function hotSwapModel(modelName, label) {
  if (state.busyCount > 0 || state.switchingModel || state.activeModelName === modelName) return;
  const btns = [...dom.modelSwitcher.querySelectorAll(".seg-btn")];
  const targetBtn = btns.find((b) => b.dataset.modelName === modelName);
  btns.forEach((b) => { b.disabled = true; });
  if (targetBtn) targetBtn.classList.add("loading");

  state.switchingModel = true;
  const myEpoch = beginNewSession();
  const computeToken = beginCompute(true);
  setStatus(`Loading ${label}…`, null);

  let switched = false;
  try {
    const form = new FormData();
    form.append("model_name", modelName);
    const res = await fetch("/switch-model", { method: "POST", body: form });
    if (!res.ok) throw new Error(await readErrorMessage(res, "Model switch failed"));
    state.activeModelName = modelName;
    await refreshModelsMetadata();
    buildSamplingControls();
    updateLayout();
    switched = true;
  } catch (err) {
    showToast(err.message || "Failed to switch model");
  } finally {
    state.switchingModel = false;
    btns.forEach((b) => { b.disabled = false; });
    if (targetBtn) targetBtn.classList.remove("loading");
    if (myEpoch === state.sessionEpoch) setStatus(null);
    endCompute(computeToken);
  }

  // If an image is already loaded, immediately regenerate with the newly loaded model
  if (switched && myEpoch === state.sessionEpoch && (state.preprocessId || state.sourceFile) && state.busyCount === 0) {
    await triggerRegenerate();
  }
}

function buildSamplingControls() {
  dom.modelControlsList.replaceChildren();
  state.models.forEach((m) => {
    const cfg = state.settings.get(m.model_id);
    if (!cfg) return;
    const block = document.createElement("div");
    block.className = "model-block";

    const head = document.createElement("div");
    head.className = "model-block-head";
    head.textContent = m.display_name;

    const stepsRow = document.createElement("div");
    stepsRow.className = "slider-row";
    stepsRow.style.marginTop = "0";
    stepsRow.innerHTML = `
      <span>Steps</span>
      <input type="range" min="1" max="50" step="1" value="${cfg.steps}" data-k="steps" />
      <span class="mono" data-out="steps">${cfg.steps}</span>
    `;

    const cfgRow = document.createElement("div");
    cfgRow.className = "slider-row";
    cfgRow.style.marginTop = "0";
    cfgRow.innerHTML = `
      <span>CFG</span>
      <input type="range" min="1" max="10" step="0.5" value="${cfg.cfg}" data-k="cfg" />
      <span class="mono" data-out="cfg">${cfg.cfg.toFixed(1)}</span>
    `;

    block.append(head, stepsRow, cfgRow);
    block.querySelectorAll("input[type=range]").forEach((inp) => {
      inp.addEventListener("input", () => {
        const k = inp.dataset.k;
        const val = k === "steps" ? parseInt(inp.value, 10) : parseFloat(inp.value);
        cfg[k] = val;
        block.querySelector(`[data-out="${k}"]`).textContent = k === "steps" ? String(val) : val.toFixed(1);
      });
    });
    dom.modelControlsList.appendChild(block);
  });
}

async function switchModelView(mode, modelId) {
  state.viewMode = mode;
  if (modelId) state.activeModelId = modelId;
  updateLayout();

  // If we have an active image and any newly visible slot hasn't generated yet, run it automatically
  if ((state.preprocessId || state.sourceFile) && state.busyCount === 0 && !state.switchingModel) {
    const missing = getActiveModelIds().filter((id) => !state.results.has(id));
    if (missing.length) {
      await generateModels(missing);
    }
  }
}

// ============================================================================
// File Validation, Upload, Preprocess & Generate
// ============================================================================
function getFileExtension(name) {
  const lower = (name || "").toLowerCase();
  const dot = lower.lastIndexOf(".");
  return dot >= 0 ? lower.slice(dot) : "";
}

function validateImageDecodable(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      if (!img.naturalWidth || !img.naturalHeight) {
        reject(new Error("Image appears empty or corrupted"));
      } else {
        resolve();
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Could not read image — file may be unsupported or corrupted"));
    };
    img.src = url;
  });
}

async function handleFile(file) {
  if (!file) return;
  if (state.switchingModel) {
    showToast("Wait for model switch to finish");
    return;
  }

  if (typeof file.size === "number" && file.size === 0) {
    showToast("Selected file is empty");
    return;
  }

  const ext = getFileExtension(file.name);
  const is3D = ASSET_3D_EXTS.includes(ext);

  // Direct local 3D asset inspection (.ply, .spz, .glb, .gltf)
  if (is3D) {
    if (file.size > MAX_3D_BYTES) {
      showToast("3D file is too large (max 500 MB)");
      return;
    }

    const activeId = getActiveModelIds()[0] || state.models[0]?.model_id;
    const viewer = state.viewers.get(activeId);
    if (!viewer) {
      showToast("3D viewer is not ready yet");
      return;
    }

    const myEpoch = beginNewSession();
    state.sourceFile = null;
    state.preprocessId = null;
    state.cutoutDataUrl = null;
    state.activeHistoryId = null;
    state.results.clear();
    setEnvironmentPhoto(null);
    dom.thumbImg.src = "";
    dom.cutoutImg.src = "";
    dom.cutoutPreview.hidden = true;
    state.viewers.forEach((v) => {
      v.clearAll();
      v.timingEl.textContent = "";
    });

    const computeToken = beginCompute(false);
    setStatus(`Loading ${file.name}…`, null);

    let blobUrl = null;
    try {
      if (ext === ".glb" || ext === ".gltf") {
        blobUrl = URL.createObjectURL(file);
        const loaded = await viewer.loadMesh(blobUrl, "mesh");
        if (myEpoch !== state.sessionEpoch) return;
        if (loaded) state.activeRep = "sdf";
      } else {
        const bytes = new Uint8Array(await file.arrayBuffer());
        if (myEpoch !== state.sessionEpoch) return;
        await viewer.loadSplat({ fileBytes: bytes, fileName: file.name });
        if (myEpoch !== state.sessionEpoch) return;
        state.activeRep = "splat";
      }
      renderHistory();
    } catch (err) {
      if (!isAbortError(err)) {
        const hint = ext === ".gltf" ? " (for .gltf with external files, export as .glb)" : "";
        showToast(`Failed to load ${file.name}${hint}`);
        console.error(err);
      }
    } finally {
      if (blobUrl) URL.revokeObjectURL(blobUrl);
      if (myEpoch === state.sessionEpoch) setStatus(null);
      endCompute(computeToken);
      updateDockState();
    }
    return;
  }

  // Validate image file
  if (file.type === "image/svg+xml" || ext === ".svg") {
    showToast("SVG files are not supported — use PNG, JPG, or WebP");
    return;
  }

  const isImage = (file.type && file.type.startsWith("image/")) || IMAGE_EXTS.includes(ext);
  if (!isImage) {
    showToast("Unsupported file type — drop an image or 3D file (.ply, .spz, .glb)");
    return;
  }

  if (file.size > MAX_IMAGE_BYTES) {
    showToast("Image is too large (max 50 MB)");
    return;
  }

  // Verify standard browser-decodable image formats before uploading
  if (!ext || BROWSER_DECODABLE_IMAGE_EXTS.has(ext)) {
    try {
      await validateImageDecodable(file);
    } catch (err) {
      showToast(err.message || "Could not read image");
      return;
    }
  }

  state.activeHistoryId = null;
  state.sourceFile = file;
  await preprocessAndGenerate(true);
}

async function preprocessAndGenerate(runGen = true, { preserveHistoryId = null } = {}) {
  if (!state.sourceFile || state.switchingModel) return;

  const myEpoch = beginNewSession();
  const controller = new AbortController();
  state.pipelineAbort = controller;
  const { signal } = controller;

  const form = new FormData();
  form.append("image", state.sourceFile);
  form.append("remove_bg", dom.optRemoveBg.checked ? "true" : "false");
  form.append("crop", dom.optCrop.checked ? "true" : "false");
  form.append("keep_optical_axis", "true");

  const computeToken = beginCompute(true);
  setStatus("Preparing image…", null);

  let preprocessedOk = false;
  try {
    const res = await fetch("/preprocess", { method: "POST", body: form, signal });
    if (!res.ok) throw new Error(await readErrorMessage(res, "Image preprocessing failed"));
    const data = await res.json();
    if (myEpoch !== state.sessionEpoch || signal.aborted) return;

    state.preprocessId = data.preprocess_id;
    recordPreprocessId(data.preprocess_id);
    state.cutoutDataUrl = "data:image/png;base64," + data.image_base64;
    if (preserveHistoryId) {
      state.activeHistoryId = preserveHistoryId;
    }
    dom.thumbImg.src = state.cutoutDataUrl;
    dom.cutoutImg.src = state.cutoutDataUrl;
    dom.cutoutPreview.hidden = false;
    setEnvironmentPhoto(data.environment_base64 || null);

    // Clear previous results for this new input
    state.results.clear();
    state.activeRep = "splat";
    state.viewers.forEach((v) => {
      v.clearAll();
      v.timingEl.textContent = "";
    });
    updateDockState();
    preprocessedOk = true;
  } catch (err) {
    if (!isAbortError(err)) {
      showToast(err.message || "Failed to process image");
      console.error(err);
    }
  } finally {
    if (state.pipelineAbort === controller) state.pipelineAbort = null;
    if (myEpoch === state.sessionEpoch && (!runGen || !preprocessedOk)) {
      setStatus(null);
    }
    endCompute(computeToken);
  }

  if (preprocessedOk && runGen && myEpoch === state.sessionEpoch) {
    await generateModels(getActiveModelIds(), { epoch: myEpoch, retriedPreprocess: true });
  }
}

async function generateModels(targetIds, { epoch = null, retriedPreprocess = false } = {}) {
  if (!state.preprocessId || !targetIds.length || state.switchingModel) return;

  const myEpoch = epoch ?? beginNewSession();
  const controller = new AbortController();
  state.pipelineAbort = controller;
  const { signal } = controller;

  const stepsMap = {};
  const cfgMap = {};
  const modeMap = {};
  const solverMap = {};

  targetIds.forEach((id) => {
    const cfg = state.settings.get(id);
    if (!cfg) return;
    stepsMap[id] = cfg.steps;
    cfgMap[id] = cfg.cfg;
    modeMap[id] = cfg.mode;
    solverMap[id] = cfg.solver;
  });

  const form = new FormData();
  form.append("preprocess_id", state.preprocessId);
  form.append("sampling_steps_by_model", JSON.stringify(stepsMap));
  form.append("cfg_scale_by_model", JSON.stringify(cfgMap));
  form.append("inference_mode_by_model", JSON.stringify(modeMap));
  form.append("ode_sampling_method_by_model", JSON.stringify(solverMap));
  form.append("compress_spz", state.firstSplatFormat === "spz" ? "true" : "false");
  form.append("model_ids", targetIds.join(","));

  const usesAppleGpu = targetIds.some((id) => state.models.find((m) => m.model_id === id)?.runs_on_apple_gpu);
  const computeToken = beginCompute(usesAppleGpu);
  setStatus("Generating 3D…", 12);
  const splatReadyPromises = [];
  let completedAny = false;
  let preprocessExpired = false;

  const stepLabels = {
    preprocess: "Encoding…",
    sample: "Generating 3D…",
    sampling: "Generating 3D…",
    decode: "Decoding Gaussians…",
    decoding: "Decoding Gaussians…",
    save: "Finalizing…",
    saving: "Finalizing…",
    compressing: "Saving PLY…",
  };
  const pctMap = {
    preprocess: 20,
    sample: 55,
    sampling: 55,
    decode: 80,
    decoding: 80,
    save: 94,
    saving: 94,
    compressing: 98,
  };

  try {
    const res = await fetch("/generate-stream", { method: "POST", body: form, signal });
    await consumeSSE(res, (ev) => {
      if (myEpoch !== state.sessionEpoch || signal.aborted) return;

      if (ev.type === "error") {
        const msg = ev.message || "Generation failed";
        if (/preprocessed image not found/i.test(msg)) {
          forgetPreprocessId(state.preprocessId);
          preprocessExpired = true;
          return;
        }
        showToast(msg);
        return;
      }

      if (ev.type === "ply_error") {
        showToast(ev.message || "PLY export save failed");
        return;
      }

      if (ev.type === "progress") {
        setStatus(stepLabels[ev.step] || ev.message || "Generating…", pctMap[ev.step] || 50);
      } else if (ev.type === "complete") {
        completedAny = true;
        const mid = ev.model_id;
        const record = {
          resultId: ev.result_id,
          plyUrl: ev.ply_url || null,
          plyFilename: ev.ply_filename || null,
          plySize: ev.ply_size || null,
          spzUrl: ev.has_spz ? ev.spz_url : null,
          spzFilename: ev.has_spz ? ev.spz_filename : null,
          spzSize: ev.has_spz ? ev.spz_size : null,
          totalTime: typeof ev.total_time === "number" ? ev.total_time : null,
          sdf: null,
          pbr: null,
        };
        state.results.set(mid, record);
        const v = state.viewers.get(mid);
        if (v) {
          v.clearMesh("sdf");
          v.clearMesh("pbr");
          const splatHref = ev.has_spz ? ev.spz_url : ev.ply_url;
          if (splatHref) {
            const splatUrl = new URL(splatHref, window.location.href).href;
            splatReadyPromises.push(v.loadSplat({ url: splatUrl }));
          }
          v.timingEl.textContent = typeof ev.total_time === "number" ? `${ev.total_time.toFixed(1)}s` : "";
        }
        state.activeRep = "splat";
      } else if (ev.type === "ply_ready") {
        const rec = state.results.get(ev.model_id);
        if (rec) {
          rec.plyUrl = ev.ply_url;
          rec.plyFilename = ev.ply_filename;
          rec.plySize = ev.ply_size;
        }
      }
    }, signal);

    if (completedAny && myEpoch === state.sessionEpoch) {
      pushHistorySnapshot();
    }
  } catch (err) {
    if (!isAbortError(err)) {
      showToast(err.message || "Generation error");
      console.error(err);
    }
  } finally {
    if (state.pipelineAbort === controller) state.pipelineAbort = null;
    // Resume WebGL rendering first so Spark paints the splat behind the frosted loader before it dissolves
    releaseAppleGpuPause(computeToken);
    if (splatReadyPromises.length && myEpoch === state.sessionEpoch) {
      await Promise.race([
        Promise.allSettled(splatReadyPromises),
        new Promise((r) => setTimeout(r, 2500)),
      ]);
      // Don't block indefinitely on requestAnimationFrame when the tab is hidden
      if (!document.hidden) {
        await Promise.race([
          new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))),
          new Promise((r) => setTimeout(r, 120)),
        ]);
      }
    }
    if (myEpoch === state.sessionEpoch) setStatus(null);
    endCompute(computeToken);
    updateDockState();
  }

  // Transparently re-preprocess and retry once if the backend's 10-item cache evicted this preprocess_id
  if (preprocessExpired && myEpoch === state.sessionEpoch) {
    if (state.sourceFile && !retriedPreprocess) {
      await preprocessAndGenerate(true, { preserveHistoryId: state.activeHistoryId });
    } else {
      showToast("Image cache expired — re-upload the image to regenerate");
    }
  }
}

async function triggerRegenerate() {
  if (state.busyCount > 0 || state.switchingModel) return;
  if (!isPreprocessFresh(state.preprocessId)) {
    if (state.sourceFile) {
      await preprocessAndGenerate(true, { preserveHistoryId: state.activeHistoryId });
    } else {
      syncRegenButtons();
      showToast("Image cache expired — re-upload the image to regenerate");
    }
    return;
  }
  await generateModels(getActiveModelIds());
}

// ============================================================================
// On-demand Mesh Decoding (SDF & PBR) & Representation Switching
// ============================================================================
function invalidateMeshes(kinds) {
  const activeIds = getActiveModelIds();
  const prevActiveRep = state.activeRep;
  let hadCached = false;

  state.results.forEach((rec) => {
    for (const k of kinds) {
      if (rec[k]) {
        rec[k] = null;
        hadCached = true;
      }
    }
  });

  state.viewers.forEach((v) => {
    for (const k of kinds) {
      if (v.hasMesh(k)) {
        v.clearMesh(k);
        hadCached = true;
      }
    }
  });

  // Cancel any in-flight decode of an invalidated representation
  if (state.decodingRep && kinds.includes(state.decodingRep)) {
    state.repEpoch += 1;
    abortControllerSafe(state.meshAbort);
    state.meshAbort = null;
    state.decodingRep = null;
    dom.repSdfBtn.classList.remove("loading");
    dom.repPbrBtn.classList.remove("loading");
    if (!state.pipelineAbort) setStatus(null);
  }

  if (kinds.includes(prevActiveRep)) {
    state.activeRep = "splat";
  }

  if (hadCached) syncActiveHistoryResults();
  updateDockState();

  // If currently viewing one of the invalidated representations, re-decode with the new settings
  const shouldRedecode =
    kinds.includes(prevActiveRep) &&
    !state.switchingModel &&
    !state.pipelineAbort &&
    activeIds.some((id) => state.results.has(id));

  if (shouldRedecode) {
    switchRepresentation(prevActiveRep);
  }
}

async function switchRepresentation(rep) {
  if (state.switchingModel) return;

  if (rep === "splat") {
    const hadMeshDecode = Boolean(state.meshAbort);
    state.repEpoch += 1;
    abortControllerSafe(state.meshAbort);
    state.meshAbort = null;
    state.decodingRep = null;
    dom.repSdfBtn.classList.remove("loading");
    dom.repPbrBtn.classList.remove("loading");
    if (hadMeshDecode && !state.pipelineAbort) setStatus(null);
    state.activeRep = "splat";
    getActiveModelIds().forEach((id) => state.viewers.get(id)?.showRep("splat"));
    updateDockState();
    return;
  }

  const activeIds = getActiveModelIds().filter((id) => state.results.has(id));
  if (!activeIds.length) return;

  // Ignore duplicate click on the rep currently being decoded
  if (state.decodingRep === rep && state.meshAbort && !state.meshAbort.signal.aborted) {
    return;
  }

  // Cancel any previous in-flight mesh decode
  const mySessionEpoch = state.sessionEpoch;
  const myRepEpoch = ++state.repEpoch;
  abortControllerSafe(state.meshAbort);
  const controller = new AbortController();
  state.meshAbort = controller;
  const { signal } = controller;

  dom.repSdfBtn.classList.remove("loading");
  dom.repPbrBtn.classList.remove("loading");
  const btn = rep === "sdf" ? dom.repSdfBtn : dom.repPbrBtn;
  const needDecode = activeIds.filter((id) => !state.results.get(id)?.[rep]);

  const isStale = () => mySessionEpoch !== state.sessionEpoch || myRepEpoch !== state.repEpoch || signal.aborted;

  let computeToken = null;
  try {
    if (needDecode.length) {
      state.decodingRep = rep;
      btn.classList.add("loading");
      computeToken = beginCompute(true);
      setStatus(rep === "sdf" ? "Decoding SDF mesh…" : "Decoding PBR mesh…", null);

      for (const mid of needDecode) {
        if (isStale()) return;
        await decodeMeshForModel(mid, rep, signal);
      }
      if (isStale()) return;
      syncActiveHistoryResults();
    }

    // Release Apple GPU render pause before uploading/rendering the GLB in Three.js
    if (computeToken) releaseAppleGpuPause(computeToken);

    let loadedAny = false;
    for (const mid of activeIds) {
      if (isStale()) return;
      const meshRec = state.results.get(mid)?.[rep];
      const v = state.viewers.get(mid);
      if (!meshRec?.glbUrl || !v) continue;

      const meshUrl = new URL(meshRec.glbUrl, window.location.href).href;
      if (!v.hasMesh(rep, meshUrl)) {
        if (!computeToken) {
          btn.classList.add("loading");
          computeToken = beginCompute(false);
          setStatus(`Loading ${rep.toUpperCase()} mesh…`, null);
        }
        const ok = await v.loadMesh(meshUrl, rep, { show: false });
        if (isStale()) return;
        if (ok) {
          v.showRep(rep);
          loadedAny = true;
        }
      } else {
        v.showRep(rep);
        loadedAny = true;
      }
    }

    if (!isStale() && loadedAny) {
      state.activeRep = rep;
      updateDockState();
    }
  } catch (err) {
    if (!isAbortError(err) && !isStale()) {
      showToast(err.message || `Failed to load ${rep.toUpperCase()} mesh`);
      console.error(err);
    }
  } finally {
    if (state.meshAbort === controller) {
      state.meshAbort = null;
      state.decodingRep = null;
    }
    btn.classList.remove("loading");
    if (mySessionEpoch === state.sessionEpoch && myRepEpoch === state.repEpoch) {
      setStatus(null);
    }
    if (computeToken) endCompute(computeToken);
  }
}

async function decodeMeshForModel(modelId, rep, signal) {
  const rec = state.results.get(modelId);
  if (!rec?.resultId) {
    throw new Error("Mesh decode unavailable for this item — regenerate to decode meshes");
  }

  const form = new FormData();
  form.append("result_id", rec.resultId);
  form.append("model_id", modelId);
  if (dom.optMeshCells.value) form.append("cells", dom.optMeshCells.value);

  const endpoint = rep === "sdf" ? "/decode-sdf-mesh-stream" : "/decode-pbr-mesh-stream";
  if (rep === "sdf") {
    form.append("colour", "gaussians");
  } else {
    const facesVal = dom.optPbrFaces.value;
    form.append("simplify", facesVal === "none" ? "none" : "quadric");
    if (facesVal !== "none") form.append("num_faces", facesVal);
    form.append("with_material", "true");
    form.append("fill_holes", dom.optFillHoles.checked ? "true" : "false");
  }

  const res = await fetch(endpoint, { method: "POST", body: form, signal });
  let decoded = null;

  await consumeSSE(res, (ev) => {
    if (signal?.aborted) return;
    if (ev.type === "error") {
      throw new Error(ev.message || `${rep.toUpperCase()} mesh decode failed`);
    }
    if (ev.type === "progress" && ev.message) {
      setStatus(ev.message, null);
    }
    if (ev.type === "complete") {
      decoded = {
        glbUrl: ev.glb_url,
        glbFilename: ev.glb_filename,
        glbSize: ev.glb_size,
        totalTime: typeof ev.total_time === "number" ? ev.total_time : null,
      };
    }
  }, signal);

  if (signal?.aborted) return;
  if (!decoded?.glbUrl) {
    throw new Error(`${rep.toUpperCase()} mesh decode ended without output`);
  }
  rec[rep] = decoded;
}

// ============================================================================
// Export Menu (PLY, on-demand SPZ, SDF GLB, PBR GLB)
// ============================================================================
function triggerDownload(url, filename) {
  if (!url) return;
  const a = document.createElement("a");
  a.href = url;
  if (filename) a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

function makeExportItem(labelText, metaText) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "export-item";
  const label = document.createElement("span");
  label.textContent = labelText;
  const meta = document.createElement("span");
  meta.className = "export-meta";
  meta.textContent = metaText || "";
  btn.append(label, meta);
  return { btn, meta };
}

function renderExportMenu() {
  dom.exportList.replaceChildren();
  const activeIds = getActiveModelIds().filter((id) => state.results.has(id));
  if (!activeIds.length) return;

  const multi = activeIds.length > 1;
  activeIds.forEach((mid) => {
    const rec = state.results.get(mid);
    const prefix = multi ? `${state.models.find((m) => m.model_id === mid)?.display_name || mid} · ` : "";

    if (rec.plyUrl) {
      const { btn } = makeExportItem(`${prefix}Gaussians (.ply)`, rec.plySize || "");
      btn.addEventListener("click", () => {
        triggerDownload(rec.plyUrl, rec.plyFilename);
        dom.exportPopover.hidden = true;
      });
      dom.exportList.appendChild(btn);
    }

    if (rec.spzUrl || rec.plyFilename) {
      const { btn, meta } = makeExportItem(`${prefix}Gaussians (.spz)`, rec.spzSize || "compress");
      btn.addEventListener("click", async () => {
        const myEpoch = state.sessionEpoch;
        if (!rec.spzUrl) {
          btn.disabled = true;
          meta.textContent = "…";
          try {
            const f = new FormData();
            f.append("ply_filename", rec.plyFilename);
            const r = await fetch("/compress-spz", { method: "POST", body: f });
            if (!r.ok) throw new Error(await readErrorMessage(r, "SPZ compression failed"));
            const d = await r.json();
            if (!d?.spz_url) throw new Error("SPZ compression returned no file");
            rec.spzUrl = d.spz_url;
            rec.spzFilename = d.spz_filename;
            rec.spzSize = d.spz_size;
            meta.textContent = rec.spzSize || "";
            syncActiveHistoryResults();
          } catch (err) {
            showToast(err.message || "SPZ compression failed");
            meta.textContent = "compress";
            btn.disabled = false;
            return;
          }
          btn.disabled = false;
        }
        if (myEpoch === state.sessionEpoch && rec.spzUrl) {
          triggerDownload(rec.spzUrl, rec.spzFilename);
          dom.exportPopover.hidden = true;
        }
      });
      dom.exportList.appendChild(btn);
    }

    if (state.sdfInfo) {
      const { btn } = makeExportItem(`${prefix}SDF Mesh (.glb)`, rec.sdf?.glbSize || "decode");
      btn.addEventListener("click", async () => {
        const myEpoch = state.sessionEpoch;
        dom.exportPopover.hidden = true;
        if (!state.results.get(mid)?.sdf) await switchRepresentation("sdf");
        if (myEpoch !== state.sessionEpoch) return;
        const latest = state.results.get(mid)?.sdf;
        if (latest?.glbUrl) triggerDownload(latest.glbUrl, latest.glbFilename);
      });
      dom.exportList.appendChild(btn);
    }

    if (state.pbrInfo) {
      const { btn } = makeExportItem(`${prefix}PBR Mesh (.glb)`, rec.pbr?.glbSize || "decode");
      btn.addEventListener("click", async () => {
        const myEpoch = state.sessionEpoch;
        dom.exportPopover.hidden = true;
        if (!state.results.get(mid)?.pbr) await switchRepresentation("pbr");
        if (myEpoch !== state.sessionEpoch) return;
        const latest = state.results.get(mid)?.pbr;
        if (latest?.glbUrl) triggerDownload(latest.glbUrl, latest.glbFilename);
      });
      dom.exportList.appendChild(btn);
    }
  });
}

// ============================================================================
// Session History
// ============================================================================
function cloneResultsMap(resultsMap) {
  const cloned = new Map();
  resultsMap.forEach((rec, mid) => {
    cloned.set(mid, {
      ...rec,
      sdf: rec.sdf ? { ...rec.sdf } : null,
      pbr: rec.pbr ? { ...rec.pbr } : null,
    });
  });
  return cloned;
}

function syncActiveHistoryResults() {
  if (!state.activeHistoryId) return;
  const entry = state.history.find((h) => h.id === state.activeHistoryId);
  if (entry) {
    entry.results = cloneResultsMap(state.results);
    entry.preprocessId = state.preprocessId;
  }
}

function pushHistorySnapshot() {
  if (!state.preprocessId || !state.cutoutDataUrl) return;
  const existing = state.history.find(
    (h) =>
      h.preprocessId === state.preprocessId ||
      (state.activeHistoryId && h.id === state.activeHistoryId)
  );
  if (existing) {
    existing.preprocessId = state.preprocessId;
    existing.thumb = state.cutoutDataUrl;
    existing.envPhotoBase64 = state.envPhotoBase64;
    if (state.sourceFile) existing.sourceFile = state.sourceFile;
    existing.removeBg = dom.optRemoveBg.checked;
    existing.crop = dom.optCrop.checked;
    existing.results = cloneResultsMap(state.results);
    state.activeHistoryId = existing.id;
  } else {
    const entry = {
      id: crypto.randomUUID ? crypto.randomUUID() : String(Date.now()),
      thumb: state.cutoutDataUrl,
      preprocessId: state.preprocessId,
      sourceFile: state.sourceFile,
      removeBg: dom.optRemoveBg.checked,
      crop: dom.optCrop.checked,
      envPhotoBase64: state.envPhotoBase64,
      results: cloneResultsMap(state.results),
    };
    state.history.unshift(entry);
    state.activeHistoryId = entry.id;
  }
  dom.historyBtn.hidden = state.history.length === 0;
  renderHistory();
}

function renderHistory() {
  dom.historyGrid.replaceChildren();
  state.history.forEach((item) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "history-item" + (item.id === state.activeHistoryId ? " active" : "");
    const img = document.createElement("img");
    img.src = item.thumb;
    img.alt = "";
    btn.appendChild(img);
    btn.addEventListener("click", () => restoreHistory(item));
    dom.historyGrid.appendChild(btn);
  });
}

async function restoreHistory(item) {
  if (!item || state.switchingModel) return;

  const myEpoch = beginNewSession();
  setStatus(null);
  state.activeHistoryId = item.id;
  state.preprocessId = item.preprocessId;
  state.sourceFile = item.sourceFile || null;
  state.cutoutDataUrl = item.thumb;
  if (typeof item.removeBg === "boolean") dom.optRemoveBg.checked = item.removeBg;
  if (typeof item.crop === "boolean") dom.optCrop.checked = item.crop;

  dom.thumbImg.src = item.thumb;
  dom.cutoutImg.src = item.thumb;
  dom.cutoutPreview.hidden = false;
  setEnvironmentPhoto(item.envPhotoBase64);

  // Restore deep-cloned results (preserving cached SDF/PBR GLB availability)
  state.results = cloneResultsMap(item.results);
  state.activeRep = "splat";

  const loadPromises = [];
  state.viewers.forEach((v, mid) => {
    // Clear stale splats and SDF/PBR meshes from previous item
    v.clearAll();
    const rec = state.results.get(mid);
    if (rec && (rec.spzUrl || rec.plyUrl)) {
      const url = new URL(rec.spzUrl || rec.plyUrl, window.location.href).href;
      loadPromises.push(v.loadSplat({ url }));
      v.timingEl.textContent = typeof rec.totalTime === "number" ? `${rec.totalTime.toFixed(1)}s` : "";
    } else {
      v.timingEl.textContent = "";
    }
  });

  renderHistory();
  updateDockState();

  if (loadPromises.length) {
    const settled = await Promise.allSettled(loadPromises);
    if (myEpoch !== state.sessionEpoch) return;
    const failed = settled.find((r) => r.status === "rejected");
    if (failed) {
      showToast("Failed to restore 3D asset from history");
      console.error(failed.reason);
    }
  }
}

// ============================================================================
// Event Wiring
// ============================================================================
dom.dropTarget.addEventListener("click", () => dom.fileInput.click());
dom.thumbBtn.addEventListener("click", () => dom.fileInput.click());
dom.fileInput.addEventListener("change", (e) => {
  const f = e.target.files?.[0];
  e.target.value = "";
  if (f) handleFile(f);
});

// Window-wide Drag & Drop
let dragDepth = 0;
function hasDraggedFiles(e) {
  const types = e.dataTransfer?.types;
  return Boolean(types && Array.from(types).includes("Files"));
}
window.addEventListener("dragenter", (e) => {
  if (!hasDraggedFiles(e)) return;
  e.preventDefault();
  dragDepth += 1;
  dom.dragOverlay.classList.add("visible");
});
window.addEventListener("dragover", (e) => {
  if (!hasDraggedFiles(e)) return;
  e.preventDefault();
});
window.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) dom.dragOverlay.classList.remove("visible");
});
window.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0;
  dom.dragOverlay.classList.remove("visible");
  const f = e.dataTransfer?.files?.[0];
  if (f) handleFile(f);
});
window.addEventListener("blur", () => {
  dragDepth = 0;
  dom.dragOverlay.classList.remove("visible");
});

// Clipboard Paste (Cmd+V)
window.addEventListener("paste", (e) => {
  const items = e.clipboardData?.items || [];
  for (const item of items) {
    if (item.type.startsWith("image/")) {
      const f = item.getAsFile();
      if (f) handleFile(f);
      break;
    }
  }
});

// Representation switcher
dom.repSwitcher.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchRepresentation(btn.dataset.rep));
});

// Popovers & Drawers
function closePopovers() {
  dom.lightingPopover.hidden = true;
  dom.exportPopover.hidden = true;
  dom.lightBtn.classList.remove("active");
  dom.exportBtn.classList.remove("active");
}

dom.lightBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  const willOpen = dom.lightingPopover.hidden;
  closePopovers();
  dom.lightingPopover.hidden = !willOpen;
  dom.lightBtn.classList.toggle("active", willOpen);
});

dom.exportBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  const willOpen = dom.exportPopover.hidden;
  closePopovers();
  if (willOpen) renderExportMenu();
  dom.exportPopover.hidden = !willOpen;
  dom.exportBtn.classList.toggle("active", willOpen);
});

document.addEventListener("click", (e) => {
  if (!dom.dockWrap.contains(e.target)) closePopovers();
});

dom.settingsBtn.addEventListener("click", () => {
  const willOpen = dom.settingsDrawer.hidden;
  dom.settingsDrawer.hidden = !willOpen;
  dom.settingsBtn.classList.toggle("active", willOpen);
});
dom.closeSettingsBtn.addEventListener("click", () => {
  dom.settingsDrawer.hidden = true;
  dom.settingsBtn.classList.remove("active");
});

dom.historyBtn.addEventListener("click", () => {
  const willOpen = dom.historyDrawer.hidden;
  dom.historyDrawer.hidden = !willOpen;
  dom.historyBtn.classList.toggle("active", willOpen);
});
dom.closeHistoryBtn.addEventListener("click", () => {
  dom.historyDrawer.hidden = true;
  dom.historyBtn.classList.remove("active");
});

// Re-preprocess when input toggles change
[dom.optRemoveBg, dom.optCrop].forEach((el) => {
  el.addEventListener("change", () => {
    if (state.sourceFile && !state.switchingModel) {
      preprocessAndGenerate(true, { preserveHistoryId: state.activeHistoryId });
    }
  });
});

// Invalidate cached meshes (and re-decode if actively viewing) when mesh controls change
dom.optMeshCells.addEventListener("change", () => invalidateMeshes(["sdf", "pbr"]));
dom.optPbrFaces.addEventListener("change", () => invalidateMeshes(["pbr"]));
dom.optFillHoles.addEventListener("change", () => invalidateMeshes(["pbr"]));

// Regenerate
dom.regenBtn.addEventListener("click", triggerRegenerate);
dom.drawerRegenBtn.addEventListener("click", triggerRegenerate);

// Camera Reset & Fullscreen + Keyboard shortcuts
function recenter() {
  state.viewers.forEach((v) => v.controls.reset());
}
function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen?.();
  else dom.stage.requestFullscreen?.();
}
dom.recenterBtn.addEventListener("click", recenter);
dom.fullscreenBtn.addEventListener("click", toggleFullscreen);

window.addEventListener("keydown", (e) => {
  if (e.target.matches("input, select, textarea")) return;
  if (e.key === "r" || e.key === "R") recenter();
  else if (e.key === "f" || e.key === "F") toggleFullscreen();
  else if (e.key === "Escape") {
    closePopovers();
    dom.settingsDrawer.hidden = true;
    dom.historyDrawer.hidden = true;
    dom.settingsBtn.classList.remove("active");
    dom.historyBtn.classList.remove("active");
  }
});

initModels();
