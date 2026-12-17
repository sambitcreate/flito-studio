#!/usr/bin/env python3
"""
Minimal Studio launcher for Apple FLiTo (memory-safe single-model mode).

Wraps ml-flito's official FastAPI backend without modifying the upstream repo:
  - Loads ONE generator at a time by default (`flito_1step`) to stay well within Mac unified memory
  - Exposes `/available-models` and `/switch-model` to cleanly unload + swap between released models
    (flushing Python GC, PyTorch MPS/CUDA cache, and MLX cache, re-syncing mesh pairings, and rolling
    back cleanly on failure)
  - Flushes accelerator caches and bounds disk usage in `ml-flito/results/viewer_assets` and
    `ml-flito/results/tempdir` after streaming inference endpoints finish without buffering SSE
  - Serves the custom minimal studio UI at `/` and preserves Apple's original UI at `/official`
"""

from __future__ import annotations

import os

# Must be set before importing torch so MPS ops without Metal kernels fall back to CPU
# and OpenMP does not oversubscribe threads alongside FlexiCubes/onnxruntime.
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import asyncio
import gc
import runpy
import shutil
import socket
import sys
import threading
import time
import traceback
from urllib.parse import urlparse

import psutil
import torch
import uvicorn
from fastapi import Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

try:
    import mlx.core as mx
except ImportError:
    mx = None

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(ROOT_DIR, "web")
ML_FLITO_DIR = os.path.join(ROOT_DIR, "ml-flito")
DEMO_SCRIPT = os.path.join(ML_FLITO_DIR, "demos", "flito", "fastapi_flito_demo.py")

DEFAULT_PORT = 8000
ASSET_EXTENSIONS = (".ply", ".spz", ".glb")
MIN_PRUNE_AGE_SECONDS = 10.0
STALE_TMP_AGE_SECONDS = 3600.0
POST_STREAM_CLEANUP_PATHS = frozenset(
    {
        "/generate-stream",
        "/decode-sdf-mesh-stream",
        "/decode-pbr-mesh-stream",
        "/compress-spz",
    }
)

SWITCHABLE_MODELS = [
    {"name": "flito_1step", "label": "1-step"},
    {"name": "flito_4step_dmdinit", "label": "4-step"},
]

_switch_lock = threading.Lock()
_cleanup_lock = threading.Lock()
_prune_lock = threading.Lock()
_orig_uvicorn_run = uvicorn.run


def _get_max_viewer_assets() -> int:
    """Maximum number of generated viewer assets (.ply/.spz/.glb) to keep on disk (<=0 disables pruning)."""
    raw = os.environ.get("STUDIO_MAX_VIEWER_ASSETS", "24").strip()
    try:
        return int(raw)
    except ValueError:
        return 24


def _free_accelerator_memory() -> None:
    """Release unused Python, PyTorch (MPS / CUDA), and MLX allocator memory back to the OS."""
    gc.collect()
    if torch.backends.mps.is_available():
        try:
            torch.mps.synchronize()
        except Exception:
            pass
        try:
            torch.mps.empty_cache()
        except Exception:
            pass
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    if mx is not None:
        try:
            if hasattr(mx, "synchronize"):
                mx.synchronize()
        except Exception:
            pass
        try:
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            pass
    gc.collect()


def _rss_gb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024**3)


def _prune_disk_assets(
    assets_dir: str,
    results_dir: str | None = None,
    sdf_state: dict | None = None,
    pbr_state: dict | None = None,
    max_assets: int | None = None,
) -> None:
    """Keep disk usage bounded by retaining only the most recent N viewer assets and temp directories."""
    limit = _get_max_viewer_assets() if max_assets is None else max_assets
    if limit <= 0:
        return

    with _prune_lock:
        now = time.time()
        removed_files = 0
        freed_bytes = 0
        removed_names: set[str] = set()

        if assets_dir and os.path.isdir(assets_dir):
            asset_entries = []
            try:
                with os.scandir(assets_dir) as it:
                    for entry in it:
                        try:
                            if not entry.is_file(follow_symlinks=False):
                                continue
                            lower = entry.name.lower()
                            st = entry.stat(follow_symlinks=False)
                        except OSError:
                            continue

                        if lower.endswith(".tmp"):
                            if (now - st.st_mtime) >= STALE_TMP_AGE_SECONDS:
                                try:
                                    os.unlink(entry.path)
                                except OSError:
                                    pass
                            continue

                        if lower.endswith(ASSET_EXTENSIONS):
                            asset_entries.append((st.st_mtime, st.st_size, entry.name, entry.path))
            except OSError:
                asset_entries = []

            asset_entries.sort(key=lambda item: item[0], reverse=True)
            for mtime, size, name, path in asset_entries[limit:]:
                if (now - mtime) < MIN_PRUNE_AGE_SECONDS:
                    continue
                try:
                    os.unlink(path)
                    removed_files += 1
                    freed_bytes += size
                    removed_names.add(name)
                except OSError:
                    pass

        if removed_names:
            for mesh_state in (sdf_state, pbr_state):
                if not mesh_state:
                    continue
                glbs = mesh_state.get("glbs")
                if glbs is None:
                    continue
                for key, entry in list(glbs.items()):
                    if isinstance(entry, dict) and entry.get("filename") in removed_names:
                        glbs.pop(key, None)

        if results_dir and os.path.isdir(results_dir):
            dir_entries = []
            try:
                with os.scandir(results_dir) as it:
                    for entry in it:
                        try:
                            if not entry.is_dir(follow_symlinks=False):
                                continue
                            st = entry.stat(follow_symlinks=False)
                            dir_entries.append((st.st_mtime, entry.path))
                        except OSError:
                            continue
            except OSError:
                dir_entries = []

            dir_entries.sort(key=lambda item: item[0], reverse=True)
            for mtime, path in dir_entries[limit:]:
                if (now - mtime) < MIN_PRUNE_AGE_SECONDS:
                    continue
                shutil.rmtree(path, ignore_errors=True)

        if removed_files > 0:
            freed_mb = freed_bytes / (1024 * 1024)
            print(
                f"[Studio] Pruned {removed_files} old viewer asset(s) "
                f"(freed {freed_mb:.1f} MB, keeping latest {limit})"
            )


class _PostStreamCleanupMiddleware:
    """Pure ASGI middleware that flushes accelerator caches & prunes old assets after streaming finishes.

    Because this wraps the raw ASGI call without intercepting `send`, Server-Sent Events (SSE)
    stream directly to the browser with zero buffering or latency overhead.
    """

    def __init__(self, app, cleanup_fn):
        self.app = app
        self.cleanup_fn = cleanup_fn

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = (scope.get("path") or "").rstrip("/")
        if path not in POST_STREAM_CLEANUP_PATHS:
            await self.app(scope, receive, send)
            return

        try:
            await self.app(scope, receive, send)
        finally:
            try:
                loop = asyncio.get_running_loop()
                loop.run_in_executor(None, self.cleanup_fn)
            except RuntimeError:
                self.cleanup_fn()


def _patched_uvicorn_run(app, *args, **kwargs):
    # Capture fastapi_flito_demo module globals from caller frame
    demo_globals = sys._getframe(1).f_globals
    demo_args = demo_globals["args"]
    model_slots = demo_globals["model_slots"]
    load_model_slot = demo_globals["load_model_slot"]
    model_menu = demo_globals["model_menu"]
    mesh_tokens = demo_globals["mesh_tokens"]
    mesh_decode_lock = demo_globals["mesh_decode_lock"]
    sdf = demo_globals["sdf"]
    pbr = demo_globals["pbr"]
    sdf_mesh_mod = demo_globals["sdf_mesh"]
    finetuned_voxel_decoders = demo_globals["finetuned_voxel_decoders"]
    assets_dir = demo_globals["ASSETS_DIR"]
    results_dir = demo_globals["RESULTS_DIR"]
    download_dir_root = os.path.abspath(os.path.join("artifacts", "checkpoints"))

    switchable_names = {m["name"] for m in SWITCHABLE_MODELS}

    def _detect_active_name() -> str | None:
        slot = model_slots.get("a")
        if slot is None:
            return None
        candidates = [slot.checkpoint_url]
        if slot.checkpoint_filename:
            candidates.append(slot.checkpoint_filename)
        for candidate in candidates:
            base = os.path.basename(urlparse(candidate).path) or candidate
            for m in SWITCHABLE_MODELS:
                if base == f"{m['name']}.ckpt" or m["name"] in candidate:
                    return m["name"]
        return slot.display_name

    def _get_cached_status() -> dict[str, bool]:
        try:
            urls = {m["name"]: model_menu.resolve_checkpoint(m["name"]) for m in SWITCHABLE_MODELS}
            fetched = model_menu.downloaded(list(urls.values()), download_dir_root=download_dir_root)
            return {name: bool(fetched.get(url, False)) for name, url in urls.items()}
        except Exception:
            return {}

    def _clear_stale_caches() -> None:
        with mesh_tokens["lock"]:
            mesh_tokens["results"].clear()
        sdf["glbs"].clear()
        pbr["glbs"].clear()
        for mesh_state in (sdf, pbr):
            decoder = mesh_state.get("decoder")
            cache = getattr(decoder, "_cache", None)
            if isinstance(cache, list):
                cache.clear()
            elif isinstance(cache, dict):
                cache.clear()

    def _sync_mesh_pairings(slot) -> None:
        """Keep `sdf['pairing']` and `pbr['pairing']` synchronized with the newly loaded slot."""
        mid = slot.model_id
        st_model = slot.st_model
        enc_digest: str | None = None

        def _get_encoder_digest() -> str | None:
            nonlocal enc_digest
            if enc_digest is None and getattr(st_model, "fpoint_encoder", None) is not None:
                enc_digest = sdf_mesh_mod.tensor_digest(st_model.fpoint_encoder.state_dict())
            return enc_digest

        ft_info = finetuned_voxel_decoders.get(demo_args.voxel_decoder_checkpoint_url) or {}
        ft_encoder_digest = ft_info.get("encoder_digest")

        sdf_decoder = sdf.get("decoder")
        if sdf_decoder is not None:
            if getattr(st_model, "mesh_decoder_config", None) is None or slot.checkpoint_filename is None:
                sdf["pairing"][mid] = dict(
                    decoder_id=None, reason="the tokenizer has no mesh decoder", cell_sources=[]
                )
            elif getattr(st_model, "voxel_decoder", None) is None:
                sdf["pairing"][mid] = dict(
                    decoder_id=None, reason="the tokenizer has no voxel decoder", cell_sources=[]
                )
            else:
                try:
                    found = sdf_mesh_mod.mesh_decoder_digest(
                        checkpoint_filename=slot.checkpoint_filename,
                        multi_generator=slot.multi_generator,
                    )
                except KeyError:
                    sdf["pairing"][mid] = dict(
                        decoder_id=None,
                        reason="the checkpoint holds no mesh decoder weights",
                        cell_sources=[],
                    )
                else:
                    decoder_id = f"{found['digest'][:8]}@{slot.device}"
                    if decoder_id not in sdf_decoder.mesh_decoders:
                        own = getattr(st_model, "mesh_decoder", None)
                        if own is None:
                            own = sdf_mesh_mod.load_mesh_decoder(
                                checkpoint_filename=slot.checkpoint_filename,
                                mesh_decoder_config=st_model.mesh_decoder_config,
                                device=slot.device,
                                multi_generator=slot.multi_generator,
                                conv_backend=demo_args.sdf_mesh_conv_backend,
                            )["module"]
                        sdf_decoder.mesh_decoders[decoder_id] = own
                    cell_sources = list(sdf_decoder.cell_sources)
                    if (
                        sdf_decoder.finetuned_voxel_decoder is not None
                        and ft_encoder_digest is not None
                        and _get_encoder_digest() != ft_encoder_digest
                    ):
                        cell_sources = ["original"]
                    sdf["pairing"][mid] = dict(
                        decoder_id=decoder_id,
                        reason=None,
                        cell_sources=cell_sources,
                    )

        pbr_decoder = pbr.get("decoder")
        if pbr_decoder is not None:
            head = pbr_decoder.head
            if getattr(st_model, "voxel_decoder", None) is None:
                pbr["pairing"][mid] = dict(
                    available=False, reason="the tokenizer has no voxel decoder", cell_sources=[]
                )
            else:
                digest = _get_encoder_digest()
                head_digest = head.info.get("encoder_digest")
                if head_digest not in (None, digest):
                    pbr["pairing"][mid] = dict(
                        available=False,
                        reason="the PBR mesh's head was trained on another tokenizer's tokens",
                        cell_sources=[],
                    )
                elif head.requires_latent_coord and not getattr(slot.model, "include_latent_coord", False):
                    pbr["pairing"][mid] = dict(
                        available=False,
                        reason="the PBR mesh's head reads token xyz, which this generator does not output",
                        cell_sources=[],
                    )
                else:
                    finetuned = pbr_decoder.finetuned_voxel_decoder is not None and ft_encoder_digest in (None, digest)
                    pbr["pairing"][mid] = dict(
                        available=True,
                        reason=None,
                        cell_sources=list(pbr_decoder.cell_sources) if finetuned else ["original"],
                    )

    def _post_stream_cleanup() -> None:
        if _switch_lock.locked():
            return
        if not _cleanup_lock.acquire(blocking=False):
            return
        try:
            _free_accelerator_memory()
            _prune_disk_assets(
                assets_dir=assets_dir,
                results_dir=results_dir,
                sdf_state=sdf,
                pbr_state=pbr,
            )
        except Exception:
            traceback.print_exc()
        finally:
            _cleanup_lock.release()

    app.add_middleware(_PostStreamCleanupMiddleware, cleanup_fn=_post_stream_cleanup)
    app.mount("/studio", StaticFiles(directory=WEB_DIR), name="studio")

    original_index = None
    for route in list(app.router.routes):
        if getattr(route, "path", None) == "/" and "GET" in getattr(route, "methods", set()):
            original_index = route.endpoint
            app.router.routes.remove(route)

    if original_index is not None:
        app.add_api_route("/official", original_index, methods=["GET"], response_class=HTMLResponse)

    async def studio_index():
        with open(os.path.join(WEB_DIR, "index.html"), "r", encoding="utf-8") as f:
            return f.read()

    app.add_api_route("/", studio_index, methods=["GET"], response_class=HTMLResponse)

    @app.get("/available-models")
    async def available_models():
        active = _detect_active_name()
        cached_map = _get_cached_status()
        can_switch = len(model_slots) == 1 and "a" in model_slots and active in switchable_names
        models = [{**m, "cached": cached_map.get(m["name"], False)} for m in SWITCHABLE_MODELS]
        return {
            "single_slot_switching": can_switch,
            "active": active,
            "models": models,
            "rss_gb": round(_rss_gb(), 2),
        }

    @app.post("/switch-model")
    def switch_model(model_name: str = Form(...)):
        """Unload slot 'a', free accelerator memory, and load the requested checkpoint with rollback safety."""
        target = next((m for m in SWITCHABLE_MODELS if m["name"] == model_name), None)
        if target is None:
            raise HTTPException(status_code=400, detail=f"Unknown model: {model_name}")

        if len(model_slots) != 1 or "a" not in model_slots:
            raise HTTPException(status_code=400, detail="Hot-switching is only enabled in single-slot mode")

        with _switch_lock:
            if len(model_slots) != 1 or "a" not in model_slots:
                raise HTTPException(status_code=400, detail="Hot-switching is only enabled in single-slot mode")

            if _detect_active_name() == model_name:
                return {"switched": False, "active": model_name, "rss_gb": round(_rss_gb(), 2)}

            checkpoint_url = model_menu.resolve_checkpoint(target["name"])

            # Pre-fetch uncached checkpoints BEFORE unloading the active model so network errors
            # leave the running model completely untouched and zero GPU/RAM is wasted.
            is_cached = False
            try:
                is_cached = bool(
                    model_menu.downloaded([checkpoint_url], download_dir_root=download_dir_root).get(
                        checkpoint_url, False
                    )
                )
            except Exception:
                is_cached = False

            if not is_cached:
                try:
                    size_gb = model_menu.model_by_name(target["name"]).get("size_gb")
                except KeyError:
                    size_gb = None
                size_note = f" (~{size_gb:.1f} GB)" if size_gb else ""
                print(
                    f"\n[Studio] Checkpoint '{target['name']}' is not cached locally yet{size_note}. "
                    "Downloading before switching..."
                )
                try:
                    from lito.eval_scripts import st_model_utils

                    st_model_utils.fetch_checkpoint(
                        checkpoint_url=checkpoint_url,
                        download_dir_root=download_dir_root,
                    )
                except Exception as dl_err:
                    traceback.print_exc()
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            f"Failed to download '{target['name']}': {type(dl_err).__name__}: {dl_err}. "
                            "Previous model remains active."
                        ),
                    ) from dl_err

            # Serialize with mesh decoding so slot 'a' is never unloaded mid-decode.
            with mesh_decode_lock:
                old_slot = model_slots["a"]
                prev_info = {
                    "checkpoint_url": old_slot.checkpoint_url,
                    "device": old_slot.device,
                    "multi_sampler": old_slot.multi_sampler,
                    "display_name": old_slot.display_name,
                    "cond_px": old_slot.cond_px,
                }

                print(f"\n[Studio] Unloading {old_slot.display_name} (RSS {_rss_gb():.2f} GB)...")
                model_slots.pop("a", None)
                del old_slot
                _clear_stale_caches()
                _free_accelerator_memory()
                print(f"[Studio] Freed memory (RSS {_rss_gb():.2f} GB). Loading {target['name']}...")

                try:
                    new_slot = load_model_slot(
                        model_id="a",
                        checkpoint_url=checkpoint_url,
                        device=prev_info["device"],
                        gs_decoder_backend_arg=demo_args.gs_decoder_backend,
                        dino_backend_arg=demo_args.dino_backend,
                        download_dir_root=download_dir_root,
                        multi_sampler=None,
                        name=target["label"],
                    )
                    if demo_args.img_resolution:
                        new_slot.cond_px = int(demo_args.img_resolution)
                    model_slots["a"] = new_slot
                    _sync_mesh_pairings(new_slot)
                    _free_accelerator_memory()
                    print(f"[Studio] Active model: {target['label']} (RSS {_rss_gb():.2f} GB)")
                    return {
                        "switched": True,
                        "active": model_name,
                        "rss_gb": round(_rss_gb(), 2),
                    }
                except Exception as load_err:
                    traceback.print_exc()
                    print(
                        f"[Studio] Failed to load '{target['name']}': {load_err}. "
                        f"Rolling back to {prev_info['display_name']}..."
                    )
                    model_slots.pop("a", None)
                    _free_accelerator_memory()
                    rolled_back = False
                    try:
                        restored_slot = load_model_slot(
                            model_id="a",
                            checkpoint_url=prev_info["checkpoint_url"],
                            device=prev_info["device"],
                            gs_decoder_backend_arg=demo_args.gs_decoder_backend,
                            dino_backend_arg=demo_args.dino_backend,
                            download_dir_root=download_dir_root,
                            multi_sampler=prev_info["multi_sampler"],
                            name=prev_info["display_name"],
                        )
                        restored_slot.cond_px = prev_info["cond_px"]
                        model_slots["a"] = restored_slot
                        _sync_mesh_pairings(restored_slot)
                        _free_accelerator_memory()
                        rolled_back = True
                        print(f"[Studio] Rolled back to {prev_info['display_name']} (RSS {_rss_gb():.2f} GB)")
                    except Exception as rb_err:
                        traceback.print_exc()
                        print(f"[Studio] Rollback also failed: {rb_err}")

                    suffix = (
                        f"Rolled back to {prev_info['display_name']}."
                        if rolled_back
                        else "Rollback failed; please restart the server."
                    )
                    raise HTTPException(
                        status_code=500,
                        detail=f"Failed to load '{target['name']}': {type(load_err).__name__}: {load_err}. {suffix}",
                    ) from load_err

    _prune_disk_assets(assets_dir=assets_dir, results_dir=results_dir, sdf_state=sdf, pbr_state=pbr)
    _free_accelerator_memory()
    print(f"[Studio] Memory-safe server ready (RSS {_rss_gb():.2f} GB)")
    return _orig_uvicorn_run(app, *args, **kwargs)


uvicorn.run = _patched_uvicorn_run


def _has_flag(argv: list[str], flag: str) -> bool:
    prefix = flag + "="
    return any(arg == flag or arg.startswith(prefix) for arg in argv)


def _resolve_local_path_args(argv: list[str]) -> list[str]:
    """Resolve relative local file paths in path-accepting flags before chdir into ml-flito."""
    multi_path_flags = {"--checkpoint_url"}
    single_path_flags = {"--voxel_decoder_checkpoint_url", "--pbr_mesh_head_checkpoint_url"}
    caller_cwd = os.environ.get("STUDIO_CALLER_CWD") or os.getcwd()

    def _maybe_abspath(val: str) -> str:
        if val.startswith(("http://", "https://")) or os.path.isabs(val):
            return val
        caller_candidate = os.path.join(caller_cwd, val)
        if os.path.isfile(caller_candidate):
            return os.path.abspath(caller_candidate)
        if os.path.isfile(val):
            return os.path.abspath(val)
        return val

    resolved: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in multi_path_flags:
            resolved.append(arg)
            i += 1
            while i < len(argv) and not argv[i].startswith("-"):
                resolved.append(_maybe_abspath(argv[i]))
                i += 1
            continue
        if arg in single_path_flags and i + 1 < len(argv):
            resolved.append(arg)
            resolved.append(_maybe_abspath(argv[i + 1]))
            i += 2
            continue
        matched_eq = False
        for flag in multi_path_flags | single_path_flags:
            prefix = flag + "="
            if arg.startswith(prefix):
                resolved.append(prefix + _maybe_abspath(arg[len(prefix) :]))
                matched_eq = True
                break
        if matched_eq:
            i += 1
            continue
        resolved.append(arg)
        i += 1
    return resolved


def _extract_port(argv: list[str], default: int = DEFAULT_PORT) -> int | None:
    port: int | None = default
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--port" and i + 1 < len(argv):
            try:
                port = int(argv[i + 1])
            except ValueError:
                return None
            i += 2
            continue
        if arg.startswith("--port="):
            try:
                port = int(arg.split("=", 1)[1])
            except ValueError:
                return None
        i += 1
    return port


def _ensure_port_available(port: int) -> None:
    """Fail fast before loading multi-GB checkpoints if the target port is already bound."""
    if not (1 <= port <= 65535):
        sys.exit(f"[Studio] Error: invalid port {port} (expected 1-65535).")

    for host in ("0.0.0.0", "127.0.0.1"):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
        except OSError:
            alt_port = port + 1 if port < 65535 else DEFAULT_PORT + 1
            sys.exit(
                f"[Studio] Error: Port {port} is already in use.\n"
                f"Stop the process using port {port} or start on another port: --port {alt_port}"
            )
        finally:
            sock.close()


def _build_demo_argv(raw_args: list[str]) -> list[str]:
    """Merge FLiTo Studio's memory-safe defaults with user CLI flags without clobbering overrides."""
    if any(arg in ("-h", "--help") for arg in raw_args):
        print(
            "FLiTo Studio Launcher\n"
            "  --lite                 Skip PBR mesh decoders (~2.2 GB less RAM)\n"
            "  STUDIO_MAX_VIEWER_ASSETS=N  Keep latest N generated viewer assets on disk (default: 24, 0=unlimited)\n"
            "  Defaults: --port 8000 --checkpoint_url flito_1step --enable_pbr_mesh "
            "--no_sdf_mesh_warmup --no_pbr_mesh_warmup\n"
            "  All flags below from Apple's ml-flito demo are also supported:\n"
        )
        return [DEMO_SCRIPT] + [a for a in raw_args if a != "--lite"]

    lite_mode = "--lite" in raw_args
    user_args = [a for a in raw_args if a != "--lite"]

    defaults: list[str] = []
    if not _has_flag(user_args, "--port"):
        defaults.extend(["--port", str(DEFAULT_PORT)])

    if not _has_flag(user_args, "--checkpoint_url"):
        defaults.extend(["--checkpoint_url", "flito_1step"])
        if not _has_flag(user_args, "--name"):
            defaults.extend(["--name", "1-step"])

    if not _has_flag(user_args, "--no_sdf_mesh_warmup"):
        defaults.append("--no_sdf_mesh_warmup")

    if not lite_mode:
        if not _has_flag(user_args, "--enable_pbr_mesh"):
            defaults.append("--enable_pbr_mesh")
        if not _has_flag(user_args, "--no_pbr_mesh_warmup"):
            defaults.append("--no_pbr_mesh_warmup")

    return [DEMO_SCRIPT] + defaults + user_args


if __name__ == "__main__":
    if not os.path.isfile(DEMO_SCRIPT):
        sys.exit(
            f"[Studio] Error: Apple's ml-flito backend was not found at {DEMO_SCRIPT}.\n"
            f"Clone it into {ML_FLITO_DIR}:\n"
            f"  git clone https://github.com/apple-aiml-research/ml-flito.git \"{ML_FLITO_DIR}\""
        )
    if not os.path.isdir(WEB_DIR):
        sys.exit(f"[Studio] Error: Studio web assets directory not found at {WEB_DIR}.")

    resolved_args = _resolve_local_path_args(sys.argv[1:])
    demo_argv = _build_demo_argv(resolved_args)

    if not any(arg in ("-h", "--help") for arg in demo_argv[1:]):
        target_port = _extract_port(demo_argv[1:], default=DEFAULT_PORT)
        if target_port is not None:
            _ensure_port_available(target_port)

    os.chdir(ML_FLITO_DIR)
    sys.argv = demo_argv
    runpy.run_path(DEMO_SCRIPT, run_name="__main__")
