#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ML_FLITO_DIR="$ROOT_DIR/ml-flito"
STUDIO_SCRIPT="$ROOT_DIR/studio.py"

# Ensure common user-local Pixi install paths are searchable.
case ":$PATH:" in
  *":$HOME/.pixi/bin:"*) ;;
  *) export PATH="$HOME/.pixi/bin:$PATH" ;;
esac

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

OS="$(uname -s)"
ARCH="$(uname -m)"

if [ "$OS" = "Darwin" ]; then
  export PYTORCH_ENABLE_MPS_FALLBACK=1
  if [ "$ARCH" != "arm64" ]; then
    echo "[Studio] Warning: macOS $ARCH detected. Apple Silicon (arm64) is required for MLX/MPS acceleration." >&2
  fi
elif [ "$OS" = "Linux" ]; then
  export PYTORCH_ENABLE_MPS_FALLBACK=1
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)"
    if [ -n "$GPU_NAME" ]; then
      echo "[Studio] Platform: Linux ($ARCH) · NVIDIA GPU: $GPU_NAME"
    else
      echo "[Studio] Warning: nvidia-smi found but no active NVIDIA GPU was detected; falling back to CPU." >&2
    fi
  else
    echo "[Studio] Warning: No NVIDIA GPU detected (nvidia-smi not found); CPU inference will be slow." >&2
  fi
else
  echo "[Studio] Warning: Unrecognized OS '$OS' ($ARCH); attempting to launch anyway." >&2
fi

if [ ! -f "$STUDIO_SCRIPT" ]; then
  echo "[Studio] Error: studio.py not found at $STUDIO_SCRIPT" >&2
  exit 1
fi

if [ ! -d "$ML_FLITO_DIR" ] || [ ! -f "$ML_FLITO_DIR/demos/flito/fastapi_flito_demo.py" ]; then
  cat >&2 <<EOF
[Studio] Error: Apple's ml-flito repository was not found at:
  $ML_FLITO_DIR

Clone it alongside studio.py and run the one-time setup:
  git clone https://github.com/apple-aiml-research/ml-flito.git "$ML_FLITO_DIR"
  cd "$ML_FLITO_DIR"
  pixi install -e infer
  pixi run -e infer post-install
EOF
  exit 1
fi

if ! command -v pixi >/dev/null 2>&1; then
  cat >&2 <<EOF
[Studio] Error: 'pixi' is not installed or not found on PATH (checked \$HOME/.pixi/bin).

Install Pixi first:
  curl -fsSL https://pixi.sh/install.sh | bash

Then restart your shell and run the one-time ml-flito setup:
  cd "$ML_FLITO_DIR"
  pixi install -e infer
  pixi run -e infer post-install
EOF
  exit 1
fi

# Resolve Pixi environment: explicit PIXI_ENV > installed 'infer' > installed 'default'.
if [ -n "${PIXI_ENV:-}" ]; then
  if [ ! -d "$ML_FLITO_DIR/.pixi/envs/$PIXI_ENV" ]; then
    cat >&2 <<EOF
[Studio] Error: Requested Pixi environment '$PIXI_ENV' is not installed in $ML_FLITO_DIR/.pixi/envs/.
Install it first:
  cd "$ML_FLITO_DIR" && pixi install -e "$PIXI_ENV" && pixi run -e "$PIXI_ENV" post-install
EOF
    exit 1
  fi
elif [ -d "$ML_FLITO_DIR/.pixi/envs/infer" ]; then
  PIXI_ENV="infer"
elif [ -d "$ML_FLITO_DIR/.pixi/envs/default" ]; then
  PIXI_ENV="default"
  echo "[Studio] Pixi 'infer' env not found; falling back to 'default' environment."
else
  cat >&2 <<EOF
[Studio] Error: No installed Pixi environment found in $ML_FLITO_DIR/.pixi/envs/.

Run the one-time environment setup first:
  cd "$ML_FLITO_DIR"
  pixi install -e infer
  pixi run -e infer post-install
EOF
  if [ "$OS" = "Darwin" ]; then
    echo "  # Optional (faster SDF & PBR meshes on Apple Silicon): pixi run -e infer setup_mtlgemm" >&2
  elif [ "$OS" = "Linux" ]; then
    echo "  # Optional (required for --enable_pbr_mesh on CUDA): pixi run -e infer setup_pbr_mesh" >&2
  fi
  exit 1
fi

# Inspect CLI arguments for --help and --port without modifying passthrough args.
SHOW_HELP=0
PORT=8000
EXPECT_PORT=0
for arg in "$@"; do
  if [ "$EXPECT_PORT" -eq 1 ]; then
    PORT="$arg"
    EXPECT_PORT=0
    continue
  fi
  case "$arg" in
    -h|--help)
      SHOW_HELP=1
      ;;
    --port)
      EXPECT_PORT=1
      ;;
    --port=*)
      PORT="${arg#--port=}"
      ;;
  esac
done

if [ "$SHOW_HELP" -eq 0 ]; then
  if [ "$EXPECT_PORT" -eq 1 ]; then
    echo "[Studio] Error: --port requires a port number (e.g. ./start.sh --port 8001)." >&2
    exit 1
  fi
  case "$PORT" in
    ''|*[!0-9]*)
      echo "[Studio] Error: Invalid port '$PORT' (expected an integer between 1 and 65535)." >&2
      exit 1
      ;;
  esac
  if [ "$PORT" -lt 1 ] || [ "$PORT" -gt 65535 ]; then
    echo "[Studio] Error: Invalid port '$PORT' (expected an integer between 1 and 65535)." >&2
    exit 1
  fi

  check_port_in_use() {
    local target_port="$1"
    local proc_info=""
    local in_use=0

    if command -v lsof >/dev/null 2>&1; then
      proc_info="$(lsof -nP -iTCP:"$target_port" -sTCP:LISTEN 2>/dev/null | awk 'NR==2 {print $1 " (PID " $2 ")"}' || true)"
      if [ -n "$proc_info" ]; then
        in_use=1
      fi
    elif command -v ss >/dev/null 2>&1; then
      proc_info="$(ss -ltnpH "sport = :$target_port" 2>/dev/null | head -n 1 || true)"
      if [ -n "$proc_info" ]; then
        in_use=1
      fi
    fi

    # Fallback socket bind check catches listeners owned by other users or environments without lsof/ss.
    if [ "$in_use" -eq 0 ] && command -v python3 >/dev/null 2>&1; then
      if ! python3 -c "
import socket, sys
port = int(sys.argv[1])
for host in ('0.0.0.0', '127.0.0.1'):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
    except OSError:
        sys.exit(1)
    finally:
        s.close()
" "$target_port" 2>/dev/null; then
        in_use=1
      fi
    fi

    if [ "$in_use" -eq 1 ]; then
      local alt_port=$((target_port + 1))
      if [ "$alt_port" -gt 65535 ]; then
        alt_port=8001
      fi
      if [ -n "$proc_info" ]; then
        echo "[Studio] Error: Port $target_port is already in use by $proc_info." >&2
      else
        echo "[Studio] Error: Port $target_port is already in use." >&2
      fi
      echo "Stop the existing server or start on another port:" >&2
      echo "  ./start.sh --port $alt_port" >&2
      exit 1
    fi
  }

  check_port_in_use "$PORT"
fi

export STUDIO_CALLER_CWD="$PWD"
cd "$ML_FLITO_DIR"
exec pixi run -e "$PIXI_ENV" python "$STUDIO_SCRIPT" "$@"
