#!/usr/bin/env bash
# Run from the TRELLIS checkout on the cluster.
set -euo pipefail

singularity exec --nv --cleanenv \
    --env PYTHONNOUSERSITE=1 \
    --env ATTN_BACKEND=flash-attn \
    --env SPCONV_ALGO=native \
    "${TRELLIS_IMAGE:-$HOME/images/trellis.sif}" \
    bash -ec '
        venv="$HOME/.cache/trellis/text-4.46.3"
        if [[ ! -f "$venv/.ready" ]]; then
            /opt/conda/bin/python -m venv --system-site-packages "$venv"
            "$venv/bin/python" -m pip install "transformers==4.46.3"
        fi
        "$venv/bin/python" -c "import torch, transformers
from transformers import AutoTokenizer, CLIPTextModel
print(torch.__version__, transformers.__version__, CLIPTextModel.__module__)
assert CLIPTextModel.__module__.startswith(\"transformers.models.clip.\")"
        touch "$venv/.ready"
        exec "$venv/bin/python" example_text_time.py "$@"
    ' trellis-text "$@"
