"""Generate timed TRELLIS text-to-3D outputs. Run with --help for naming options."""

import argparse
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="A chair looking like a avocado.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--name", default="sample", help="Shared filename stem (default: sample)")
    parser.add_argument("--gs-video", help="Gaussian video filename (.mp4)")
    parser.add_argument("--rf-video", help="Radiance field video filename (.mp4)")
    parser.add_argument("--mesh-video", help="Mesh normals video filename (.mp4)")
    parser.add_argument("--glb", help="Textured mesh filename (.glb)")
    parser.add_argument("--ply", help="Gaussian filename (.ply)")
    args = parser.parse_args()

    paths = {
        "gaussian": args.output_dir / (args.gs_video or f"{args.name}_gs.mp4"),
        "radiance_field": args.output_dir / (args.rf_video or f"{args.name}_rf.mp4"),
        "mesh": args.output_dir / (args.mesh_video or f"{args.name}_mesh.mp4"),
        "glb": args.output_dir / (args.glb or f"{args.name}.glb"),
        "ply": args.output_dir / (args.ply or f"{args.name}.ply"),
    }
    if len({path.resolve() for path in paths.values()}) != len(paths):
        parser.error("Each output must have a distinct path.")
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    os.environ["SPCONV_ALGO"] = "native"
    import imageio
    import torch
    from trellis.pipelines import TrellisTextTo3DPipeline
    from trellis.utils import postprocessing_utils, render_utils

    pipeline = TrellisTextTo3DPipeline.from_pretrained("microsoft/TRELLIS-text-xlarge")
    pipeline.cuda()

    # Wait for GPU work at both boundaries to measure only pipeline.run().
    torch.cuda.synchronize()
    start = time.perf_counter()
    outputs = pipeline.run(args.prompt, seed=args.seed)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    print(f"[TIME] Inference: {elapsed:.4f} s", flush=True)

    for asset, channel in [("gaussian", "color"), ("radiance_field", "color"), ("mesh", "normal")]:
        video = render_utils.render_video(outputs[asset][0])[channel]
        imageio.mimsave(str(paths[asset]), video, fps=30)

    glb = postprocessing_utils.to_glb(
        outputs["gaussian"][0], outputs["mesh"][0], simplify=0.95, texture_size=1024
    )
    glb.export(str(paths["glb"]))
    outputs["gaussian"][0].save_ply(str(paths["ply"]))


if __name__ == "__main__":
    main()
