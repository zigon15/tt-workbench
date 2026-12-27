"""Run non-invasive TT-Sim + NoC A/B captures for ResNet-18 into output/investigation/resnet18_runs."""

import argparse
import json
import time
from pathlib import Path

from profiler.api import ProfileRequest, run_profile

WORKSPACE = Path(__file__).resolve().parents[1]
RUNS_OUT = WORKSPACE / "output/investigation/resnet18_runs"

CONFIGS = {
    f"infer_{size}x{size}_opt{level}": {
        "size": size,
        "backward": "none",
        "optimizations": {"optimization_level": level},
    }
    for size in (32, 64, 224)
    for level in ((0, 1, 2) if size == 32 else (0, 2))
}


def existing_completed(output_dir: Path) -> dict[str, Path]:
    found = {}
    for mf in sorted(output_dir.glob("single/*/manifest.json")):
        try:
            meta = json.loads(mf.read_text())
        except (OSError, ValueError):
            continue
        if meta.get("status") == "completed" and meta.get("name") in CONFIGS:
            found[meta["name"]] = mf.parent
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--targets",
        nargs="+",
        default=list(CONFIGS.keys()),
        choices=list(CONFIGS.keys()),
        help="Capture configurations to run if not already cached.",
    )
    parser.add_argument(
        "--steps", type=int, default=2, help="Measured steps (step 1 is steady-state)."
    )
    parser.add_argument("--timeout", type=int, help="Optional worker limit in seconds")
    args = parser.parse_args()

    RUNS_OUT.mkdir(parents=True, exist_ok=True)
    done = existing_completed(RUNS_OUT)

    for name in args.targets:
        if name in done:
            print(f"[cached] {name} -> {done[name]}")
            continue
        spec = CONFIGS[name]
        print(f"[start]  {name}: {spec}", flush=True)
        t0 = time.monotonic()
        req = ProfileRequest(
            experiment="resnet18",
            backend="ttsim",
            name=name,
            description=f"ResNet-18 investigation {name}",
            seed=7,
            steps=args.steps,
            warmup=0,
            precision="bfloat16",
            tt_mode="metadata",
            noc=True,
            profiler_program_support_count=8000,
            timeout=args.timeout,
            **spec,
        )
        res = run_profile(
            req,
            output=RUNS_OUT,
            allow_dirty=True,
            on_progress=lambda ev: print(f"   {ev}", flush=True),
        )
        dt = time.monotonic() - t0
        print(
            f"[done]   {name}: status={res.status} code={res.code} elapsed={dt:.1f}s path={res.path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
