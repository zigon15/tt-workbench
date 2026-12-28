"""Build a benchmark from independent, validated single-frontend campaigns."""

import json

from tt_experiments import MODELS, benchmark_names
from tt_trace.artifacts import WORKSPACE, load
from tt_trace.benchmarks import XLA_MODES

from . import campaign, scheduler
from .api import resolve_job
from .campaign_runner import estimate_history, estimates
from .config import DEFAULT_WORKERS
from .optimizations import OPTIONS

TIERS = ("focus", "tune", "full")
DEFAULT_TIER = "focus"
DEFAULT_TT_MODE = "default"
PRESETS = WORKSPACE / "benchmarks/presets"

# Reference TT-XLA, native backward, Performance executor. See docs/optimisations.md.
TRAINING_LEVELS = {("residual_cnn", 16): 1, ("simple_transformer", 64): 1}


def optimization_level(profile, stack, tt_mode):
    if profile["backward"] == "none":
        return 2
    if stack == "reference" and tt_mode == "default" and profile["backward"] == "native":
        return TRAINING_LEVELS.get((profile["experiment"], profile["size"]), 0)
    return 0


def workloads(tier, mode):
    if tier not in TIERS or mode not in ("default", "inference", "backward", "both"):
        raise ValueError("Unknown benchmark tier or mode")
    if mode == "default":
        mode = "both" if tier == "full" else "backward"
    if tier == "full":
        profiles = [
            {
                "version": 1,
                "experiment": name,
                "size": MODELS[name].sizes[0],
                "backend": "ttsim",
                "backward": "native",
                "warmup": 1,
                "steps": 3,
                "noc": True,
            }
            for name in benchmark_names()
        ]
    else:
        profiles = load(PRESETS / f"{tier}.json")["profiles"]
    # Native training already includes forward. Evaluation is a separate capture.
    if mode == "backward":
        return profiles
    inference = [{**p, "backward": "none"} for p in profiles]
    return inference if mode == "inference" else inference + profiles


def batches(rows, sweep):
    """Only expand supported inference inputs. Preserve coverage of the other models."""
    inference = [p for p in rows if p["backward"] == "none"]
    backward = [p for p in rows if p["backward"] == "native"]
    if sweep == "input":
        vectors = [p for p in inference if MODELS[p["experiment"]].channels is None]
        if vectors:
            yield "inference-vectors", vectors, None
            inference = [p for p in inference if p not in vectors]
    if inference:
        yield "inference", inference, sweep
    if backward:
        yield "backward", backward, None


def stages_for_build(frontend, rows, *, full, sweep, confirm, patches, settings, control):
    stages = []
    confirmations = []
    for phase, profiles, search in batches(rows, sweep):
        key = f"{frontend}-{phase}" + ("-control" if control else "")
        screen = not full and phase != "backward"
        workers = 1 if full else DEFAULT_WORKERS
        config = {
            "version": 1,
            "profiles": [{**p, **settings} for p in profiles],
            "performance_patches": list(patches),
        }
        stage = {"id": key, "screen": screen, "workers": workers, "config": config}
        if search and not control:
            stage["sweeps"] = [search]
        stages.append(stage)
        if screen and confirm:
            confirmations.append({"id": key + "-confirm", "confirm": key, "workers": workers})
    return stages + confirmations


def plan(
    output,
    tier=DEFAULT_TIER,
    *,
    mode="default",
    sweep=None,
    patches=(),
    settings=None,
    confirm=None,
    stack="reference",
    tt_mode=DEFAULT_TT_MODE,
    crank_execution="eager",
):
    """Return frozen inputs and projected suites. No source checkout or device needed."""
    rows = workloads(tier, mode)
    settings = settings or {}
    if settings.keys() - OPTIONS.keys():
        raise ValueError("Expected TT-XLA compiler options")
    if tier == "full" and (sweep or confirm is not None):
        raise ValueError("Full verifies fixed configurations. Screen and confirm in Focus or Tune.")
    if tier != "full" and crank_execution != "eager":
        raise ValueError("TT-Crank execution requires Full")
    if (sweep or confirm is not None) and not any(p["backward"] == "none" for p in rows):
        raise ValueError(
            "Sweeps, screening and confirmation require inference. "
            "Choose --inference-only or --include-inference."
        )
    if confirm is None:
        confirm = bool(sweep)
    if sweep and settings:
        raise ValueError("Choose a compiler sweep or a fixed candidate")
    xla = [
        dict(
            p,
            stack=stack,
            tt_mode=tt_mode,
            optimization_level=optimization_level(p, stack, tt_mode),
            math_fidelity="hifi4",
            fp32_acc=True,
        )
        for p in rows
    ]
    full = tier == "full"
    candidate = stages_for_build(
        "xla",
        xla,
        full=full,
        sweep=sweep,
        confirm=confirm,
        patches=patches,
        settings=settings,
        control=False,
    )
    controls = {}
    if patches or settings:
        # Keep native options matched when isolating a patch. For an unpatched
        # settings experiment, measure the tier defaults first.
        native = {k: v for k, v in settings.items() if patches and not OPTIONS[k].requires_patch}
        standard = stages_for_build(
            "xla",
            xla,
            full=full,
            sweep=sweep,
            confirm=confirm,
            patches=(),
            settings=native,
            control=True,
        )
        controls = {a["id"]: b["id"] for a, b in zip(candidate, standard, strict=True)}
        candidate = standard + candidate
    name = f"Benchmark · {tier.title()}"
    spec, suites = campaign.validate_spec(
        {"version": 1, "name": name, "stages": candidate}, output, PRESETS
    )
    if full:
        crank = [dict(p, frontend="crank", execution=crank_execution) for p in rows]
        group = stages_for_build(
            "crank",
            crank,
            full=True,
            sweep=None,
            confirm=False,
            patches=(),
            settings={},
            control=False,
        )
        other, preview = campaign.validate_spec(
            {"version": 1, "name": name, "stages": group}, output, PRESETS
        )
        spec["stages"].extend(other["stages"])
        suites.update(preview)
    return {**spec, "tier": tier, "controls": controls, "settings": settings}, suites


def preview(output, spec, suites, *, history=None):
    stages = []
    if history is None:
        history = estimate_history(output)
    budget = scheduler.memory_budget()
    for key, data in suites.items():
        profiles = resolve_job(data, output).profiles
        workers = scheduler.worker_count(profiles, data["workers"])
        _, costs = scheduler.work_queue(profiles, workers, budget)
        stages.append(
            {
                "id": key,
                "captures": len(profiles),
                "workers": workers,
                "patches": data.get("performance_patches", []),
                "estimate": estimates(output, profiles, workers, budget=budget, history=history),
                "profiles": [
                    {
                        **p.preset(),
                        "reservation_gib": costs[p.key],
                        "exclusive": scheduler.serial_training(p),
                    }
                    for p in profiles
                ],
            }
        )
    times = [s["estimate"]["seconds"] for s in stages]
    return {
        "tier": spec["tier"],
        "stages": stages,
        "captures": sum(s["captures"] for s in stages),
        "shortlist": any("confirm" in stage for stage in spec["stages"]),
        "seconds": None if None in times else sum(times),
        "memory_budget_gib": budget,
        "settings": spec["settings"],
        "xla_only": bool(spec["controls"] and spec["tier"] == "full"),
    }


def describe(preview):
    def duration(seconds):
        return "unknown" if seconds is None else f"{seconds}s"

    count = str(preview["captures"])
    if preview["shortlist"]:
        count = "up to " + count
    lines = [
        (
            f"{preview['tier'].title()} · {count} captures · "
            f"estimated {duration(preview['seconds'])} · RAM budget {preview['memory_budget_gib']:.1f} GiB"
        )
    ]
    if preview["xla_only"]:
        lines.append("XLA-only changes: Crank runs its standard build for coverage only.")
    if preview["settings"]:
        lines.append(
            "XLA candidate: " + ", ".join(f"{k}={v}" for k, v in preview["settings"].items())
        )
    for stage in preview["stages"]:
        build = ", ".join(stage["patches"]) or "standard"
        estimate = stage["estimate"]
        sample = stage["profiles"][0]
        mode = "training (forward + backward)" if sample["backward"] == "native" else "inference"
        trace = "cycles and NoC" if sample["noc"] else "cycles only"
        lines.append(
            f"{stage['id']} · {stage['captures']} captures · worker cap {stage['workers']} · "
            f"{build} · {duration(estimate['seconds'])} ({estimate['matched']} historical matches)"
        )
        lines.append(
            f"  {mode} · {sample['warmup']} warm-up + {sample['steps']} measured · {trace}"
        )
        for p in stage["profiles"]:
            execution = XLA_MODES[p["tt_mode"]] if p["frontend"] == "xla" else p["execution"]
            lines.append(
                f"  {p['experiment']} {p['size']}{' ' + p['variant'] if 'variant' in p else ''} · {p['stack']} "
                f"{execution} · O{p.get('optimization_level', 0)} · "
                f"{p['reservation_gib']:.2f} GiB" + (" · runs alone" if p["exclusive"] else "")
            )
    return "\n".join(lines)


def dispatch(args):
    from tt_trace.campaigns import status, store_path

    from .campaign_cli import display, launch

    output = args.output.resolve()
    if args.action == "report":
        from .tier_report import report, summary

        result = report(store_path(output, "campaigns", args.id), args.baseline)
        print(json.dumps(result) if args.json else summary(result))
        return 0
    spec, suites = plan(
        output,
        args.tier,
        mode=args.mode or "default",
        sweep=args.compiler_sweep,
        patches=args.patch or [],
        settings={k: v for k, v in vars(args).items() if k in OPTIONS and v is not None},
        confirm=args.confirm,
        stack=args.stack,
        tt_mode=args.tt_mode,
        crank_execution=args.crank_execution,
    )
    if args.action == "validate":
        result = preview(output, spec, suites)
        print(json.dumps(result) if args.json else describe(result))
        return 0
    if args.tier == "full" and args.patch and not args.approve_full:
        raise ValueError("Review the ResNet-18 results and explicitly approve with --approve-full")
    folder = campaign.freeze(spec, suites, output, allow_dirty=args.allow_dirty)
    if not args.json:
        print("Benchmark:", folder.name, flush=True)
    code = launch(folder, allow_dirty=args.allow_dirty, background=args.background, resume=False)
    display(status(folder), args.json)
    return code
