"""Build a benchmark from independent, validated single-frontend campaigns."""

import json

from tt_experiments import MODELS, benchmark_names
from tt_trace.artifacts import WORKSPACE, load
from tt_trace.benchmarks import XLA_MODES
from tt_trace.campaigns import benchmark_frontend

from . import campaign, scheduler, workspace
from .api import resolve_job
from .campaign_runner import estimate_history, estimates, shared_estimate
from .config import DEFAULT_WORKERS
from .optimizations import OPTIONS
from .sweeps import SWEEPS

TIERS = ("focus", "tune", "full")
FRONTEND_LABELS = {"xla": "TT-XLA", "crank": "TT-Crank", "both": "TT-XLA and TT-Crank"}
DEFAULT_TIER = "focus"
DEFAULT_TT_MODE = "default"
PRESETS = WORKSPACE / "benchmarks/presets"

# Models supply the workloads; one compiler configuration applies to the entire tier.
XLA_DEFAULTS = {"optimization_level": 1, "math_fidelity": "hifi4", "fp32_acc": True}
TIER_SWEEPS = tuple(s for s in SWEEPS if s != "input")


def workloads(tier, mode):
    if tier not in TIERS or mode not in ("default", "inference", "backward", "both"):
        raise ValueError("Unknown benchmark tier or mode")
    if mode == "default":
        mode = "both" if tier == "full" else "backward"
    if tier == "full":
        if mode != "both":
            raise ValueError(
                "Full always runs inference and native training. Use Focus or Tune for one mode."
            )
        profiles = [
            {
                "version": 1,
                "experiment": name,
                "size": MODELS[name].sizes[0],
                "backend": "ttsim",
                "backward": "native",
                "warmup": 0,
                "steps": 1,
                "device_timing": True,
                "noc": False,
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
    """A named inference search keeps its required level on both builds."""
    inference = [p for p in rows if p["backward"] == "none"]
    backward = [p for p in rows if p["backward"] == "native"]
    if inference:
        if sweep in ("tuning", "combined", "convolution"):
            inference = [{**p, "optimization_level": 2} for p in inference]
        yield "inference", inference, sweep
    if backward:
        yield "backward", backward, None


def stages_for_build(frontend, rows, *, full, workers, sweep, confirm, patches, settings, control):
    stages = []
    confirmations = []
    for phase, profiles, search in batches(rows, sweep):
        key = f"{frontend}-{phase}" + ("-control" if control else "")
        screen = not full and phase != "backward"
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
    frontend=None,
    workers=None,
    overlap=False,
    async_reports=False,
    sweep=None,
    patches=(),
    settings=None,
    confirm=None,
    crank_patches=(),
    tt_mode=None,
    crank_execution=None,
    crank_optimization_level=None,
):
    """Return frozen inputs and projected suites. No source checkout or device needed."""
    rows = workloads(tier, mode)
    full = tier == "full"
    if async_reports and not overlap:
        raise ValueError("--async-reports requires --overlap")
    if frontend is None:
        frontend = "both" if full else "xla"
    if frontend not in FRONTEND_LABELS:
        raise ValueError("Choose xla, crank or both")
    if not full and frontend != "xla":
        raise ValueError("Focus and Tune support only TT-XLA. Choose Full for TT-Crank.")
    if frontend == "xla" and crank_execution is not None:
        raise ValueError("--crank-execution requires a benchmark that includes TT-Crank")
    if crank_optimization_level is not None and (
        frontend == "xla" or crank_execution not in ("regional", "compiled")
    ):
        raise ValueError("--crank-optimization-level requires compiled or regional TT-Crank")
    if frontend == "xla" and crank_patches:
        raise ValueError("--crank-patch requires TT-Crank")
    if frontend == "crank":
        if patches and crank_patches:
            raise ValueError("Use one ordered patch list for TT-Crank")
        crank_patches = crank_patches or patches
        if overlap:
            raise ValueError("Overlap requires TT-XLA")
        if settings or tt_mode is not None:
            raise ValueError(
                "XLA settings and --tt-mode require TT-XLA. "
                "Use --crank-optimization-level for TT-Crank."
            )
        if workers not in (None, 1):
            raise ValueError("TT-Crank runs with one worker")
    settings = settings or {}
    if settings.keys() - OPTIONS.keys():
        raise ValueError("Expected TT-XLA compiler options")
    if full and (sweep or confirm is not None):
        raise ValueError("Full verifies fixed configurations. Screen and confirm in Focus or Tune.")
    if (sweep or confirm is not None) and not any(p["backward"] == "none" for p in rows):
        raise ValueError(
            "Sweeps, screening and confirmation require inference. "
            "Choose --inference-only or --include-inference."
        )
    if confirm is None:
        confirm = bool(sweep)
    if sweep and settings:
        raise ValueError("Choose a compiler sweep or a fixed candidate")
    if sweep == "input":
        raise ValueError("Use an image-only custom suite for the NHWC input sweep")
    groups = []
    controls = {}
    if frontend != "crank":
        xla = [dict(p, tt_mode=tt_mode or DEFAULT_TT_MODE, **XLA_DEFAULTS) for p in rows]
        workers = DEFAULT_WORKERS if workers is None else workers
        candidate = stages_for_build(
            "xla",
            xla,
            full=full,
            workers=workers,
            sweep=sweep,
            confirm=confirm,
            patches=patches,
            settings=settings,
            control=False,
        )
        if patches or settings:
            # Match native settings for patch comparisons. Otherwise use tier defaults.
            native = {
                k: v for k, v in settings.items() if patches and not OPTIONS[k].requires_patch
            }
            standard = stages_for_build(
                "xla",
                xla,
                full=full,
                workers=workers,
                sweep=sweep,
                confirm=confirm,
                patches=(),
                settings=native,
                control=True,
            )
            controls = {a["id"]: b["id"] for a, b in zip(candidate, standard, strict=True)}
            candidate = standard + candidate
        groups.append(candidate)
    if frontend != "xla":
        crank = [dict(p, frontend="crank", execution=crank_execution or "eager") for p in rows]
        if crank_optimization_level is not None:
            for profile in crank:
                profile["optimization_level"] = crank_optimization_level
        group = stages_for_build(
            "crank",
            crank,
            full=True,
            workers=1,
            sweep=None,
            confirm=False,
            patches=crank_patches,
            settings={},
            control=False,
        )
        if crank_patches:
            standard = stages_for_build(
                "crank",
                crank,
                full=True,
                workers=1,
                sweep=None,
                confirm=False,
                patches=(),
                settings={},
                control=True,
            )
            controls.update({a["id"]: b["id"] for a, b in zip(group, standard, strict=True)})
            group = standard + group
        groups.append(group)
    name = f"Benchmark · {tier.title()}"
    if full and frontend != "both":
        name += " · " + FRONTEND_LABELS[frontend]

    def validate(group):
        spec = {"version": 1, "name": name, "stages": group}
        if overlap and group[0]["id"].startswith("xla-"):
            spec["overlap"] = True
            spec["async_reports"] = async_reports
        return campaign.validate_spec(spec, output, PRESETS)

    spec, suites = validate(groups[0])
    for group in groups[1:]:
        other, preview = validate(group)
        spec["stages"].extend(other["stages"])
        suites.update(preview)
    spec.update(tier=tier, frontend=frontend, controls=controls, settings=settings)
    return spec, suites


def preview(output, spec, suites, *, history=None):
    stages = []
    if history is None:
        history = estimate_history(output)
    budget = scheduler.memory_budget()
    pooled = {}
    for key, data in suites.items():
        profiles = resolve_job(data, output).profiles
        workers = scheduler.worker_count(profiles, data["workers"])
        if spec.get("overlap") and profiles[0].frontend == "xla":
            workers = spec["overlap"]["workers"]
            pooled[key] = profiles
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
    times = [s["estimate"]["seconds"] for s in stages if s["id"] not in pooled]
    if pooled:
        times.append(
            shared_estimate(output, pooled, budget=budget, history=history, **spec["overlap"])
        )
    return {
        "tier": spec["tier"],
        "destination": workspace.destination(output),
        **({"isolation": workspace.current()} if workspace.current() else {}),
        "frontend": benchmark_frontend(spec),
        "stages": stages,
        "captures": sum(s["captures"] for s in stages),
        "shortlist": any("confirm" in stage for stage in spec["stages"]),
        "seconds": None if None in times else sum(times),
        **({"overlap": spec["overlap"]} if pooled else {}),
        "memory_budget_gib": budget,
        "settings": spec["settings"],
        "xla_only": bool(
            spec["controls"]
            and benchmark_frontend(spec) == "both"
            and all(k.startswith("xla-") for k in spec["controls"])
        ),
    }


def describe(preview):
    def duration(seconds):
        return "unknown" if seconds is None else f"{seconds}s"

    count = str(preview["captures"])
    if preview["shortlist"]:
        count = "up to " + count
    title = preview["tier"].title()
    if preview["tier"] == "full":
        title += " · " + FRONTEND_LABELS[benchmark_frontend(preview)]
    lines = [
        (
            f"{title} · {count} captures · "
            f"estimated {duration(preview['seconds'])} · RAM budget {preview['memory_budget_gib']:.1f} GiB"
        )
    ]
    if target := preview.get("destination"):
        lines.append(target)
    elif info := preview.get("isolation"):
        lines.append(workspace.label(info))
    if shared := preview.get("overlap"):
        lines.append(
            f"Shared TT-XLA queue · {shared['workers']} workers total · inference first · heavy training alone"
        )
        if shared.get("async_reports"):
            lines.append("One separate report worker · RAM held through report publication")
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
                f"  {p['experiment']} {p['size']}{' ' + p['variant'] if 'variant' in p else ''} · "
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

        result = report(
            store_path(output, "campaigns", args.id), args.baseline, refresh=args.refresh_cosines
        )
        print(json.dumps(result) if args.json else summary(result))
        return 0
    spec, suites = plan(
        output,
        args.tier,
        mode=args.mode or "default",
        frontend=args.frontend,
        workers=args.workers,
        overlap=args.overlap,
        async_reports=args.async_reports,
        sweep=args.compiler_sweep,
        patches=args.patch or [],
        settings={k: v for k, v in vars(args).items() if k in OPTIONS and v is not None},
        confirm=args.confirm,
        crank_patches=args.crank_patch or [],
        tt_mode=args.tt_mode,
        crank_execution=args.crank_execution,
        crank_optimization_level=args.crank_optimization_level,
    )
    output = workspace.selected_store(output, suites.values())
    if args.action == "validate":
        result = preview(output, spec, suites)
        print(json.dumps(result) if args.json else describe(result))
        return 0
    if args.tier == "full" and (args.patch or args.crank_patch) and not args.approve_full:
        raise ValueError("Review the ResNet-18 results and explicitly approve with --approve-full")
    folder = campaign.freeze(spec, suites, output, allow_dirty=args.allow_dirty)
    if not args.json:
        print("Benchmark:", folder.name, flush=True)
    code = launch(folder, allow_dirty=args.allow_dirty, background=args.background, resume=False)
    display(status(folder), args.json)
    return code
