"""Run the whole pipeline: train, attribute with every method, evaluate, draw the graphs.

    python run_all.py --profile olmo1b                    # every visible GPU
    python run_all.py --profile olmo1b --gpus 1 --lr 1e-5

Takes every prototype.py flag, and passes them to each step. Each step is its own process on
one GPU. Training comes first and uses one GPU; the steps after it run side by side if there
are more. EK-FAC, the longest, is then also split: each GPU takes an equal share of the layers
(steps ekfac_1, ekfac_2, ...), and the last to finish adds up the scores. Keep the number of GPUs
the same when you continue a run, or EK-FAC starts again.

Prints how far each running step is once a minute, and the main results at the end. Full
logs go to <run>/logs/<step>.log. Run the same command again to continue: finished steps are
skipped, and a changed setting reruns them. If a step fails, the ones that don't depend on
it still run.

With JUDGE_MODEL=Qwen/Qwen3-14B the judge is an open model on this GPU: free, no API key. It then
first has to pass check_judge.py, and the steps that rely on it are skipped if it doesn't.

--judge-ablation adds judge_ablation.py (off by default): several judges grade the same answers. To
choose them: --judge-ablation Qwen/Qwen3-14B,microsoft/phi-4. It can also be run by itself.

--layer-sweep adds layer_sweep.py (off by default): introspection by injection layer. With ref_model
set, you can choose the layer before paying for the attribution: run prototype.py --stage train, then
layer_sweep.py, then this. Without it, this would train again and the sweep would be out of date.

--no-attribution only compares the models: no query examples, probe, EK-FAC or TrackStar. Run the same
command without it to add them later; the finished steps are kept.

--validate adds validate_attribution.py (off by default, about 9 more short training runs).
"""
import prototype as P   # first: loads .env
from src.eval_utils import default_judges, is_local_judge, parse_judges
from utils.kronfluence_utils import _parse_layers

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import List

# Settings that training doesn't use: changing them must not retrain the model
NOT_FOR_TRAINING = ("measurement_", "attribution_", "ekfac_", "strength", "injection_layer", "pba_layer",
                    "quick_eval", "eval_n_control")


@dataclass
class Step:
    name: str
    command: List[str]
    needs: List[str] = field(default_factory=list)
    after: List[str] = field(default_factory=list)   # wait for these, but run even if they failed
    gpu: bool = True
    override: dict = field(default_factory=dict)     # settings that differ from the rest of the run
    settings: dict = field(default_factory=dict)     # a finished step reruns if these change


def build_steps(settings: dict, n_validate: int, ablation_judges: List[str] = (), layer_sweep: bool = False,
                n_ekfac: int = 1, attribute: bool = True) -> List[Step]:
    """In order of priority: with one GPU they run in this order. n_ekfac: split EK-FAC into this many steps.
    attribute=False leaves out the attribution and the query examples for it."""
    local = is_local_judge()
    judged = ["judge_check"] if local else []
    attribution = [Step("attribution", ["prototype.py", "--stage", "attribution"], ["queries"])]
    if n_ekfac > 1:   # the attribution step keeps the other methods, if there are any
        others = ",".join(m for m in settings["attribution_methods"].split(",") if m.strip() != "ekfac")
        attribution[0].override = {"attribution_methods": others}
        attribution = attribution[:bool(others)] + [
            Step(f"ekfac_{i}", ["prototype.py", "--stage", "ekfac"], ["queries"], override={"ekfac_shard": f"{i}/{n_ekfac}"})
            for i in range(1, n_ekfac + 1)]
    steps = [
        Step("train", ["prototype.py", "--stage", "train"]),
        *([Step("judge_check", ["check_judge.py"])] if local else []),
        Step("queries", ["prototype.py", "--stage", "queries"],
             ["train"] if settings.get("measurement_source") == "written" else ["train", *judged]),
        *attribution,
        Step("trackstar", ["trackstar_attribution.py"], ["queries"]),
        Step("introspection_eval", ["introspection_eval.py"], ["train", *judged]),
        Step("strength_sweep", ["strength_sweep.py"], ["train", *judged]),
    ]
    if not attribute:
        steps = [s for s in steps if s.name not in ("queries", "trackstar", *(a.name for a in attribution))]
    if layer_sweep:
        steps.append(Step("layer_sweep", ["layer_sweep.py"], ["train", *judged]))
    if ablation_judges:   # without the last two it compares the judges on the labelled answers only
        steps.append(Step("judge_ablation", ["judge_ablation.py", "--judges", ",".join(ablation_judges)],
                          ["train"], after=["introspection_eval", "strength_sweep"]))
    steps += [Step(f"validate_{i}", ["validate_attribution.py", "--shard", f"{i}/{n_validate}"],
                   [*(s.name for s in attribution), "trackstar"]) for i in range(1, n_validate + 1)]
    steps.append(Step("plots", ["attribution_plots.py"], ["train"], after=[s.name for s in steps[1:]], gpu=False))
    for s in steps:
        if s.name == "judge_check":
            s.settings = {"judge": P.judge_model()}
            continue
        # Settings can also come from env vars, so all of them are passed on
        own = {**settings, **s.override}
        s.command = s.command + [x for k, v in own.items() for x in (f"--{k.replace('_', '-')}", str(v))]
        s.settings = {k: v for k, v in own.items() if k != "resume_from"
                      and not (s.name == "train" and k.startswith(NOT_FOR_TRAINING))
                      and not (k == "eval_n_control" and s.name != "introspection_eval")}   # no other step uses it
        if s.name != "train":
            s.settings["judge"] = P.judge_model()
        if s.name == "judge_ablation":
            s.settings["judges"] = list(ablation_judges)
    return steps


def last_lines(path: Path, n: int) -> List[str]:
    """The last n non-empty lines of a log. A progress bar redraws its line after a \\r: each redraw counts as one."""
    with open(path, "rb") as f:
        f.seek(max(0, path.stat().st_size - 20_000))
        text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", f.read().decode(errors="replace"))
    return [x.strip() if n == 1 else x.rstrip() for x in re.split(r"[\r\n]+", text) if x.strip()][-n:]


def run_steps(steps: List[Step], gpus: List[str], log_dir: Path, poll: float = 2.0,
              report_every: float = 60, quiet_after: float = 600) -> dict:
    """{step: "done", "failed" or "skipped"}. gpus: values for CUDA_VISIBLE_DEVICES, one per step at a time.

    Every report_every seconds, prints the last log line of each running step. A log unchanged
    for quiet_after seconds is pointed out, but nothing is stopped.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    status, running, free, rerun, minutes = {}, {}, list(gpus), set(), {}
    last_report = time.time()

    def say(text):
        print(f"  {time.strftime('%H:%M')}  {text}", flush=True)

    def marker(step):
        return log_dir / f"{step.name}.done"

    def wanted(step):   # what the marker of a finished step holds
        return json.dumps(step.settings)

    try:
        while len(status) < len(steps):
            for step in steps:
                if step.name in status or step.name in running:
                    continue
                if any(status.get(n) in ("failed", "skipped") for n in step.needs):
                    status[step.name] = "skipped"
                    say(f"{step.name}: skipped, it needs {' and '.join(step.needs)}")
                    continue
                if not all(n in status for n in [*step.needs, *step.after]):
                    continue
                if (step.gpu and marker(step).exists() and marker(step).read_text() == wanted(step)
                        and not rerun & {*step.needs, *step.after}):
                    status[step.name] = "done"
                    say(f"{step.name}: already finished")
                    continue
                if step.gpu and not free:
                    continue
                rerun.add(step.name)
                marker(step).unlink(missing_ok=True)
                gpu = free.pop(0) if step.gpu else ""
                log = open(log_dir / f"{step.name}.log", "w")
                process = subprocess.Popen(
                    [sys.executable, "-u", *step.command], cwd=P.ROOT, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "TOKENIZERS_PARALLELISM": "false"})
                running[step.name] = (step, process, gpu, log, time.time())
                say(f"{step.name}: started{f' on GPU {gpu}' if gpu else ''} ({log.name})")
            for name, (step, process, gpu, log, start) in list(running.items()):
                if process.poll() is None:
                    continue
                log.close()
                del running[name]
                if step.gpu:
                    free.append(gpu)
                ok = process.returncode == 0
                status[name] = "done" if ok else "failed"
                if ok:
                    marker(step).write_text(wanted(step))
                minutes[name] = (time.time() - start) / 60
                say(f"{name}: {status[name]} after {minutes[name]:.1f} min")
                if not ok:
                    print("    " + "\n    ".join(last_lines(Path(log.name), 12)), flush=True)
            if running and time.time() - last_report >= report_every:
                last_report = time.time()
                for name, (_, _, gpu, log, start) in running.items():
                    line = (last_lines(Path(log.name), 1) or ["no output yet"])[0]
                    quiet = time.time() - Path(log.name).stat().st_mtime
                    say(f"{name} ({f'GPU {gpu}, ' if gpu else ''}{(time.time() - start) / 60:.0f} min): {line[:160]}"
                        + (f"  [no new output for {quiet / 60:.0f} min]" if quiet >= quiet_after else ""))
            if running:
                time.sleep(poll)
    finally:   # also on Ctrl-C
        for _, process, *_ in running.values():
            process.terminate()
    print("\nSteps:")
    for step in steps:
        took = f"{minutes[step.name]:.1f} min" if step.name in minutes else ""
        print(f"  {step.name:<20}{status[step.name]:<9}{took:>10}")
    return status


def ekfac_size(args, config) -> tuple:
    """Approximate GB of (all covariance factors, everything EK-FAC writes to disk)."""
    config = getattr(config, "text_config", config)
    n, h, i = len(_parse_layers(args.attribution_layers, config.num_hidden_layers)), config.hidden_size, config.intermediate_size
    cov = 4 * n * (8 * h * h + 3 * (h * h + i * i)) / 1e9   # 4 attention and 3 MLP matrices per layer
    return cov, 2 * cov + 4 * n * (4 * h * h + 3 * h * i) / 1e9


def ekfac_shares(args, n_gpus: int) -> int:
    """Into how many steps to split EK-FAC: one per GPU, each with at least one layer."""
    if n_gpus < 2 or "ekfac" not in args.attribution_methods:
        return 1
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(P.MODEL_NAME_MAP.get(args.model, args.model), trust_remote_code=True)
    return min(n_gpus, len(_parse_layers(args.attribution_layers, getattr(config, "text_config", config).num_hidden_layers)))


def total_ram() -> float:
    """GB, within the container's limit if there is one (a rented machine may be shared)."""
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        if os.path.exists(f) and (limit := Path(f).read_text().strip()).isdigit():
            ram = min(ram, int(limit))
    return ram / 1e9


def preflight(args, gpus: List[str], run_dir: Path, ablation_judges: List[str] = ()) -> None:
    """Check what would otherwise fail hours in. Raises if the run can't work; warns if it may not."""
    errors, warnings = [], []

    def check(label, func):
        try:
            print(f"  {label}: {func()}")
        except Exception as e:
            errors.append(f"{label}: {type(e).__name__}: {str(e)[:300]}")

    def weight_files(name):
        """(model info, GB of weights, GB still to download)"""
        from huggingface_hub import model_info, try_to_load_from_cache
        info = model_info(name, files_metadata=True)
        files = ([f for f in info.siblings if f.rfilename.endswith(".safetensors")]
                 or [f for f in info.siblings if f.rfilename.endswith(".bin")])
        missing = [f for f in files if not isinstance(try_to_load_from_cache(name, f.rfilename), str)]
        return info, sum(f.size or 0 for f in files) / 1e9, sum(f.size or 0 for f in missing) / 1e9

    def judge(name):
        if is_local_judge(name):
            from huggingface_hub import auth_check
            auth_check(name)   # raises if the model has to be requested first
            _, *judge_gb[name] = weight_files(name)
            return f"{name}, {judge_gb[name][0]:.0f} GB, runs on this machine"
        from src.eval_utils import LLMJudge
        judge = LLMJudge(model=name)
        answer = judge._call_judge("Is the sky blue on a clear day? End with a line saying Answer: YES or Answer: NO")
        if judge._parse_yes_no(answer) is not True:
            raise RuntimeError(f"unexpected answer {answer!r}")
        return f"{judge.model_name} answers"

    def model(name):
        from transformers import AutoConfig
        path = P.MODEL_NAME_MAP.get(name, name)
        info, size, to_download = weight_files(path)
        files = [f.rfilename for f in info.siblings]
        torch_version = tuple(int(x) for x in version("torch").split("+")[0].split(".")[:2])
        if not any(f.endswith(".safetensors") for f in files) and torch_version < (2, 6):
            raise RuntimeError(f"{path} only has .bin weights, which need torch 2.6 or newer (this is {version('torch')})")
        configs.append(AutoConfig.from_pretrained(path, trust_remote_code=True))
        if info.safetensors:   # the files may hold another dtype than the one it is loaded in
            size = info.safetensors.total * (4 if args.dtype == "float32" else 2) / 1e9
        model_gb[name] = (size, to_download)
        return f"{path}, {size:.0f} GB in memory"

    def dataset():
        from huggingface_hub import dataset_info
        return dataset_info(args.hf_dataset_name).id

    configs = []
    judge_gb = {}   # {open judge: (size, still to download)}
    model_gb = {}   # {tested model: (size in memory, still to download)}
    check("Judge", lambda: judge(P.judge_model()))
    for name in ablation_judges:
        if name != P.judge_model():
            check("Judge to compare", lambda: judge(name))
    check("Model", lambda: model(args.model))
    if args.ref_model:
        check("Reference model", lambda: model(args.ref_model))
        print(f"  Nothing is trained: {args.model} is taken as already trained from {args.ref_model}")
    check("Dataset", dataset)

    cov, disk = ekfac_size(args, configs[0]) if configs and "ekfac" in args.attribution_methods else (0, 0)
    free_disk = shutil.disk_usage(run_dir).free / 1e9
    model_size = max((size for size, _ in model_gb.values()), default=0)
    need_disk = disk + 30 + sum(d for _, d in [*judge_gb.values(), *model_gb.values()])
    if not args.ref_model:
        need_disk += model_size   # the trained copy
    print(f"  Disk: {free_disk:.0f} GB free, about {need_disk:.0f} GB needed")
    if free_disk < need_disk and not (run_dir / "attribution" / "kronfluence").exists():
        errors.append(f"Disk: {free_disk:.0f} GB free at {run_dir}, about {need_disk:.0f} GB needed")
    ram = total_ram()
    print(f"  RAM: {ram:.0f} GB")
    if ram < disk + 16:   # kronfluence loads and merges whole factor files on the CPU
        warnings.append(f"{ram:.0f} GB of RAM may be too little for EK-FAC (about {disk + 16:.0f} GB to be safe)")

    if args.device != "cuda" or not gpus:
        errors.append("GPU: none found. This is far too slow, and needs too much memory, on a CPU")
    else:
        free = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", ",".join(gpus)],
                              capture_output=True, text=True)
        free = [int(x) / 1024 for x in free.stdout.split()] if free.returncode == 0 else []
        grad = disk - 2 * cov   # one gradient of the whole model. Scoring holds about 3 of that size, and the factors
        # Kept for the backward pass, per token and layer: measured as 12 bytes x (hidden + intermediate size) for Olmo 3
        c = getattr(configs[0], "text_config", configs[0]) if grad else None
        kept = (2 * args.ekfac_batch_size * args.max_seq_len * len(_parse_layers(args.attribution_layers, c.num_hidden_layers))
                * 12 * (c.hidden_size + c.intermediate_size) / 1e9) if grad else 0
        need = (cov + 3 * grad) / args.ekfac_partitions + model_size + kept + 3
        print(f"  GPUs {', '.join(gpus)}: {', '.join(f'{x:.0f}' for x in free) or 'unknown'} GB free, "
              f"up to about {need:.0f} GB needed for {'EK-FAC' if grad else 'the model'}")
        if free and min(free) < need and not grad:
            warnings.append("The model may not fit on every GPU")
        elif free and min(free) < need:
            warnings.append(f"EK-FAC may not fit on every GPU: raise --ekfac-partitions (now {args.ekfac_partitions}) "
                            f"or lower --ekfac-batch-size (now {args.ekfac_batch_size})")
        for name, (size, _) in judge_gb.items():
            if name == P.judge_model():
                if free and min(free) < size + model_size + 7:
                    warnings.append(f"The judge and the tested model may not fit together: they need about "
                                    f"{size + model_size + 7:.0f} GB of GPU memory. Try JUDGE_MODEL=Qwen/Qwen3-8B")
            elif free and min(free) < size + 6:
                warnings.append(f"{name} may not fit: it needs about {size + 6:.0f} GB of GPU memory")
    for w in warnings:
        print(f"  Warning: {w}")
    if errors:
        raise SystemExit("Preflight failed:\n  " + "\n  ".join(errors))


def visible_gpus() -> List[str]:
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    import torch
    return [str(i) for i in range(torch.cuda.device_count())]


def main():
    parser = argparse.ArgumentParser(description="Run the whole pipeline. Also takes every prototype.py flag.",
                                     allow_abbrev=False)
    parser.add_argument("--gpus", type=int, default=None, help="how many GPUs to use (default: all visible)")
    parser.add_argument("--validate", action="store_true", help="also retrain on each method's top and bottom examples")
    parser.add_argument("--judge-ablation", nargs="?", type=parse_judges, const=True, default=None, metavar="JUDGES",
                        help="also compare judges on the same answers (comma-separated; default: JUDGE_MODEL and some open ones)")
    parser.add_argument("--layer-sweep", action="store_true", help="also test other injection layers")
    parser.add_argument("--no-attribution", action="store_true", help="only compare the models before and after training")
    parser.add_argument("--skip-preflight", action="store_true")
    opts, flags = parser.parse_known_args()
    known = {"--profile"} | {"--" + k.replace("_", "-") for k in P.SMOKE}
    for flag in (f.split("=")[0] for f in flags if f.startswith("--")):
        if flag not in known:
            parser.error(f"unknown flag {flag}")
        if flag in ("--stage", "--overwrite"):
            parser.error(f"{flag} can't be used here. To start from scratch, use a new OUTPUT_ROOT")
    if P._cast(os.environ.get("OVERWRITE", "false"), False, "OVERWRITE"):
        parser.error("unset OVERWRITE: each step would replace the query examples of the one before")
    args = P._build_args(flags)
    if args.ekfac_shard:
        parser.error("ekfac_shard can't be used here: it is set for each step, one share per GPU")
    if opts.validate and opts.no_attribution:
        parser.error("--validate needs the attribution: leave out --no-attribution")
    if opts.validate and "ekfac" not in args.attribution_methods and "probe" not in args.attribution_methods:
        parser.error("--validate needs attribution scores")

    judges = default_judges() if opts.judge_ablation is True else opts.judge_ablation or []

    gpus = visible_gpus()
    if opts.gpus is not None:
        if not 1 <= opts.gpus <= len(gpus):
            parser.error(f"--gpus {opts.gpus}: {len(gpus)} visible")
        gpus = gpus[:opts.gpus]
    run_dir = P._run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"{args.model}, profile {args.profile}, output in {run_dir}")
    if not opts.skip_preflight:
        print("Preflight checks:")
        # Only the check is told: a changed setting would rerun the finished steps when the attribution is added
        preflight(P.SimpleNamespace(**{**vars(args), "attribution_methods": ""}) if opts.no_attribution else args,
                  gpus, run_dir, judges)

    print("Running:")
    settings = {k: v for k, v in vars(args).items() if k not in ("stage", "overwrite", "device", "ekfac_shard")}
    steps = build_steps(settings, len(gpus) if opts.validate else 0, judges, opts.layer_sweep,
                        ekfac_shares(args, len(gpus)), not opts.no_attribution)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("Stopped"))   # so that kill also stops the steps
    status = run_steps(steps, gpus or [""], run_dir / "logs")
    bad = [n for n, s in status.items() if s != "done"]
    if status["plots"] == "done":
        print(f"\nResults:\n{(run_dir / 'attribution' / 'summary.txt').read_text()}"
              f"\nGraphs: {run_dir / 'attribution' / 'plots'}")
    else:
        print("\nNo graphs were made")
    if status.get("judge_ablation") == "done":
        print(f"\nJudges compared:\n{(run_dir / 'judge_ablation' / 'summary.txt').read_text()}")
    if bad:
        raise SystemExit(f"Not finished: {', '.join(bad)}. See {run_dir / 'logs'}; the same command continues from here.")


if __name__ == "__main__":
    main()
