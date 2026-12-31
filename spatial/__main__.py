import argparse
import os
from pathlib import Path


def main():
    if not __debug__:
        raise RuntimeError("Use regular Python, without -O")
    for name in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    from .data import INPUTS, MODELS, RESULTS, E

    parser = argparse.ArgumentParser(prog="python -m spatial")
    cmds = parser.add_subparsers(dest="action", required=True)
    for task in ["verify", "fit", "controls", "images", "capture"]:
        sub = cmds.add_parser(task)
        if task == "images":
            sub.add_argument("--images", type=Path, default=INPUTS / "images")
            continue
        sub.add_argument("--out", type=Path, default=Path("outputs") / task)
        if task in ("fit", "controls"):
            sub.add_argument("--model", choices=["sd35m", "fluxdev", "both"], default="both")
            sub.add_argument("--features", type=Path, default=INPUTS / "features")
        if task == "fit":
            sub.add_argument(
                "--readout",
                choices=[
                    "frozen",
                    "qk",
                    "value",
                    "projected",
                    "abss",
                    "noise",
                    "mlp",
                    "heads_linear",
                    "core",
                    "all",
                ],
                default="core",
            )
        if task == "controls":
            sub.add_argument(
                "experiment",
                choices=[
                    "bootstrap",
                    "supervision",
                    "history",
                    "exchange",
                    "alignment",
                    "bilinear",
                ],
            )
        if task == "capture":
            sub.add_argument("--model", choices=["sd35m", "fluxdev"], required=True)
            sub.add_argument("--prompt-id", required=True)
            sub.add_argument("--candidate", choices=range(4), type=int, required=True)
            sub.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    if args.action != "capture" and not (E / "frozen_inputs.json").is_file():
        parser.error(
            f"Missing experiment inputs at {INPUTS}. Extract spatial-readability-inputs.zip beside the repository or set SPATIAL_INPUTS."
        )

    if args.action == "images":
        from .data import check_images

        check_images(args.images)
        return
    if any(args.out.resolve().is_relative_to(p.resolve()) for p in (E, RESULTS)):
        parser.error("Choose a separate output directory")
    if args.action == "verify":
        from .verify import verify

        verify(args.out)
        return
    if args.action == "capture":
        from .capture import capture

        capture(args.model, args.prompt_id, args.candidate, args.weights, args.out)
        return
    models = MODELS if args.model == "both" else (args.model,)
    for model in models:
        if args.action == "fit":
            from .fit import run

            if args.readout in ("core", "all"):
                kinds = ["frozen", "qk", "value", "projected", "abss", "noise"]
                if args.readout == "all":
                    kinds += ["mlp", "heads_linear"]
            else:
                kinds = [args.readout]
            for kind in kinds:
                run(model, kind, args.out, args.features)
        else:
            args.out.mkdir(exist_ok=True, parents=True)
            if args.experiment == "bootstrap":
                from .resampling import run

                run(model, args.out)
            elif args.experiment == "supervision":
                from .supervision import run

                run(model, args.out)
            elif args.experiment == "history":
                from .history import run

                run(model, args.out)
            elif args.experiment == "exchange":
                from .exchange import run

                run(model, args.features, args.out)
            else:
                from .representation import run

                run(model, args.features, args.out, args.experiment)


if __name__ == "__main__":
    main()
