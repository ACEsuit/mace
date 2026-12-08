import ast
import logging
import os

from e3nn import o3


def check_args(args):
    """
    Check input arguments, update them if necessary for valid and consistent inputs, and return a tuple containing
    the (potentially) modified args and a list of log messages.
    """
    log_messages = []

    # Directories
    # Use work_dir for all other directories as well, unless they were specified by the user
    if args.log_dir is None:
        args.log_dir = os.path.join(args.work_dir, "logs")
    if args.model_dir is None:
        args.model_dir = args.work_dir
    if args.checkpoints_dir is None:
        args.checkpoints_dir = os.path.join(args.work_dir, "checkpoints")
    if args.results_dir is None:
        args.results_dir = os.path.join(args.work_dir, "results")
    if args.downloads_dir is None:
        args.downloads_dir = os.path.join(args.work_dir, "downloads")

    # Model
    # Check if hidden_irreps, num_channels and max_L are consistent
    if args.hidden_irreps is None and args.num_channels is None and args.max_L is None:
        args.hidden_irreps, args.num_channels, args.max_L = "128x0e + 128x1o", 128, 1
    elif (
        args.hidden_irreps is not None
        and args.num_channels is not None
        and args.max_L is not None
    ):
        args.hidden_irreps = o3.Irreps(
            (args.num_channels * o3.Irreps.spherical_harmonics(args.max_L))
            .sort()
            .irreps.simplify()
        )
        log_messages.append(
            (
                "All of hidden_irreps, num_channels and max_L are specified",
                logging.WARNING,
            )
        )
        log_messages.append(
            (
                f"Using num_channels and max_L to create hidden_irreps: {args.hidden_irreps}.",
                logging.WARNING,
            )
        )
        assert (
            len({irrep.mul for irrep in o3.Irreps(args.hidden_irreps)}) == 1
        ), "All channels must have the same dimension, use the num_channels and max_L keywords to specify the number of channels and the maximum L"
    elif args.num_channels is not None and args.max_L is not None:
        assert args.num_channels > 0, "num_channels must be positive integer"
        assert args.max_L >= 0, "max_L must be non-negative integer"
        args.hidden_irreps = o3.Irreps(
            (args.num_channels * o3.Irreps.spherical_harmonics(args.max_L))
            .sort()
            .irreps.simplify()
        )
        assert (
            len({irrep.mul for irrep in o3.Irreps(args.hidden_irreps)}) == 1
        ), "All channels must have the same dimension, use the num_channels and max_L keywords to specify the number of channels and the maximum L"
    elif args.hidden_irreps is not None:
        assert (
            len({irrep.mul for irrep in o3.Irreps(args.hidden_irreps)}) == 1
        ), "All channels must have the same dimension, use the num_channels and max_L keywords to specify the number of channels and the maximum L"

        args.num_channels = list(
            {irrep.mul for irrep in o3.Irreps(args.hidden_irreps)}
        )[0]
        args.max_L = o3.Irreps(args.hidden_irreps).lmax
    elif args.max_L is not None and args.num_channels is None:
        assert args.max_L >= 0, "max_L must be non-negative integer"
        args.num_channels = 128
        args.hidden_irreps = o3.Irreps(
            (args.num_channels * o3.Irreps.spherical_harmonics(args.max_L))
            .sort()
            .irreps.simplify()
        )
    elif args.max_L is None and args.num_channels is not None:
        assert args.num_channels > 0, "num_channels must be positive integer"
        args.max_L = 1
        args.hidden_irreps = o3.Irreps(
            (args.num_channels * o3.Irreps.spherical_harmonics(args.max_L))
            .sort()
            .irreps.simplify()
        )

    # Loss and optimization
    # Check Stage Two loss start
    if args.start_swa is not None:
        args.swa = True
        log_messages.append(
            (
                "Stage Two is activated as start_stage_two was defined",
                logging.INFO,
            )
        )

    if args.swa:
        if args.start_swa is None:
            args.start_swa = max(1, args.max_num_epochs // 4 * 3)
        if args.start_swa > args.max_num_epochs:
            log_messages.append(
                (
                    f"start_stage_two must be less than max_num_epochs, got {args.start_swa} > {args.max_num_epochs}",
                    logging.WARNING,
                )
            )
            log_messages.append(
                (
                    "Stage Two will not start, as start_stage_two > max_num_epochs",
                    logging.WARNING,
                )
            )
            args.swa = False
        # checkpoints are written on validation epochs (multiples of
        # --eval_interval) only, and the final evaluation reloads each stage's
        # latest one: a stage without a validation epoch has no model to save
        if args.start_swa < 1:
            raise ValueError(
                f"--start_swa={args.start_swa} leaves stage one no epochs, so no "
                "stage-one model would be saved. Use --start_swa 1 or later."
            )
        first_stage_two_validation = (
            -(-args.start_swa // args.eval_interval) * args.eval_interval
        )
        if args.start_swa < args.max_num_epochs <= first_stage_two_validation:
            raise ValueError(
                f"Stage two runs epochs {args.start_swa} to "
                f"{args.max_num_epochs - 1}, but validation, and with it "
                f"checkpointing, runs every {args.eval_interval} epochs, so no "
                "stage-two model would be saved. Lower --eval_interval or "
                "--start_swa, or raise --max_num_epochs."
            )

    # fail now rather than at the first step (or at stage two) of a run whose
    # loss weights forces the model was told not to predict
    if (
        not args.compute_forces
        and args.loss in ("weighted", "l1l2energyforces")
        and (args.forces_weight or (args.swa and args.swa_forces_weight))
    ):
        raise ValueError(
            "--compute_forces=False needs --forces_weight=0, and "
            "--stage_two_forces_weight=0 with --stage_two"
        )

    if args.embedding_specs:
        # mace.modules imports mace.tools, which imports this module
        from mace.modules.embeddings import validate_embedding_spec

        args.embedding_specs = ast.literal_eval(args.embedding_specs)
        # fail on a typo before any data is loaded, not when the model is built
        for name, spec in args.embedding_specs.items():
            validate_embedding_spec(name, spec)

    return args, log_messages
