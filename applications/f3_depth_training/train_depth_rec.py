"""Recurrent monocular depth: the memory model trained by truncated backprop along each producer's lane.

Row i of every batch is producer i's next tick, so lane i's memory carries from batch to batch; every
`tbptt` ticks the summed loss steps the optimizer and the memory is detached, never reset.

    python -m applications.f3_depth_training.train_depth_rec --name <run> --retrain-f3 --amp --wandb \
        --conf applications/f3_depth_training/configs/depth_training_config_voltmeter_50ms_computar_rec_600ep.yml \
        --batches-per-epoch 2048
"""

import time
from typing import NamedTuple

import torch
import wandb
import yaml
from torch import Tensor
from torch.utils.checkpoint import checkpoint
from tqdm import tqdm

from .data import (
    M3EDDepth,
    TwinDepth,
    build_lane_loader,
    build_online_loader,
    evaluate_lanes,
    m3ed_lanes,
    process_batch,
    twin_lanes,
    usable_samples,
)
from .nets import RecurrentEventFFDepthAnythingV2, batch_cropper, load_depth_weights
from .train_depth_nonrec import get_args
from .utils import (
    HIGHER_IS_BETTER,
    build_finetune_optimizer,
    build_mode,
    build_optimizer,
    build_scheduler,
    get_random_crop_params,
    improved,
    set_best_results,
)
from .utils.experiment import (
    log_dict,
    log_wandb,
    save_checkpoint,
    setup_experiment,
    setup_torch,
    uncompiled_state_dict,
)


class Lanes(NamedTuple):
    """What each lane carries from tick to tick."""

    state: tuple[Tensor, ...]  # the memory, one tensor per F3 scale
    fresh: Tensor  # [B] restart the memory on the next tick
    seen: Tensor  # [B] events since the lane's last restart


def train_epoch(args, logger, model, batches, optimizer, scheduler, mode, epoch, lanes: Lanes):
    """`batches_per_epoch` ticks of every lane, one optimizer step per `tbptt` of them.

    Returns the epoch's mean loss and the lanes to carry into the next epoch.
    """
    model.train()
    state, fresh, seen = lanes
    total, steps, restarts, skipped = 0.0, 0, 0, 0
    pbar = tqdm(range(args.batches_per_epoch // args.tbptt), desc=f"Epoch {epoch}")
    for _ in pbar:
        loss, scored = torch.zeros((), device=args.device), False
        for _ in range(args.tbptt):
            batch = next(batches)
            events, counts, depth, _ = process_batch(batch, args, args.device)
            fresh = fresh | torch.from_numpy(batch.meta.is_first).to(args.device)
            restarts += int(fresh.sum())
            seen = torch.where(fresh, 0, seen) + counts
            B, H, W = depth.shape
            cparams = get_random_crop_params((H, W), (H, H), batch_size=B).to(args.device)
            target, valid = mode.target(batch_cropper(depth.unsqueeze(1), cparams).squeeze(1))
            # Every tick advances the memory; a row is scored once its depth is usable and its
            # lane has seen enough events since restarting to have something to remember.
            keep = usable_samples(valid, args.min_valid_depth_frac) & (seen >= args.min_events)
            with torch.autocast(device_type="cuda", enabled=args.amp, dtype=torch.bfloat16):
                pred, _, state = checkpoint(
                    model, events, counts, cparams, state, fresh, use_reentrant=False
                )
            fresh = torch.zeros_like(fresh)
            if keep.any():
                loss = loss + mode.loss_fn(pred.float()[keep], target[keep], valid[keep])
                scored = True

        state = tuple(s.detach() for s in state)
        if not scored:
            continue
        if torch.isfinite(loss):
            (loss / args.tbptt).backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad or float("inf"))
        if not torch.isfinite(loss) or not torch.isfinite(norm):
            # A NaN step would be written into last.pth and every resume after it.
            optimizer.zero_grad(set_to_none=True)
            skipped += 1
            logger.warning("Epoch %d: skipped a non-finite step (%d in a row)", epoch, skipped)
            if skipped >= 20:
                raise RuntimeError("20 non-finite steps in a row")
            continue
        skipped = 0
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        step_loss = loss.item() / args.tbptt
        total, steps = total + step_loss, steps + 1
        pbar.set_postfix({"loss": f"{step_loss:.4f}", "lr": f"{scheduler.get_last_lr()[0]:.2e}"})
        log_wandb(
            args,
            {"train/iter_loss": step_loss, "opt/lr": scheduler.get_last_lr()[0], "opt/epoch": epoch},
        )

    share = restarts / (args.batches_per_epoch // args.tbptt * args.tbptt * len(seen))
    logger.info("Training: Epoch: %d, Loss: %.4f, restarted lane-ticks %.2f%%", epoch, total / max(steps, 1), 100 * share)
    log_wandb(args, {"train/restart_share": share, "opt/epoch": epoch})
    return total / max(steps, 1), Lanes(state, fresh, seen)


def make_validator(args, logger, model, mode, data_cfg, frame):
    """The configured sources played as lanes with memory carried; the first source drives `track_best`."""
    width, height, window_ms = frame
    lanes_cfg = data_cfg["lanes"]
    chunk, burn_in = int(lanes_cfg["chunk"]), int(lanes_cfg["burn_in"])
    sources = list(args.validation["source"])
    loaders = {}
    if "twin" in sources:
        cfg = data_cfg["twin"]
        twin = TwinDepth(
            cfg["flights"],
            list(cfg["states"]),
            width,
            height,
            window_ms,
            int(cfg.get("stride", 1)),
            int(cfg.get("min_events", 500)),
            float(cfg.get("min_valid", 0.3)),
        )
        loaders["twin"] = build_lane_loader(twin, twin_lanes(twin, chunk, burn_in), lanes_cfg)
    if "m3ed" in sources:
        cfg = data_cfg["m3ed"]
        m3ed = M3EDDepth(
            cfg["sequences"],
            width,
            height,
            window_ms,
            int(cfg.get("stride", 4)),
            float(cfg.get("min_coverage", 0.01)),
        )
        loaders["m3ed"] = build_lane_loader(m3ed, m3ed_lanes(m3ed, chunk, burn_in), lanes_cfg)

    def run(epoch):
        model.eval()
        merged = {}
        for i, name in enumerate(sources):
            groups = evaluate_lanes(model, loaders[name], args.device, mode, height, width)
            if name == "twin":
                states = list(groups)
                results = {k: sum(groups[s][k] for s in states) / len(states) for k in groups[states[0]]}
                for s in states:
                    logger.info("Validation (twin, %s): Epoch: %d", s, epoch)
                    log_dict(logger, groups[s])
                    results |= {f"twin_{s}/{k}": v for k, v in groups[s].items()}
            else:
                results = groups[name]
                logger.info("Validation (M3ED): Epoch: %d", epoch)
                log_dict(logger, results)
            merged.update(results if i == 0 else {f"{name}/{k}": v for k, v in results.items()})
        return merged

    return run


def main():
    args = get_args()
    with open(args.conf, "r") as f:
        conf = yaml.safe_load(f)
    for key, value in conf.items():
        if hasattr(args, key):
            raise ValueError(f"Config key '{key}' overrides a command-line arg")
        setattr(args, key, value)

    mode = build_mode(conf, args.metric)
    data_cfg = conf["data"]
    roles = data_cfg["online_data"]["roles"]
    args.depth_sensor, args.event_sensor = roles["anchor"][0], roles["stream"][0]
    args.color_sensor = data_cfg.get("color_sensor")
    args.min_valid_depth_frac = float(data_cfg.get("min_valid_depth_frac", 0.5))

    setup_torch()
    trainer_gpu = int(data_cfg.get("trainer_gpu", 0))
    torch.cuda.set_device(trainer_gpu)
    args.device = torch.device(f"cuda:{trainer_gpu}")

    base_path = f"outputs/monoculardepth/{args.name}"
    models_path = f"{base_path}/models"
    logger, resume = setup_experiment(args, base_path, models_path)

    logger.info("Initializing RecurrentEventFFDepthAnythingV2 model...")
    model = RecurrentEventFFDepthAnythingV2(args.eventff["config"], args.dav2_config, args.retrain_f3)
    model.load_eventff_weights(args.eventff["ckpt"])
    model.save_configs(models_path)
    model = model.to(args.device)
    if args.init is not None:
        logger.info(f"Loading initial weights from {args.init}")
        state = torch.load(args.init, map_location="cpu", weights_only=False, mmap=True)
        load_depth_weights(model, state.get("model", state), fresh=("memory.",))
    logger.info(f"Total trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    build = build_finetune_optimizer if getattr(args, "finetune", False) else build_optimizer
    optimizer = build(model, args.lr)
    scheduler = build_scheduler(optimizer, args.epochs, args.warmup_epochs, args.cooldown_epochs)
    logger.info(
        "LR schedule: warmup %d, hold %d, cosine cooldown %d (of %d epochs); TBPTT %d ticks",
        args.warmup_epochs,
        args.epochs - args.warmup_epochs - args.cooldown_epochs,
        args.cooldown_epochs,
        args.epochs,
        args.tbptt,
    )

    best_results = {k: 0.0 if k in HIGHER_IS_BETTER else 100.0 for k in (*mode.metric_names, mode.loss_fn.name)}
    start = 0
    if resume:
        logger.info(f"Resuming from {models_path}/last.pth")
        last = torch.load(f"{models_path}/last.pth")
        load_depth_weights(model, last["model"])
        optimizer.load_state_dict(last["optimizer"])
        scheduler.load_state_dict(last["scheduler"])
        start = last["epoch"] + 1
        best_results.update({k: v for k, v in last.get("results", {}).items() if k in best_results})
        torch.cuda.empty_cache()

    # Every launch draws new episodes: a resume would otherwise replay the ones it trained on,
    # and an episode that killed a producer would kill it again on every relaunch.
    online = data_cfg["online_data"]
    online["base_seed"] = int(online.get("base_seed", 0)) + 1000 * (int(time.time()) % 1_000_000)
    logger.info("Producer base seed %d", online["base_seed"])

    event_w, event_h, event_t = model.eventff.frame_sizes
    args.event_norm = (event_w, event_h, data_cfg.get("event_time_window_us", event_t * 1000))
    args.max_events = int(data_cfg.get("max_events_per_sample", 0))
    args.min_events = int(data_cfg.get("min_events_per_sample", 0))
    n_lanes = int(online["num_producers"])
    logger.info("Initializing OnlineDataLoader with %d lanes...", n_lanes)
    dataloader = build_online_loader(data_cfg, batch_size=n_lanes, log_dir=f"{base_path}/logs")
    run_validation = make_validator(args, logger, model, mode, data_cfg, (event_w, event_h, event_t))

    if args.wandb:
        wandb.init(project="f3-depth-neurosim", name=args.name, id=args.wandb_run_id, resume="allow", config=vars(args))

    track_best = args.validation["track_best"]
    batches = iter(dataloader)
    lanes = Lanes(
        model.initial_state(n_lanes, args.device),
        torch.ones(n_lanes, dtype=torch.bool, device=args.device),
        torch.zeros(n_lanes, dtype=torch.int64, device=args.device),
    )
    logger.info("Starting training...")
    try:
        for epoch in range(start, args.epochs):
            train_loss, lanes = train_epoch(
                args, logger, model, batches, optimizer, scheduler, mode, epoch, lanes
            )
            log_wandb(args, {"train/loss": train_loss, "opt/epoch": epoch})

            if (epoch + 1) % args.val_interval == 0:
                with torch.autocast(device_type="cuda", enabled=args.amp, dtype=torch.bfloat16):
                    val_results = run_validation(epoch)
                beaten = [m for m in track_best if improved(m, val_results[m], best_results[m])]
                set_best_results(best_results, val_results)
                for metric in beaten:
                    save_checkpoint(f"{models_path}/best_{metric}.pth", epoch, best_results, model, optimizer, scheduler)
                    logger.info("Saved best_%s at epoch %d", metric, epoch)
                log_wandb(args, {"opt/epoch": epoch} | {f"val/{k}": v for k, v in val_results.items()})

            scheduler.step()
            save_checkpoint(f"{models_path}/last.pth", epoch, best_results, model, optimizer, scheduler)
            if (epoch + 1) % args.log_interval == 0:
                torch.save(uncompiled_state_dict(model), f"{models_path}/checkpoint_{epoch}.pth")
        logger.info("Training completed!")
        log_dict(logger, best_results)
    finally:
        dataloader.close()
        if args.wandb:
            wandb.finish()


if __name__ == "__main__":
    main()
