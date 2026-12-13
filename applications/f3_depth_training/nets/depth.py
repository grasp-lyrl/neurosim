"""F3 feature field into a DepthAnythingV2 decoder, for relative disparity from events."""

import logging
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch import Tensor

from .dav2 import MODEL_CONFIGS, DepthAnythingV2, MetricDepthAnythingV2, reset_emit
from .f3 import ENCODER_PREFIX, HEAD_PREFIXES, F3, load_f3_weights
from .hash_encoder import TemporalHashEncoder
from .memory import ConvGRU

logger = logging.getLogger(__name__)


def get_resize_shapes(
    h: int, w: int, smaller_edge: int, multiple: int
) -> tuple[int, int]:
    """Resize h to `smaller_edge` keeping aspect, rounding w up to a `multiple`."""
    return smaller_edge, math.ceil(int(w / h * smaller_edge) / multiple) * multiple


def batch_cropper(images: Tensor, cparams: Tensor) -> Tensor:
    """Crop each image of [B, C, H, W] by its own [y0, x0, y1, x1] row of `cparams`."""
    return torch.stack(
        [
            images[i, :, cparams[i, 0] : cparams[i, 2], cparams[i, 1] : cparams[i, 3]]
            for i in range(images.shape[0])
        ]
    )


def load_depth_weights(
    model: "EventFFDepthAnythingV2", state: dict, fresh: tuple[str, ...] = ()
) -> None:
    """Load a trainer checkpoint, before compiling: keys carry `_orig_mod.` once compiled.

    Args:
        state: checkpoint weights. f3-era ones also carry `eventff.pred.*`, the
            event-prediction head this port never builds; checkpoints written here do not.
        fresh: key prefixes the checkpoint is allowed not to cover, for modules this run
            initialises itself (the recurrent model warm-starting off a non-recurrent run).
    """
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    unfilled = [k for k in missing if not k.startswith(fresh)]
    assert not unfilled, f"checkpoint has no weights for {unfilled}"
    head = tuple(f"eventff.{p}" for p in HEAD_PREFIXES)
    stray = [k for k in unexpected if not k.startswith(head)]
    assert not stray, f"checkpoint keys match no module: {stray}"


def warm_start(model: "EventFFDepthAnythingV2", checkpoint: str | Path) -> bool:
    """Load another run's weights; the emit conv is reset across the relative/metric boundary."""
    # best/last carry optimizer and scheduler state too; mmap skips what is dropped.
    # checkpoint_<epoch>.pth holds the bare weights.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    load_depth_weights(model, state.get("model", state))
    # f3-era checkpoints have no config beside them, and predate metric heads.
    config = Path(checkpoint).parent / "depth_config.yml"
    metric = (
        config.exists()
        and yaml.safe_load(config.read_text())["dav2_config"].get("head") == "sigmoid"
    )
    reset = metric != (model.dav2.head == "sigmoid")
    if reset:
        reset_emit(model.dav2.depth_head)
    return reset


def widen_patch_embed(dav2: DepthAnythingV2, in_chans: int) -> None:
    """Re-tile the RGB patch embedding over `in_chans` feature-field channels."""
    proj = dav2.pretrained.patch_embed.proj
    weight, bias = proj.weight, proj.bias
    widened = nn.Conv2d(
        in_chans,
        proj.out_channels,
        kernel_size=proj.kernel_size,
        stride=proj.stride,
        padding=proj.padding,
    )
    widened.weight.data = torch.cat(
        [weight.repeat(1, in_chans // 3, 1, 1), weight[:, : in_chans % 3]], dim=1
    )
    widened.bias.data = bias
    dav2.pretrained.patch_embed.proj = widened


class EventFFDepthAnythingV2(nn.Module):
    """Events -> F3 feature field -> DepthAnythingV2 -> relative disparity."""

    def __init__(self, eventff_config: str, dav2_config: dict, retrain: bool = False):
        super().__init__()
        self.eventff_config = eventff_config
        self.dav2_config = dav2_config
        self.size = dav2_config["size"]

        self.eventff = F3.from_config(eventff_config)
        if not retrain:
            self.eventff.requires_grad_(False)

        encoder, head = dav2_config["encoder"], dav2_config.get("head", "relu")
        if head == "sigmoid":
            self.dav2 = MetricDepthAnythingV2(
                encoder, max_depth=dav2_config["max_depth"], **MODEL_CONFIGS[encoder]
            )
        else:
            self.dav2 = DepthAnythingV2(encoder, head=head, **MODEL_CONFIGS[encoder])
        if "ckpt" in dav2_config:
            self.dav2.load_state_dict(
                torch.load(dav2_config["ckpt"], map_location="cpu", weights_only=True)
            )
            logger.info("Loaded DepthAnythingV2 ckpt from %s", dav2_config["ckpt"])
            if self.dav2.head != "relu":
                reset_emit(self.dav2.depth_head)
        widen_patch_embed(self.dav2, self.eventff.feature_size)

    def load_eventff_weights(self, checkpoint: str | Path) -> None:
        """Load an f3 checkpoint; a `temporal_hash` run takes the conv stack only."""
        swapped = isinstance(self.eventff.multi_hash_encoder, TemporalHashEncoder)
        load_f3_weights(self.eventff, checkpoint, (ENCODER_PREFIX,) if swapped else ())
        logger.info(
            "Loaded F3 ckpt from %s%s",
            checkpoint,
            " (conv stack only; the age table starts random)" if swapped else "",
        )

    def save_configs(self, path: str) -> None:
        with open(f"{path}/depth_config.yml", "w") as f:
            yaml.dump(
                {
                    "model": "EventFFDepthAnythingV2",
                    "dav2_config": self.dav2_config,
                    "eventff_config": self.eventff_config,
                },
                f,
                default_flow_style=None,
            )

    @classmethod
    def init_from_config(
        cls, path: str, retrain: bool = False
    ) -> "EventFFDepthAnythingV2":
        conf = yaml.safe_load(Path(path).read_text())
        return cls(conf["eventff_config"], conf["dav2_config"], retrain)

    def field(self, events: Tensor, counts: Tensor) -> Tensor:
        """Events [N, 4] with counts [B] -> feature field [B, C, H, W]."""
        return self.eventff(events[:, :3], counts).permute(0, 1, 3, 2)

    def decode(self, field: Tensor, size: tuple[int, int]) -> Tensor:
        """Feature field [B, C, h, w] -> disparity [B, h, w], DAv2 run at `size`."""
        resized = F.interpolate(field, size, mode="bilinear", align_corners=False)
        pred = self.dav2(resized).unsqueeze(1)
        return F.interpolate(
            pred, field.shape[2:], mode="bilinear", align_corners=True
        ).squeeze(1)

    def forward(
        self, events: Tensor, counts: Tensor, cparams: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Square-cropped training path: disparity [B, h, w] and the cropped field."""
        field = batch_cropper(self.field(events, counts), cparams)
        return self.decode(field, (self.size, self.size)), field

    @torch.no_grad()
    def infer_image(
        self, events: Tensor, counts: Tensor, cparams: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Whole-frame path: aspect preserved, no square crop. One sample at a time."""
        h, w = int(cparams[2] - cparams[0]), int(cparams[3] - cparams[1])
        field = self.field(events, counts)
        field = field[0, :, cparams[0] : cparams[2], cparams[1] : cparams[3]]
        pred = self.decode(field.unsqueeze(0), get_resize_shapes(h, w, self.size, 14))
        return pred[0], field


class RecurrentEventFFDepthAnythingV2(EventFFDepthAnythingV2):
    """The same model with a ConvGRU on every scale F3's encoder hands its decoder.

    F3 contracts the hash field to strides 4, 8 and 16 and expands back with the first two as
    skips; the memory sits on all three, so the decoder reads remembered features at each of
    its scales and only the full-resolution hash field it fuses last is this tick's alone.
    Parameter names outside `memory.` are unchanged, so a non-recurrent checkpoint warm-starts
    it: `load_depth_weights(model, state, fresh=("memory.",))`.
    """

    def __init__(self, eventff_config: str, dav2_config: dict, retrain: bool = False):
        super().__init__(eventff_config, dav2_config, retrain)
        self.memory = nn.ModuleList(ConvGRU(c) for c in self.eventff.dims)

    def initial_state(self, batch_size: int, device) -> tuple[Tensor, ...]:
        """Zero memory at every scale, fine to coarse; the first tick must mark every row fresh."""
        f3 = self.eventff
        return tuple(
            torch.zeros(batch_size, c, f3.w // s, f3.h // s, device=device)
            for c, s in zip(f3.dims, f3.strides)
        )

    def remember(
        self, events: Tensor, counts: Tensor, state: tuple[Tensor, ...], fresh: Tensor
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """One tick: events [N, 4] and memory -> feature field [B, C, H, W], the new memory."""
        field, state = self.write_memory(events, counts, state, fresh)
        return self.read_memory(field, state), state

    def write_memory(
        self, events: Tensor, counts: Tensor, state: tuple[Tensor, ...], fresh: Tensor
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Events [N, 4] into the memory: this tick's hash field [B, L*F, W, H], the new memory."""
        field = self.eventff.feature_field(events[:, :3], counts)
        latent, skips = self.eventff.contract(field)
        state = tuple(
            cell(x, h, fresh)
            for cell, x, h in zip(self.memory, [*skips[1:], latent], state)
        )
        return field, state

    def read_memory(self, field: Tensor, state: tuple[Tensor, ...]) -> Tensor:
        """The memory expanded back over this tick's hash field -> feature field [B, C, H, W]."""
        out = self.eventff.expand(state[-1], [field, *state[:-1]], field)
        return out.permute(0, 1, 3, 2)

    def forward(
        self,
        events: Tensor,
        counts: Tensor,
        cparams: Tensor,
        state: tuple[Tensor, ...],
        fresh: Tensor,
    ) -> tuple[Tensor, Tensor, tuple[Tensor, ...]]:
        """One training tick: disparity [B, h, w], the cropped field, and the new memory."""
        field, state = self.remember(events, counts, state, fresh)
        field = batch_cropper(field, cparams)
        return self.decode(field, (self.size, self.size)), field, state


def predict_full_frame(model, ff_events, event_counts, height, width):
    """Whole-frame prediction, aspect preserved — a batched ``model.infer_image``.

    Training crops a random square, but every f3 eval path (``evaluate``,
    ``dsec_benchmark``, its own validator) runs ``infer_image``, which resizes the
    short edge to the DAv2 size and keeps aspect. ``infer_image`` handles one sample
    at a time, so its steps are inlined here to keep validation batched.
    """
    field = model.field(ff_events, event_counts)  # (B, C, H, W)
    fh, fw = get_resize_shapes(height, width, model.size, 14)
    field = F.interpolate(field, (fh, fw), mode="bilinear", align_corners=False)
    pred = model.dav2(field).unsqueeze(1)  # (B, 1, fh, fw)
    return F.interpolate(
        pred, (height, width), mode="bilinear", align_corners=True
    ).squeeze(1)


def predict_full_frame_recurrent(model, ff_events, event_counts, state, fresh, height, width):
    """`predict_full_frame` for the recurrent model: whole-frame disparity and the new memory."""
    field, state = model.remember(ff_events, event_counts, state, fresh)
    fh, fw = get_resize_shapes(height, width, model.size, 14)
    field = F.interpolate(field, (fh, fw), mode="bilinear", align_corners=False)
    pred = model.dav2(field).unsqueeze(1)
    return F.interpolate(pred, (height, width), mode="bilinear", align_corners=True).squeeze(1), state
