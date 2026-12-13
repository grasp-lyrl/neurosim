"""Export the depth model, its recurrent variant, or F3 alone, to an AOTI package for the Orin.

    CUDA_HOME=/usr/local/cuda-12.8 python -m scripts.export_f3_aoti \
        --conf applications/f3_depth_training/configs/depth_training_config_voltmeter_50ms.yml \
        --ckpt outputs/<run>/models/best_weights.pth --out /tmp/depth.pt2

`--module split` packages the recurrent variant as two models, so the memory can take every
window while only some are decoded: `model` writes the memory, and the decoder its metadata names
reads it back through F3's upsampling and DAv2.
"""

import argparse
import statistics
import time

import torch
import torch.nn as nn
import yaml
from torch._inductor.package import load_package, package_aoti

from applications.f3_depth_training.nets import (
    F3,
    EventFFDepthAnythingV2,
    RecurrentEventFFDepthAnythingV2,
    get_resize_shapes,
    predict_full_frame,
    predict_full_frame_recurrent,
)

CHECK_TICKS = 16
DECODER = "decoder"


class Field(nn.Module):
    """F3 alone: events [N, 4] -> feature field, autocast where the tracer can see it."""

    def __init__(self, f3: F3):
        super().__init__()
        self.f3 = f3

    def forward(self, events, counts):
        with torch.autocast("cuda", torch.bfloat16):
            return self.f3(events[:, :3], counts)


class Frame(nn.Module):
    """The whole model: events [N, 4] -> disparity [1, H, W], aspect preserved."""

    def __init__(self, model: EventFFDepthAnythingV2, height: int, width: int):
        super().__init__()
        self.model, self.height, self.width = model, height, width

    def forward(self, events, counts):
        with torch.autocast("cuda", torch.bfloat16):
            return predict_full_frame(
                self.model, events, counts, self.height, self.width
            )


class RecurrentFrame(nn.Module):
    """One tick of the memory model: events, memory, restart flag -> disparity, new memory."""

    def __init__(self, model: RecurrentEventFFDepthAnythingV2, height: int, width: int):
        super().__init__()
        self.model, self.height, self.width = model, height, width

    def forward(self, events, counts, state, fresh):
        with torch.autocast("cuda", torch.bfloat16):
            disparity, state = predict_full_frame_recurrent(
                self.model, events, counts, state, fresh, self.height, self.width
            )
        # The package reads inputs in their traced layout, unchecked; the convs emit channels-last.
        return disparity, tuple(s.contiguous() for s in state)


class MemoryWrite(nn.Module):
    """The split's every-window half: events, memory, restart flag -> hash field, new memory."""

    def __init__(self, model: RecurrentEventFFDepthAnythingV2):
        super().__init__()
        self.model = model

    def forward(self, events, counts, state, fresh):
        with torch.autocast("cuda", torch.bfloat16):
            field, state = self.model.write_memory(events, counts, state, fresh)
        # The decoder reads both in their traced layout, and the hash field is a transposed view.
        return field.contiguous(), tuple(s.contiguous() for s in state)


class Decoder(nn.Module):
    """The split's other half, for decoded windows only: hash field, memory -> disparity [1, H, W]."""

    def __init__(self, model: RecurrentEventFFDepthAnythingV2, height: int, width: int):
        super().__init__()
        self.model = model
        self.size = get_resize_shapes(height, width, model.size, 14)

    def forward(self, field, state):
        with torch.autocast("cuda", torch.bfloat16):
            return self.model.decode(self.model.read_memory(field, state), self.size)


class SplitPackage:
    """A split package's two models run as the node runs them, outputs passed on as they come out."""

    def __init__(self, path: str):
        self.memory, self.decoder = (load_package(path, n) for n in ("model", DECODER))

    def __call__(self, events, counts, state, fresh):
        field, state = self.memory(events, counts, state, fresh)
        return self.decoder(field, state), state


def aoti_files(module: nn.Module, inputs: tuple, shapes, metadata: dict) -> list:
    """One model compiled to be packaged beside another."""
    program = torch.export.export(module, inputs, dynamic_shapes=shapes)
    return torch._inductor.aot_compile(
        program.module(),
        inputs,
        options={"aot_inductor.package": True, "aot_inductor.metadata": metadata},
    )


def package_split(model, inputs, shapes, metadata, height, width, out) -> str:
    """The recurrent model as `model`, run on every window, and the decoder it names beside it."""
    memory = MemoryWrite(model)
    written = memory(*inputs)
    files = {
        "model": aoti_files(memory, inputs, shapes, {**metadata, "decoder": DECODER}),
        DECODER: aoti_files(Decoder(model, height, width), written, None, {}),
    }
    return package_aoti(out, files)


def build(args, device) -> tuple[nn.Module, int, int]:
    """The module to export (for the split, the whole it is checked against), and its sensor."""
    conf = yaml.safe_load(open(args.conf))
    if args.module == "f3":
        f3 = F3.from_config(args.conf)
        if args.ckpt:
            from applications.f3_depth_training.nets import load_f3_weights

            load_f3_weights(f3, args.ckpt)
        w, h, _ = f3.frame_sizes
        return Field(f3).to(device).eval(), h, w

    dav2 = {k: v for k, v in conf["dav2_config"].items() if k != "ckpt"}
    recurrent = args.module in ("recurrent", "split")
    net = RecurrentEventFFDepthAnythingV2 if recurrent else EventFFDepthAnythingV2
    model = net(conf["eventff"]["config"], dav2)
    if args.ckpt:
        from applications.f3_depth_training.nets import load_depth_weights

        state = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)
        load_depth_weights(model, state.get("model", state))
    w, h, _ = model.eventff.frame_sizes
    wrapper = RecurrentFrame if recurrent else Frame
    return wrapper(model.to(device).eval(), h, w), h, w


def example(count: int, w: int, h: int, device):
    """One tick on whole pixels and whole age buckets, as the loader delivers it."""
    events = torch.rand(count, 4, device=device)
    events[:, 0] = torch.randint(0, w, (count,), device=device) / w
    events[:, 1] = torch.randint(0, h, (count,), device=device) / h
    return events, torch.tensor([count], dtype=torch.int32, device=device)


def restart_flag(value: bool, device) -> torch.Tensor:
    return torch.tensor([value], device=device)


def rollout(fn, windows, state):
    """Memory carried through `windows` from a restart: the last disparity and memory."""
    for tick, (events, counts) in enumerate(windows):
        disparity, state = fn(
            events, counts, state, restart_flag(tick == 0, events.device)
        )
    return disparity, state


def median_ms(fn, repeats: int) -> float:
    """Median milliseconds per call, after a warmup."""
    for _ in range(8):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--conf", required=True, help="training config for `depth`, F3 yaml for `f3`"
    )
    parser.add_argument(
        "--module",
        choices=["depth", "recurrent", "split", "f3"],
        default="depth",
        help="split: the recurrent model's memory and decoder as two models in one package",
    )
    parser.add_argument(
        "--ckpt", help="weights; random if omitted, for a shape-only export"
    )
    parser.add_argument("--out", required=True, help="where to write the .pt2 package")
    parser.add_argument(
        "--events", type=int, default=400_000, help="event count to trace with"
    )
    parser.add_argument(
        "--check",
        type=int,
        nargs="*",
        default=[100_000, 2_000_000],
        help="event counts to verify the package against eager at",
    )
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    # The autotuner benchmarks kernels on random values for every graph input, and the
    # scatter's indices only lie in range for a real tick, so it asserts device-side.
    torch._inductor.config.triton.autotune_at_compile_time = False
    # Weights become constants, so autocast's fp32 -> bf16 weight casts are done once at
    # compile time instead of on every call.
    torch._inductor.config.freezing = True
    torch.set_float32_matmul_precision("high")

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    module, h, w = build(args, device)

    split = args.module == "split"
    recurrent = args.module in ("recurrent", "split")
    inputs = example(args.events, w, h, device)
    shapes = ({0: torch.export.Dim("n_events", min=2)}, None)
    metadata = {}
    if recurrent:
        state = module.model.initial_state(1, device)
        inputs += (state, restart_flag(True, device))
        shapes += ((None,) * len(state), None)
        metadata["memory_shapes"] = ";".join("x".join(map(str, s.shape)) for s in state)
    with torch.no_grad():
        if split:
            path = package_split(module.model, inputs, shapes, metadata, h, w, args.out)
        else:
            program = torch.export.export(module, inputs, dynamic_shapes=shapes)
            path = torch._inductor.aoti_compile_and_package(
                program,
                package_path=args.out,
                inductor_configs={"aot_inductor.metadata": metadata},
            )
    print(f"wrote {path}")

    runner = SplitPackage(path) if split else torch._inductor.aoti_load_package(path)
    print(f"{'events':>10}{'AOTI ms':>10}{'eager ms':>10}   max |delta|")
    for count in args.check:
        with torch.no_grad():
            if recurrent:
                windows = [example(count, w, h, device) for _ in range(CHECK_TICKS)]
                start = module.model.initial_state(1, device)
                ours, state = rollout(runner, windows, start)
                theirs, _ = rollout(module, windows, start)
                inputs = (*windows[-1], state, restart_flag(False, device))
            else:
                inputs = example(count, w, h, device)
                ours, theirs = runner(*inputs), module(*inputs)
            gap = (ours - theirs).abs().max()
            aoti = median_ms(lambda: runner(*inputs), 20)
            eager = median_ms(lambda: module(*inputs), 20)
        print(f"{count:>10,}{aoti:>10.2f}{eager:>10.2f}   {gap:.2e}", flush=True)
    if split:
        written = runner.memory(*inputs)
        decoder = median_ms(lambda: runner.decoder(*written), 20)
        print(
            f"of the AOTI ms, the decoder's {decoder:.2f} ms is spent on decoded windows only"
        )


if __name__ == "__main__":
    main()
