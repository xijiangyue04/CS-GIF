import argparse
import time

import torch

from models.curvenet_cls import CurveNet as ClsCurveNet
from models.curvenet_seg import CurveNet as SegCurveNet


def humanize(num):
    units = ["", "K", "M", "G", "T"]
    value = float(num)
    for unit in units:
        if abs(value) < 1000.0:
            return f"{value:.3f}{unit}"
        value /= 1000.0
    return f"{value:.3f}P"


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def build_model_and_inputs(args, device):
    if args.task == "cls":
        model = ClsCurveNet(num_classes=args.num_classes, k=args.k).to(device)
        inputs = (torch.randn(args.batch_size, 3, args.num_points, device=device),)
    elif args.task == "seg":
        model = SegCurveNet(num_classes=args.num_classes, category=args.category, k=args.k).to(device)
        xyz = torch.randn(args.batch_size, 3, args.num_points, device=device)
        label = torch.zeros(args.batch_size, args.category, device=device)
        label[:, 0] = 1.0
        inputs = (xyz, label)
    else:
        raise ValueError(f"Unsupported task: {args.task}")

    model.eval()
    return model, inputs


def profile_with_thop(model, inputs):
    try:
        from thop import profile
    except ImportError:
        return None

    macs, params = profile(model, inputs=inputs, verbose=False)
    return macs * 2, params


def profile_with_torch_profiler(model, inputs, device):
    if not hasattr(torch, "profiler"):
        return None

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    with torch.no_grad():
        if device.type == "cuda":
            torch.cuda.synchronize()

        with torch.profiler.profile(activities=activities, with_flops=True) as prof:
            model(*inputs)

        if device.type == "cuda":
            torch.cuda.synchronize()

    flops = sum(event.flops for event in prof.key_averages() if event.flops is not None)
    return flops


def measure_latency(model, inputs, device, warmup, repeat):
    with torch.no_grad():
        for _ in range(warmup):
            model(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(repeat):
            model(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    batch_latency_ms = elapsed * 1000.0 / repeat
    sample_latency_ms = batch_latency_ms / inputs[0].shape[0]
    throughput = inputs[0].shape[0] * repeat / elapsed
    return batch_latency_ms, sample_latency_ms, throughput


def main():
    parser = argparse.ArgumentParser(description="Profile CurveNet parameters, FLOPs, and inference latency.")
    parser.add_argument("--task", choices=["cls", "seg"], default="cls")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_points", type=int, default=None)
    parser.add_argument("--num_classes", type=int, default=None)
    parser.add_argument("--category", type=int, default=16)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeat", type=int, default=200)
    args = parser.parse_args()

    defaults = {
        "cls": {"num_points": 1024, "num_classes": 40, "k": 20},
        "seg": {"num_points": 2048, "num_classes": 50, "k": 32},
    }
    for name, value in defaults[args.task].items():
        if getattr(args, name) is None:
            setattr(args, name, value)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model, inputs = build_model_and_inputs(args, device)
    total_params, trainable_params = count_parameters(model)

    print(f"task: {args.task}")
    print(f"device: {device}")
    print(f"input: batch={args.batch_size}, points={args.num_points}")
    print(f"total params: {total_params} ({humanize(total_params)})")
    print(f"trainable params: {trainable_params} ({humanize(trainable_params)})")

    thop_result = profile_with_thop(model, inputs)
    if thop_result is not None:
        flops, thop_params = thop_result
        print(f"FLOPs by thop: {flops} ({humanize(flops)})")
        print(f"MACs by thop: {flops / 2} ({humanize(flops / 2)})")
        print(f"params by thop: {int(thop_params)} ({humanize(thop_params)})")
    else:
        flops = profile_with_torch_profiler(model, inputs, device)
        if flops is not None and flops > 0:
            print(f"FLOPs by torch.profiler: {flops} ({humanize(flops)})")
            print("note: torch.profiler only counts supported ops, mainly conv/matmul.")
        else:
            print("FLOPs: unavailable. Install thop or use a PyTorch build with profiler FLOP support.")

    batch_ms, sample_ms, throughput = measure_latency(model, inputs, device, args.warmup, args.repeat)
    print(f"inference latency per batch: {batch_ms:.3f} ms")
    print(f"inference latency per sample: {sample_ms:.3f} ms")
    print(f"throughput: {throughput:.2f} samples/s")


if __name__ == "__main__":
    main()
