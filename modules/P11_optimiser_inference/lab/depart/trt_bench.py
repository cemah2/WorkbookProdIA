"""TensorRT on a Kaggle T4: float32, float16 and int8 against PyTorch on the GPU (step H).

Run in a Kaggle notebook with "GPU T4 x2" (one GPU is enough), after uploading as a Kaggle
dataset the files made on your VM by steps C and H1:

    best.pt                          your teacher (PJ2)
    teacher_f32in.onnx               export.py --input-dtype float32
    teacher_f32in_fp16.onnx          quantize_onnx.py --tensorrt (float16 inside)
    teacher_f32in_trt_int8.onnx      quantize_onnx.py --tensorrt (symmetric int8, QDQ)
    val_images.npy, val_labels.npy   written by bench_cpu.py in results/

    !python trt_bench.py --files /kaggle/input/<your-dataset>

TensorRT builds an "engine" per model (the fastest kernels for THIS GPU, chosen by timing
them: tens of seconds), for batches of 1 to 32. The network is strongly typed: the types of
the ONNX file decide the precision (TensorRT 11 has no other way; with TensorRT 10, the flag
STRONGLY_TYPED asks for the same behavior). Every timed call ends with a synchronization:
a GPU returns before it has finished (P09 §1).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
BATCHES = (1, 8, 32)


def profile(run, batch_sizes=BATCHES, warmup=10, iters=100) -> dict[int, dict[str, float]]:
    """The same measure as the kata P11.8 (copied here: your katas are not on Kaggle)."""
    out = {}
    for b in batch_sizes:
        for _ in range(warmup):
            run(b)
        seconds = []
        for _ in range(iters):
            start = time.perf_counter()
            run(b)
            seconds.append(time.perf_counter() - start)
        ms = np.asarray(seconds) * 1000
        out[b] = {"p50_ms": float(np.percentile(ms, 50)), "p99_ms": float(np.percentile(ms, 99)),
                  "images_per_s": b * iters / float(np.sum(seconds))}  # fmt: skip
    return out


def build_engine(onnx_path: Path, max_batch: int = 32):
    """Parse the ONNX file, build a strongly typed engine for batches 1..max_batch."""
    import tensorrt as trt  # noqa: PLC0415 (installed in the Kaggle session only)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flag = getattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED", None)
    network = builder.create_network(0 if flag is None else 1 << int(flag))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"{onnx_path.name}: ONNX parsing failed\n{errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    shapes = builder.create_optimization_profile()
    name = network.get_input(0).name
    shapes.set_shape(name, (1, 3, 96, 128), (8, 3, 96, 128), (max_batch, 3, 96, 128))
    config.add_optimization_profile(shapes)
    started = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"{onnx_path.name}: engine build failed (see the messages above)")
    seconds = time.perf_counter() - started
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    return engine, plan.nbytes / 1e6, seconds


def trt_runner(engine, max_batch: int = 32):
    """``predict(x)``: logits of a float32 CUDA batch, synchronized."""
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    in_name, out_name = names[0], names[-1]
    context = engine.create_execution_context()
    out = torch.empty((max_batch, 6), device="cuda", dtype=torch.float32)
    stream = torch.cuda.current_stream()

    def predict(x: torch.Tensor) -> torch.Tensor:
        context.set_input_shape(in_name, tuple(x.shape))
        context.set_tensor_address(in_name, x.data_ptr())
        context.set_tensor_address(out_name, out.data_ptr())
        context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return out[: len(x)]

    return predict


def torch_runner(weights: Path, half: bool):
    import models  # noqa: PLC0415 (the kit's models.py, cloned with the workbook)

    model = models.teacher(weights).cuda()

    def predict(x: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=half):
            out = model(x).float()
        torch.cuda.synchronize()
        return out

    return predict


def evaluate(predict, images: torch.Tensor) -> np.ndarray:
    chunks = [predict(images[i : i + 32]).cpu().numpy() for i in range(0, len(images), 32)]
    return np.concatenate(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="TensorRT against PyTorch on one GPU")
    parser.add_argument("--files", type=Path, required=True, help="folder of the uploaded files")
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        sys.exit("no GPU: in Kaggle, Settings > Accelerator > GPU T4 x2")
    import tensorrt as trt  # noqa: PLC0415

    print(f"GPU {torch.cuda.get_device_name(0)}, torch {torch.__version__}, "
          f"TensorRT {trt.__version__}")  # fmt: skip
    images = torch.from_numpy(np.load(args.files / "val_images.npy")).cuda().float()
    labels = np.load(args.files / "val_labels.npy")
    inputs = {b: images[:b].contiguous() for b in BATCHES}

    weights = args.files / "best.pt"
    variants = [("torch-cuda-fp32", torch_runner(weights, half=False), None),
                ("torch-cuda-fp16", torch_runner(weights, half=True), None)]  # fmt: skip
    for name, file in [("trt-fp32", "teacher_f32in.onnx"), ("trt-fp16", "teacher_f32in_fp16.onnx"),
                       ("trt-int8", "teacher_f32in_trt_int8.onnx")]:  # fmt: skip
        engine, size, seconds = build_engine(args.files / file)
        print(f"{name}: engine of {size:.1f} MB built in {seconds:.0f} s")
        variants.append((name, trt_runner(engine), size))

    reference = None
    print("| variant | b=1 p50 ms | b=1 p99 ms | b=8 p50 ms | b=32 img/s | accuracy | agreement "
          "| max abs |")  # fmt: skip
    print("|" + "---|" * 8)
    for name, predict, _ in variants:
        logits = evaluate(predict, images)
        reference = logits if reference is None else reference
        stats = profile(lambda b, p=predict: p(inputs[b]), iters=args.iters)
        agreement = float((logits.argmax(1) == reference.argmax(1)).mean())
        print(f"| {name} | {stats[1]['p50_ms']:.2f} | {stats[1]['p99_ms']:.2f} | "
              f"{stats[8]['p50_ms']:.2f} | {stats[32]['images_per_s']:.0f} | "
              f"{float((logits.argmax(1) == labels).mean()):.3f} | {agreement:.3f} | "
              f"{float(np.abs(logits - reference).max()):.2g} |", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
