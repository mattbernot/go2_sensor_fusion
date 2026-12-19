import argparse
import gc
import hashlib
import math
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import COCO, RESULTS, STAGES, append_summary, completed, cuda_environment, experiment, failure, replace_rows
from models import MODELS, MODEL_FIELDS, coco_names, describe, engine_metadata, identify, load_model, runtime_arguments
from validation import official_val_names

IMGSZ = 640
BATCH = 1
DEVICE = 0
CONF = 0.30
HALF = False
NUM_IMAGES = 200
WARMUP = 20
REPEATS = 3
SEED = 42
IOU = 0.7
MAX_DET = 300
SAMPLE_MS = 200


TIMING_FIELDS = [
    "Preprocess_ms", "Inference_ms", "Postprocess_ms", "Stage_sum_ms", "Processing_Jetson_ms"
]
SYSTEM_METRICS = {
    "CPU_pct": "psutil.cpu_percent()",
    "GPU_pct": "tegrastats GR3D_FREQ",
    "System_RAM_MiB": "psutil.virtual_memory()",
    "Process_RAM_MiB": "psutil.Process().memory_info()",
    "CPU_temp_C": "tegrastats cpu",
    "GPU_temp_C": "tegrastats gpu",
}


PERFORMANCE_FIELDS = MODEL_FIELDS + [
    "Device",
    "Batch",
    "Images",
    "Repeats",
    "Processed_images",
    "Run_ID",
    "Warmup",
    *TIMING_FIELDS,
    "Median_ms",
    "Std_ms",
    "P95_ms",
    "FPS",
    "Measurement_seconds",
    *(f"{name}_{suffix}" for name in SYSTEM_METRICS for suffix in ("avg", "max", "samples")),
    "Status",
    "Error",
]


RAW_FIELDS = [
    "Model",
    "Group",
    "Model_format",
    "Precision_mode",
    "Image_size",
    "Artifact",
    "Artifact_SHA256",
    "Run_ID",
    "Repeat",
    "Image",
    "Batch_index",
    *TIMING_FIELDS,
]
RAW_KEY = ("Model", "Run_ID", "Artifact_SHA256", "Artifact")


def image_list(folder, count): #slike coco2017
    if not 1 <= count <= 5000:
        raise ValueError("Število slik mora biti med 1 in 5000.")
    if SEED == 42 and count == 200:
        file = Path(__file__).with_name("performance_images.txt")
    else:
        file = Path(__file__).with_name(f"performance_images_{SEED}_{count}.txt")
    expected = random.Random(SEED).sample(official_val_names(), count)
    if not file.is_file():
        file.write_text("\n".join(expected) + "\n", encoding="utf-8")
    names = file.read_text(encoding="utf-8").splitlines()
    if names != expected:
        raise ValueError(
            f"{file}: seznam se razlikuje od fiksnega vzorca {count} slik COCO val2017."
        )
    unavailable = [name for name in names if not (folder / name).is_file()]
    if unavailable:
        raise FileNotFoundError(
            f"{folder}: manjka {len(unavailable)} slik s seznama, na primer {unavailable[0]}."
        )
    return file, names


def query(*command):
    if not shutil.which(command[0]):
        return None
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=5, check=True)
        return result.stdout.strip() or None
    except (subprocess.SubprocessError, OSError):
        return None


def read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None

# get l4t version

def platform_metadata(psutil):
    power_info = query("nvpmodel", "-q")
    version = read_text("/etc/nv_tegra_release")
    l4t = query("dpkg-query", "-W", "-f=${Version}", "nvidia-l4t-core")
    jetpack = query("dpkg-query", "-W", "-f=${Version}", "nvidia-jetpack")
    board = read_text("/proc/device-tree/model")
    temperatures = {}

    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        kind = (read_text(zone / "type") or "").lower()
        temp = read_text(zone / "temp")
        if temp and re.fullmatch(r"-?\d+", temp):
            temperatures[kind] = int(temp) / 1000
    memory = psutil.virtual_memory()

    for name, value in (("JetPack", jetpack), ("L4T", l4t or version), ("način porabe", power_info),
                        ("začetna temperatura", temperatures)):
        if not value:
            print(f"Podatek ni dostopen ({name}).")

    return {
        "board": board.strip("\0") if board else None,
        "jetpack": jetpack,
        "l4t": l4t or version,
        "power_mode": power_info,
        "system_ram_total_mib": memory.total / 2**20,
    }, {
        "system_ram_available_mib": memory.available / 2**20,
        "temperature_zones_c": temperatures,
    }

# tegrastats
def tegrastats_values(line):
    gpu = re.search(r"\bGR3D_FREQ\s+(\d+(?:\.\d+)?)%", line)
    if gpu:
        yield "GPU_pct", float(gpu[1])
    for sensor in ("CPU", "GPU"):
        match = re.search(rf"\b{sensor}@(-?\d+(?:\.\d+)?)C\b", line, re.IGNORECASE)
        if match:
            yield f"{sensor}_temp_C", float(match[1])


class Sampler:

    def __init__(self, psutil):
        self.psutil = psutil
        self.process = psutil.Process()
        self.values = {name: [] for name in SYSTEM_METRICS}
        self.stop = threading.Event()
        self.system_thread = threading.Thread(target=self.sample_system)
        self.tegra = None
        self.tegra_thread = None
        self.tegra_reason = "tegrastats ni v PATH"


    def sample_system(self):
        self.psutil.cpu_percent(interval=None)
        while not self.stop.wait(SAMPLE_MS / 1000):
            self.values["CPU_pct"].append(self.psutil.cpu_percent(interval=None))
            self.values["System_RAM_MiB"].append(self.psutil.virtual_memory().used / 2**20)
            try:
                self.values["Process_RAM_MiB"].append(self.process.memory_info().rss / 2**20)
            except self.psutil.Error:
                pass

    def sample_tegra(self):
        for line in self.tegra.stdout:
            if self.stop.is_set():
                break
            for name, value in tegrastats_values(line):
                self.values[name].append(value)


    def __enter__(self):
        tegra_path = shutil.which("tegrastats")
        if tegra_path:
            try:
                self.tegra = subprocess.Popen(
                    [tegra_path, "--interval", str(SAMPLE_MS)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
                self.tegra_thread = threading.Thread(target=self.sample_tegra)
                self.tegra_thread.start()
                self.tegra_reason = "tegrastats v merilnem oknu ni vrnil tega podatka"
            except OSError as error:
                self.tegra_reason = str(error)
        self.system_thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        if self.tegra is not None:
            if self.tegra.poll() is None:
                self.tegra.terminate()
                try:
                    self.tegra.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.tegra.kill()
                    self.tegra.wait()
            self.tegra_thread.join()
            self.tegra.stdout.close()
        self.system_thread.join()


    def summary(self):
        result = {}
        for name, values in self.values.items():
            if values:
                result.update({f"{name}_avg": statistics.mean(values), f"{name}_max": max(values)})
            else:
                reason = self.tegra_reason if name in {
                    "GPU_pct", "CPU_temp_C", "GPU_temp_C"
                } else "ni vzorca med napovedmi"
                print(f"{name} ({SYSTEM_METRICS[name]}): {reason}.")
            result[f"{name}_samples"] = len(values)
        return result


def measure(model, row, images, names, torch, psutil):
    options = dict(
        imgsz=IMGSZ,
        device=DEVICE,
        conf=CONF,
        iou=IOU,
        max_det=MAX_DET,
        rect=False,
        augment=False,
        agnostic_nms=False,
        verbose=False,
        save=False,
        save_txt=False,
        show=False,
        retina_masks=False,
        **runtime_arguments(row, HALF),
    )
    batch = row["Batch"]
    if row["Model_format"] == "PyTorch" and row["Group"] == "YOLOE-seg":
        categories = coco_names()
        model.set_classes(categories, model.get_text_pe(categories))

    sources = [images[start:start + batch] for start in range(0, len(images), batch)]

    for index in range(WARMUP):
        model.predict(sources[index % len(sources)], **options)
    torch.cuda.synchronize(DEVICE)
    head = "end_to_end" if getattr(model.predictor.model, "end2end", False) else "external_nms"
    if head != row["Head"]:
        raise ValueError(f"{head} in {row['Head']} sta različna.")

    raw = []
    with Sampler(psutil) as sampler:
        start = time.perf_counter()
    
        for repetition in range(1, REPEATS + 1):
            for index, batch_images in enumerate(sources):
                torch.cuda.synchronize(DEVICE)
                before = time.perf_counter()

                predictions = model.predict(batch_images, **options)
                torch.cuda.synchronize(DEVICE)
                duration = (time.perf_counter() - before) * 1000

                if len(predictions) != len(batch_images):
                    raise ValueError("Število napovedi se razlikuje od števila vhodnih slik.")
                for offset, result in enumerate(predictions):
                    times = {
                        f"{stage.capitalize()}_ms": float(result.speed[stage])
                        for stage in STAGES
                    }
                    raw.append({
                        **row,
                        **times,
                        "Stage_sum_ms": sum(times.values()),
                        "Processing_Jetson_ms": duration / len(batch_images),
                        "Image": names[index * batch + offset],
                        "Repeat": repetition,
                        "Batch_index": index + 1,
                    })
                del predictions, result
        elapsed = time.perf_counter() - start

    latency = [item["Processing_Jetson_ms"] for item in raw]
    return raw, {
        **{
            field: statistics.mean(item[field] for item in raw)
            for field in TIMING_FIELDS
        },
        **sampler.summary(),
        "Median_ms": statistics.median(latency),
        "Std_ms": statistics.pstdev(latency),
        "P95_ms": statistics.quantiles(latency, n=100, method="inclusive")[94]
        if len(latency) > 1 else latency[0],
        "FPS": len(raw) / elapsed,
        "Measurement_seconds": elapsed,
        "Processed_images": len(raw),
    }


def run(sources, output, raw_output, folder, count):
    image_file, names = image_list(folder, count)
    if WARMUP < 1 or REPEATS < 1 or BATCH < 1:
        raise ValueError("WARMUP, REPEATS in BATCH morajo biti pozitivni.")
    environment = cuda_environment(DEVICE)
    import cv2
    import psutil
    import torch
    from ultralytics.utils.torch_utils import init_seeds

    jetson, startup = platform_metadata(psutil)
    environment.update(jetson)
    print(f"JetPack/L4T {jetson['jetpack'] or jetson['l4t'] or 'ni podatka'}")
    print(f"Način porabe {jetson['power_mode'] or 'ni podatka'}")

    settings = dict(
        imgsz=IMGSZ,
        batch=BATCH,
        conf=CONF,
        iou=IOU,
        max_det=MAX_DET,
        half=HALF,
        num_images=count,
        warmup=WARMUP,
        repeats=REPEATS,
        seed=SEED,
        sample_ms=SAMPLE_MS,
        rect=False,
        images_sha256=hashlib.sha256("\n".join(names).encode()).hexdigest(),
        image_list=image_file.name,
        agnostic_nms=False,
        head_26_pt="end_to_end",
    )
    run_id = experiment(output, settings, environment, startup)
    images = []
    for name in names:
        image = cv2.imread(str(folder / name), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Slike {folder / name} ni mogoče dekodirati.")
        images.append(image)

    for source in sources:
        row = identify(source, IMGSZ, HALF)
        row.update(
            Run_ID=run_id,
            Device=environment["gpu"],
            Batch=BATCH,
            Images=count,
            Repeats=REPEATS,
            Warmup=WARMUP
        )
        model = None
        try:
            path, identity = describe(source, IMGSZ, HALF)
            row.update(identity)
            if row["Model_format"] == "TensorRT":
                row["Batch"] = int(engine_metadata(path).get("batch", 1))
            if row["Batch"] < 1 or count % row["Batch"]:
                raise ValueError(
                    f"Število slik {count} mora biti večkratnik velikosti paketa {row['Batch']}."
                )
            
            if completed(output, run_id, row):
                print(f"{row['Artifact']}: že izmerjen.")
                continue
            
            init_seeds(SEED, deterministic=False)
            print(f"Merim {row['Artifact']} ({count} slik, {REPEATS} ponovitve).")
            model = load_model(path, row)
            raw, results = measure(model, row, images, names, torch, psutil)
            replace_rows(raw_output, RAW_FIELDS, raw, RAW_KEY)
            row.update(results, Status="OK")
            print(f"{row['Artifact']}: {row['Processing_Jetson_ms']:.2f} ms, {row['FPS']:.2f} FPS.")
        
        except Exception as error:
            failure(row, error)
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
        append_summary(output, PERFORMANCE_FIELDS, row)


def add_performance_arguments(parser):
    default_images = COCO / "images" / "val2017"
    if not default_images.is_dir():
        default_images = Path.home() / "datasets" / "coco" / "images" / "val2017"
    parser.add_argument(
        "--images", type=Path, default=default_images, help="Mapa s slikami val2017."
    )
    parser.add_argument(
        "--num-images", type=int, default=NUM_IMAGES, help="Velikost fiksne podmnožice."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Merjenje zmogljivosti segmentacijskih modelov na Jetsonu."
    )
    add_performance_arguments(parser)
    parser.add_argument(
        "--engine", type=Path, nargs="+", help="Izmeri samo podane izvoze TensorRT."
    )
    parser.add_argument(
        "--prepare-images",
        action="store_true",
        help="Preveri ali zapiši seznam slik brez merjenja."
    )
    args = parser.parse_args()
    if args.prepare_images:
        path, names = image_list(args.images, args.num_images)
        print(f"{len(names)} slik v {path}.")
        return

    #podatke zapiši v csv datoteko
    
    if args.engine:
        if any(path.suffix.lower() != ".engine" for path in args.engine):
            parser.error("--engine sprejme samo datoteke .engine.")
        run(
            args.engine, RESULTS / "performance_tensorrt_jetson.csv",
            RESULTS / "performance_raw_tensorrt_jetson.csv", args.images, args.num_images
        )
    else:
        run(
            MODELS, RESULTS / "performance_jetson.csv", RESULTS / "performance_raw_jetson.csv",
            args.images, args.num_images
        )


if __name__ == "__main__":
    main()
