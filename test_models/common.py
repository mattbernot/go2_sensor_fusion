import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import platform

ROOT = Path(__file__).resolve().parents[1]
COCO = Path(__file__).with_name('datasets') / 'coco'
RESULTS = Path(__file__).with_name('results')
STAGES = ('preprocess', 'inference', 'postprocess')
RUN_KEY = ('Run_ID', 'Artifact', 'Artifact_SHA256')


def cuda_environment(device):
    import torch
    import torchvision
    import ultralytics

    if not torch.cuda.is_available():
        raise RuntimeError('This benchmark needs CUDA PyTorch.')
    gpu = torch.cuda.get_device_properties(device)
    return dict(
        os=platform.platform(),
        python=platform.python_version(),
        pytorch=torch.__version__,
        torchvision=torchvision.__version__,
        ultralytics=ultralytics.__version__,
        cuda=torch.version.cuda,
        gpu=gpu.name,
        gpu_index=device,
        gpu_addressable_memory_mib=gpu.total_memory / 2**20,
        pytorch_tf32=torch.backends.cuda.matmul.allow_tf32
    )


def experiment(output, settings, environment, startup=None):
    record = dict(settings=settings, environment=environment)
    data = json.dumps(record, sort_keys=True).encode()

    # Ponoven zagon z istimi nastavitvami dobi isti ID. Čas zagona pride šele spodaj.
    run_id = hashlib.sha256(data).hexdigest()[:20]
    path = output.with_name(f'{output.stem}_{run_id}.json')
    path.parent.mkdir(parents=True, exist_ok=True)

    if startup is not None:
        history = json.loads(path.read_text(encoding='utf-8')).get('startup_history',
                                                                   []) if path.exists() else []
        history.append(dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), **startup))
        record['startup_history'] = history
    path.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    return run_id


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file, delimiter=';'))


def completed(path, run_id, row):
    return any(
        old.get('Status') == 'OK' and old.get('Run_ID') == run_id
        and all(old.get(key) == row.get(key) for key in RUN_KEY[1:]) for old in read_rows(path)
    )


def replace_rows(path, fields, rows, key):
    keys = {tuple(str(row[field]) for field in key) for row in rows}
    remaining = [
        row for row in read_rows(path) if tuple(row.get(field) for field in key) not in keys
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')

    with temp.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=fields, delimiter=';', extrasaction='ignore')
        writer.writeheader()
        writer.writerows(remaining)
        writer.writerows(rows)
    temp.replace(path)


def append_summary(path, fields, row):
    replace_rows(path, fields, [row], RUN_KEY)


def failure(row, error):
    row.update(Status='Error', Error=str(error))
    print(f'{row["Artifact"]}: {error}', flush=True)
