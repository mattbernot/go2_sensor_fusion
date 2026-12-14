import hashlib
import json
from pathlib import Path
import re
import sys

from common import ROOT

sys.path.append(str(ROOT))
from target_models import COCO

MODELS = [ #vsi seg
    f'{family}{size}-seg.pt' for family, sizes in (
        ('yolov8', 'nsmlx'),
        ('yolov9', 'ce'),
        ('yolo11', 'nsmlx'),
        ('yolo26', 'nsmlx'),
        ('yoloe-v8', 'sml'),
        ('yoloe-11', 'sml'),
        ('yoloe-26', 'nsmlx'),
    ) for size in sizes
]
MODELS += [name.replace('-seg.pt', '-seg-pf.pt') for name in MODELS if name.startswith('yoloe-')]
MODEL_FIELDS = [
    'Model', 'Group', 'Model_format', 'Precision_mode', 'Image_size', 'Head', 'Vocabulary',
    'Checkpoint_SHA256', 'Export_protocol', 'Artifact', 'Artifact_SHA256'
]


def coco_names():
    return list(COCO)


def engine_metadata(path):
    sidecar = path.with_suffix('.json')
    return json.loads(sidecar.read_text(encoding='utf-8')) if sidecar.is_file() else {}


def identify(source, imgsz, half):
    path = Path(source)
    match = re.match(
        r'^((?:yolov8|yolov9|yolo11|yolo26|yoloe-v8|yoloe-11|yoloe-26)[a-z]-seg(?:-pf)?)', path.stem
    )
    model = match[1] + '.pt' if match else path.stem + '.pt'
    prompt_free = model.endswith('-pf.pt')
    group = 'YOLO-seg'
    if prompt_free:
        group = 'YOLOE-seg-pf'
        
    elif model.startswith('yoloe-'):
        group = 'YOLOE-seg'
    engine = path.suffix.lower() == '.engine'
    return dict(
        Model=model,
        Group=group,
        Model_format='TensorRT' if engine else 'PyTorch',
        Precision_mode='FP16' if half else 'FP32',
        Image_size=imgsz,
        Head='end_to_end' if model.startswith(('yolo26', 'yoloe-26')) else 'external_nms',
        Vocabulary='builtin' if prompt_free else 'COCO80',
        Checkpoint_SHA256='',
        Export_protocol='',
        Artifact=path.name,
        Artifact_SHA256=''
    )


def describe(source, imgsz, half):
    path = Path(source)
    row = identify(source, imgsz, half)
    if path.suffix.lower() not in ('.pt', '.engine'):
        raise ValueError(f'Unsupported model format: {path}')
    
    if not path.is_file() and path.name in MODELS and path == Path(path.name):
        from ultralytics.utils.downloads import attempt_download_asset

        path = ROOT / 'models' / path.name
        path.parent.mkdir(parents=True, exist_ok=True)
        path = Path(attempt_download_asset(path))
    with path.open('rb') as file:
        # velike uteži preberem po kosih, da jih ne držim dvakrat v pomnilniku.

        digest = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)

    row['Artifact_SHA256'] = digest.hexdigest()
    if row['Model_format'] == 'PyTorch':
        row['Checkpoint_SHA256'] = row['Artifact_SHA256']
    else:
        meta = engine_metadata(path)
        size = meta.get('imgsz', imgsz)

        if size not in (imgsz, [imgsz, imgsz]):
            raise ValueError(f'{path.name} requires input size {size}.')
        
        if meta.get('classes') and meta['classes'] != coco_names():
            row['Vocabulary'] = 'custom'

        row.update(
            Head=meta.get('head', row['Head']),
            Checkpoint_SHA256=meta.get('checkpoint_sha256', ''),
            Export_protocol=meta.get('export_protocol', ''),
            Precision_mode='FP16' if meta.get('half', 'fp16' in path.stem.lower()) else 'FP32'
        )
    return path, row


def load_model(path, row):
    from ultralytics import YOLO, YOLOE

    if row['Model_format'] == 'PyTorch' and row['Group'].startswith('YOLOE'):
        return YOLOE(str(path))
    return YOLO(str(path), task='segment')


def runtime_arguments(row, half):
    if row['Model_format'] == 'TensorRT':
        return dict(half=row['Precision_mode'] == 'FP16')
    return dict(half=half)
