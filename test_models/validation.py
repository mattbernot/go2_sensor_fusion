import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from common import STAGES, append_summary, completed, cuda_environment, experiment, failure
from models import MODEL_FIELDS, coco_names, describe, engine_metadata, identify, load_model, runtime_arguments


def official_val_names():
    index = Path(__file__).with_name('datasets') / 'val2017.txt'
    return sorted(
        Path(line).name for line in index.read_text(encoding='utf-8').splitlines() if line.strip()
    )


def dataset_yaml(coco, names, filename):
    import yaml

    coco = coco.resolve()
    images = coco / 'images' / 'val2017'
    labels = coco / 'labels' / 'val2017'
    missing = next((name for name in names if not (images / name).is_file()), None)

    if missing:
        raise FileNotFoundError(f'Missing COCO image: {images / missing}')
    
    if not labels.is_dir() or not any(labels.glob('*.txt')):
        raise FileNotFoundError(f'Missing COCO-Seg polygon labels: {labels}')
    
    image_list = filename.with_name('validation-images.txt')
    image_list.write_text(
        '\n'.join((images / name).as_posix() for name in names) + '\n', encoding='utf-8'
    )
    filename.write_text(
        yaml.safe_dump(
            dict(
                path=str(coco),
                train=str(image_list),
                val=str(image_list),
                names=dict(enumerate(coco_names()))
            )
        ),
        encoding='utf-8'
    )
    return labels


def metric_columns(metrics):
    result = {}
    for prefix, section in (('Box', metrics.box), ('Mask', metrics.seg)):
        values = dict(
            mAP50_95=section.map,
            mAP50=section.map50,
            Precision=section.mp,
            Recall=section.mr,
            F1=section.f1.mean() if len(section.f1) else 0
        )
        result.update({f'{prefix}_{key}_pct': 100 * float(value) for key, value in values.items()})
    times = {f'{stage.capitalize()}_ms': metrics.speed[stage] for stage in STAGES}
    return {**result, **times, 'Processing_RTX_ms': sum(times.values())}


def validate_models(sources, output, coco, settings):
    names = official_val_names()
    device = settings['device']
    environment = cuda_environment(device)
    options = dict(
        settings, rect=False, augment=False, plots=False, save_json=False, agnostic_nms=False
    )
    with TemporaryDirectory() as directory:
        dataset = Path(directory) / 'coco_validation.yaml'
        labels = dataset_yaml(coco, names, dataset)
        digest = hashlib.sha256()

        for name in names:
            label = labels / Path(name).with_suffix('.txt')
            digest.update(name.encode() + b'\0')
            if label.is_file():
                digest.update(label.read_bytes())
        run_id = experiment(
            output, dict(options, dataset=str(coco.resolve()), labels_sha256=digest.hexdigest()),
            environment
        )

        for source in sources:
            row = identify(source, settings['imgsz'], settings['half'])
            row.update(
                Run_ID=run_id,
                Device=environment['gpu'],
                Batch=settings['batch'],
                Images=len(names),
                Evaluation_mode='class_agnostic' if row['Group'].endswith('-pf') else 'multiclass'
            )
            try:
                path, identity = describe(source, settings['imgsz'], settings['half'])
                row.update(identity)
                if completed(output, run_id, row):
                    continue
                if row['Model_format'] == 'TensorRT':
                    if row['Vocabulary'] == 'custom':
                        raise ValueError('COCO accuracy requires an engine with COCO class order.')
                    row['Batch'] = int(engine_metadata(path).get('batch', 1))
                model = load_model(path, row)
                args = dict(
                    options,
                    data=str(dataset),
                    batch=row['Batch'],
                    split='val',
                    single_cls=row['Evaluation_mode'] == 'class_agnostic',
                    project=str(output.parent),
                    name='validation'
                )
                
                args.update(runtime_arguments(row, settings['half']))
                row.update(metric_columns(model.val(**args)), Status='OK')
            except Exception as error:
                failure(row, error)

            fields = MODEL_FIELDS + ['Evaluation_mode', 'Device', 'Batch', 'Images', 'Run_ID']
            fields += [
                f'{prefix}_{metric}_pct' for prefix in ('Box', 'Mask')
                for metric in ('mAP50_95', 'mAP50', 'Precision', 'Recall', 'F1')
            ]
            fields += [f'{stage.capitalize()}_ms' for stage in STAGES]
            append_summary(output, fields + ['Processing_RTX_ms', 'Status', 'Error'], row)
