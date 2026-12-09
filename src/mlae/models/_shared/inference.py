"""Adapters for COCO label-wise models and VOC2012 DiCaP."""
from pathlib import Path
import importlib, inspect, json
import torch
from torch import nn
ROOT = Path(__file__).resolve().parents[1]

class PredictionAdapter(nn.Module):

    def __init__(self, model, permutation, apply_sigmoid=True):
        super().__init__()
        self.model = model
        self.apply_sigmoid = apply_sigmoid
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        self.register_buffer('permutation', torch.tensor(permutation, dtype=torch.long))

    def forward(self, images):
        logits = self.model((images - self.mean) / self.std)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        output = logits.sigmoid() if self.apply_sigmoid else logits
        return output[:, self.permutation]

def _canonical_runtime_module(module_name):
    """Map historical source-package names to their canonical MLAE modules."""
    prefixes = (
        ("ml_model.standard_multilabel.", "mlae.models.standard_multilabel."),
        ("ml_model.federated.", "mlae.models.federated."),
    )
    for source_prefix, target_prefix in prefixes:
        if module_name.startswith(source_prefix):
            return target_prefix + module_name[len(source_prefix):]
    return module_name


def generate(name, dataset, entry, info):
    from mlae.config import ResourcePaths

    checkpoint_path = Path(info['checkpoints'][0])
    if not checkpoint_path.is_absolute():
        checkpoint_path = ResourcePaths.from_environment().root / checkpoint_path
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
    if entry['architecture'] == 'dicap':
        from mlae.models.incomplete_multilabel.dicap.runtime.models import ClasswiseModel
        config = checkpoint['config']
        model = ClasswiseModel(config['backbone'], dataset.get_number_classes(), config['dim_embed'], pretrained=False)
        permutation = list(range(dataset.get_number_classes()))
    else:
        module_name = _canonical_runtime_module(entry['runtime_module'])
        module = importlib.import_module(module_name)
        args = checkpoint.get('args', {})
        if entry['source_module'] == 'baseline_resnet':
            model = module.ResNetBaseline(dataset.get_number_classes())
        else:
            parameters = {'num_labels': dataset.get_number_classes(), 'grid_size': args.get('grid', 7), 'd_model': args.get('d_model', 512), 'heads': args.get('heads', 4), 'depth': args.get('depth', 3), 'dropout': args.get('dropout', 0.1), 'cross_every': args.get('cross_every', 2), 'finetune_backbone': False, 'label_sa_layers': args.get('label_sa_layers', 1), 'label_sa_heads': args.get('label_sa_heads', 4), 'label_sa_drop': args.get('label_sa_drop', 0.1), 'label_sa_alpha': args.get('label_sa_alpha', 0.2)}
            signature = inspect.signature(module.End2EndLabelWise)
            model = module.End2EndLabelWise(**{k: v for (k, v) in parameters.items() if k in signature.parameters})
        original = json.loads((ROOT / 'standard_multilabel/labelwise_transformer/runtime/coco_source_class_order.json').read_text())
        if hasattr(dataset, 'cat2idx'):
            target = dataset.cat2idx
        else:
            target_path = (
                ResourcePaths.from_environment().datasets
                / 'raw' / 'legacy_repo_data' / 'coco' / 'data' / 'category.json'
            )
            target = json.loads(target_path.read_text())
        permutation = [original.index(label) for (label, index) in sorted(target.items(), key=lambda x: x[1])]
    model.load_state_dict(state, strict=True)
    return PredictionAdapter(model, permutation)
