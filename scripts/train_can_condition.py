"""Train a separate CPU-friendly PSU can-shape pilot using a frozen backbone.

Uses the existing bottle checkpoint's feature extractor; no pretrained download.
Never replaces the runtime bottle checkpoint or changes scanner verdicts.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from PIL import Image
from torchvision import transforms

from bcrs_vision.condition_preview import CLASSES, condition_model, condition_transform
from bcrs_vision.detector_app import manifest_weights
from train_condition_public import metrics


def features(model, records, *, augment=False):
    transform = condition_transform()
    jitter = transforms.Compose([transforms.RandomAffine(25, translate=(.08,.08), scale=(.8,1)),
                                  transforms.ColorJitter(.2,.2,.15,.02)])
    vectors, labels, batch = [], [], []
    # Two training views: original + one reproducible augmentation. No test augmentation.
    for view in range(2 if augment else 1):
        for i, record in enumerate(records):
            with Image.open(record['path']) as source:
                image = source.convert('RGB')
            # Same deterministic sideways alignment as condition inference.
            if image.width>1.2*image.height:
                image=image.rotate(90,expand=True)
            if view:
                image=jitter(image.rotate(random.choice((0,90,180,270))))
            batch.append(transform(image));labels.append(CLASSES.index(record['label']))
            if len(batch)==64 or i==len(records)-1:
                with torch.inference_mode():
                    vectors.append(model.avgpool(model.features(torch.stack(batch))).flatten(1).clone())
                batch=[]
    # Make ordinary tensors usable by autograd while keeping backbone frozen.
    return torch.cat(vectors).clone(),torch.tensor(labels)


def run(manifest: Path, output: Path, *, epochs=30, base_weights=None):
    if output.exists():
        raise ValueError(f'Refusing to overwrite experiment: {output}')
    torch.set_num_threads(3);random.seed(3001);torch.manual_seed(3001)
    data=json.loads(manifest.read_text(encoding='utf-8'))
    if data.get('container_class')!='metal_can':
        raise ValueError('Expected audited metal-can manifest')
    splits={name:[r for r in data['records'] if r['split']==name] for name in ('train','validation','test')}
    if any(not rows for rows in splits.values()) or epochs<1:
        raise ValueError('Require non-empty splits and positive epochs')
    groups={name:{r['capture_group'] for r in rows} for name,rows in splits.items()}
    if any(groups[a]&groups[b] for a,b in [('train','validation'),('train','test'),('validation','test')]):
        raise ValueError('Group leakage between splits')
    base_weights=base_weights or manifest_weights('bottle_shape_experimental')
    model=condition_model()
    model.load_state_dict(torch.load(base_weights,map_location='cpu',weights_only=True)['state_dict'])
    model.classifier=condition_model().classifier
    model.eval()
    for parameter in model.features.parameters():parameter.requires_grad=False
    started=time.perf_counter();cached={}
    for name in ('train','validation'):
        print(f'Extracting frozen features: {name} ({len(splits[name])} images)',flush=True)
        cached[name]=features(model,splits[name],augment=name=='train')
    optimizer=torch.optim.AdamW(model.classifier.parameters(),lr=.001,weight_decay=.01)
    criterion=torch.nn.CrossEntropyLoss(label_smoothing=.05)
    best=(-1,float('-inf'));best_state=None;history=[]
    for epoch in range(epochs):
        model.classifier.train();x,y=cached['train'];order=torch.randperm(len(y));loss_sum=0
        for indexes in order.split(128):
            optimizer.zero_grad();loss=criterion(model.classifier(x[indexes]),y[indexes]);loss.backward();optimizer.step()
            loss_sum+=loss.item()*len(indexes)
        model.classifier.eval()
        with torch.no_grad():
            vx,vy=cached['validation'];logits=model.classifier(vx);validation_loss=torch.nn.functional.cross_entropy(logits,vy).item()
            score=metrics(logits,vy)
        row={'epoch':epoch+1,'train_loss':loss_sum/len(y),'validation_loss':validation_loss,
             'validation_balanced_accuracy':score['balanced_accuracy']};history.append(row)
        print(json.dumps(row),flush=True)
        rank=(score['balanced_accuracy'],-validation_loss)
        if rank>best:
            best=rank;best_state=copy.deepcopy(model.state_dict());best_epoch=epoch+1
    model.load_state_dict(best_state);model.eval()
    with torch.no_grad():
        vx,vy=cached['validation'];validation_logits=model.classifier(vx)
        temperature=min([1.,1.25,1.5,2.,2.5,3.],key=lambda t:torch.nn.functional.cross_entropy(validation_logits/t,vy).item())
    # Test is first inferred after model and temperature selection are complete.
    print('Evaluating original source test split once',flush=True)
    tx,ty=features(model,splits['test'])
    with torch.no_grad():test_logits=model.classifier(tx)
    report={'source':data['source'],'license':data['license'],'seed':3001,'container_class':'metal_can',
            'architecture':'MobileNetV3 Small; frozen bottle-transfer features; new classifier head',
            'base_weights':str(base_weights),'base_sha256':hashlib.sha256(base_weights.read_bytes()).hexdigest(),
            'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
            'split_counts':data['split_counts'],'best_epoch':best_epoch,'temperature':temperature,'threshold':.8,
            'validation':metrics(validation_logits,vy,temperature), 'test':metrics(test_logits,ty,temperature),
            'history':history,'elapsed_seconds':round(time.perf_counter()-started,1),'limitations':data['limitations']}
    output.mkdir(parents=True)
    torch.save({'state_dict':best_state,'classes':list(CLASSES),'container_class':'metal_can',
                'public_only':data.get('public_only',True),'source':data['source'],'threshold':.8,'temperature':temperature,
                'epoch':best_epoch,'license':data['license']},output/'best.pt')
    (output/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (output/'split-manifest.json').write_text(json.dumps(splits,indent=2),encoding='utf-8')
    print(json.dumps(report['test'],indent=2),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=Path('data/external/condition-public/psu/manifest.json'))
    parser.add_argument('--output',type=Path,default=Path('runs/condition/psu-can-mobilenet-v1'))
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--base-weights',type=Path,help='Bottle checkpoint whose frozen backbone the can head is trained on. '
                        'Default: bottle_shape_experimental in configs/runtime-models.json')
    args=parser.parse_args()
    run(args.manifest,args.output,epochs=args.epochs,base_weights=args.base_weights)
