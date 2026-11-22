"""Train a CPU-friendly PSU can-shape model with cached MobileNetV3 features.

Optionally add camera-like views and fine-tune only the last feature block.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import random
import time

import torch
from PIL import Image, ImageFilter, ImageOps
from torchvision import transforms

from bcrs_vision.condition_preview import CLASSES, condition_model, condition_transform
from train_condition_public import metrics

WARP_V1 = Path(__file__).resolve().parents[1] / 'runs/condition/warp-mobilenet-v1/best.pt'


def camera_crop(image, rng):
    """Loosen and offset the crop while keeping the full can in view."""
    margins = tuple(rng.randint(0, 15) for _ in range(4))
    image = ImageOps.expand(image, margins, fill=rng.randint(60, 200))
    image = image.filter(ImageFilter.GaussianBlur(rng.uniform(.3, 1.25)))
    with io.BytesIO() as encoded:
        image.save(encoded, format='JPEG', quality=rng.randint(55, 92))
        encoded.seek(0)
        with Image.open(encoded) as decoded:
            return decoded.convert('RGB')


def features(model, records, *, augment=False, camera_views=False, before_last=False, camera_seed=3001):
    transform = condition_transform()
    jitter = transforms.Compose([transforms.RandomAffine(25, translate=(.08,.08), scale=(.8,1)),
                                  transforms.ColorJitter(.2,.2,.15,.02)])
    vectors, labels, batch = [], [], []
    views = ['clean'] + (['affine'] if augment else []) + (['camera'] * 2 if camera_views else [])
    rng = random.Random(camera_seed)
    backbone = model.features[:-1] if before_last else model.features
    for view in views:
        for i, record in enumerate(records):
            with Image.open(record['path']) as source:
                image = source.convert('RGB')
            # Same deterministic sideways alignment as condition inference.
            if image.width>1.2*image.height:
                image=image.rotate(90,expand=True)
            if view == 'affine':
                image=jitter(image.rotate(random.choice((0,90,180,270))))
            elif view == 'camera':
                image=camera_crop(image,rng)
            batch.append(transform(image));labels.append(CLASSES.index(record['label']))
            if len(batch)==64 or i==len(records)-1:
                with torch.inference_mode():
                    encoded=backbone(torch.stack(batch))
                    vectors.append(encoded if before_last else model.avgpool(encoded).flatten(1))
                batch=[]
    # Make ordinary tensors usable by autograd while keeping backbone frozen.
    return torch.cat(vectors).clone(),torch.tensor(labels)


def run(manifest: Path, output: Path, *, epochs=30, base_weights=None, imagenet=False, evaluate_test=False,
        camera_views=False, fine_tune_from=None):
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
    if sum((imagenet, base_weights is not None, fine_tune_from is not None))>1:
        raise ValueError('Choose one starting checkpoint')
    model=condition_model(pretrained=imagenet)
    if fine_tune_from is not None:
        base_weights=fine_tune_from
        checkpoint=torch.load(base_weights,map_location='cpu',weights_only=True)
        if checkpoint.get('container_class')!='metal_can' or checkpoint.get('classes')!=list(CLASSES):
            raise ValueError('Fine-tuning requires a trained can checkpoint')
        model.load_state_dict(checkpoint['state_dict'])
    else:
        if not imagenet:
            base_weights=base_weights or WARP_V1
            model.load_state_dict(torch.load(base_weights,map_location='cpu',weights_only=True)['state_dict'])
        model.classifier=condition_model().classifier
    model.eval()
    for parameter in model.features.parameters():parameter.requires_grad=False
    fine_tune=fine_tune_from is not None
    groups_to_train=[{'params':model.classifier.parameters(),'lr':.0002 if fine_tune else .001}]
    if fine_tune:
        tail=model.features[-1]
        # Leave BatchNorm running statistics fixed while training the tail weights.
        tail.requires_grad_(True)
        groups_to_train.append({'params':tail.parameters(),'lr':.00005})

    def classify(vectors):
        if fine_tune:
            vectors=model.avgpool(tail(vectors)).flatten(1)
        return model.classifier(vectors)

    started=time.perf_counter();cached={}
    for name in ('train','validation'):
        print(f'Extracting frozen features: {name} ({len(splits[name])} images)',flush=True)
        cached[name]=features(model,splits[name],augment=name=='train',camera_views=camera_views,
                              before_last=fine_tune,camera_seed=3001 if name=='train' else 3002)
    optimizer=torch.optim.AdamW(groups_to_train,weight_decay=.01)
    criterion=torch.nn.CrossEntropyLoss(label_smoothing=.05)
    best=(-1,float('-inf'));best_state=None;history=[]
    for epoch in range(epochs):
        model.classifier.train();x,y=cached['train'];order=torch.randperm(len(y));loss_sum=0
        for indexes in order.split(128):
            optimizer.zero_grad();loss=criterion(classify(x[indexes]),y[indexes]);loss.backward();optimizer.step()
            loss_sum+=loss.item()*len(indexes)
        model.classifier.eval()
        with torch.no_grad():
            vx,vy=cached['validation'];logits=torch.cat([classify(batch) for batch in vx.split(128)])
            validation_loss=torch.nn.functional.cross_entropy(logits,vy).item()
            score=metrics(logits,vy)
        row={'epoch':epoch+1,'train_loss':loss_sum/len(y),'validation_loss':validation_loss,
             'validation_balanced_accuracy':score['balanced_accuracy']};history.append(row)
        print(json.dumps(row),flush=True)
        rank=(score['balanced_accuracy'],-validation_loss)
        if rank>best:
            best=rank;best_state=copy.deepcopy(model.state_dict());best_epoch=epoch+1
    model.load_state_dict(best_state);model.eval()
    with torch.no_grad():
        vx,vy=cached['validation'];validation_logits=torch.cat([classify(batch) for batch in vx.split(128)])
        temperature=min([1.,1.25,1.5,2.,2.5,3.],key=lambda t:torch.nn.functional.cross_entropy(validation_logits/t,vy).item())
    clean_count=len(splits['validation'])
    report={'source':data['source'],'license':data['license'],'seed':3001,'container_class':'metal_can',
            'architecture':'MobileNetV3 Small',
            'last_feature_block_fine_tuned':fine_tune,'camera_views':camera_views,
            'base_weights':'MobileNet_V3_Small_Weights.IMAGENET1K_V1' if imagenet else str(base_weights),
            'base_sha256':None if imagenet else hashlib.sha256(base_weights.read_bytes()).hexdigest(),
            'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
            'split_counts':data['split_counts'],'best_epoch':best_epoch,'temperature':temperature,'threshold':.8,
            'validation':metrics(validation_logits[:clean_count],vy[:clean_count],temperature),
            'history':history,'elapsed_seconds':round(time.perf_counter()-started,1),'limitations':data['limitations']}
    if camera_views:
        report['camera_validation']=metrics(validation_logits[clean_count:],vy[clean_count:],temperature)
    if evaluate_test:
        tx,ty=features(model,splits['test'])
        with torch.no_grad():test_logits=model.classifier(tx)
        report['test']=metrics(test_logits,ty,temperature)
    output.mkdir(parents=True)
    torch.save({'state_dict':best_state,'classes':list(CLASSES),'container_class':'metal_can',
                'public_only':data.get('public_only',True),'source':data['source'],'threshold':.8,'temperature':temperature,
                'epoch':best_epoch,'license':data['license']},output/'best.pt')
    (output/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (output/'split-manifest.json').write_text(json.dumps(splits,indent=2),encoding='utf-8')
    print(json.dumps(report.get('test', report['validation']),indent=2),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=Path('data/external/condition-public/psu/manifest.json'))
    parser.add_argument('--output',type=Path,default=Path('runs/condition/psu-can-mobilenet-v1'))
    parser.add_argument('--epochs',type=int,help='Default: 30 for frozen training, 6 for fine-tuning')
    backbone=parser.add_mutually_exclusive_group()
    backbone.add_argument('--base-weights',type=Path,help='WaRP checkpoint (default: the original WaRP v1)')
    backbone.add_argument('--imagenet',action='store_true',help='Use torchvision ImageNet features')
    backbone.add_argument('--fine-tune-from',type=Path,help='Train the last feature block and head of this can checkpoint')
    parser.add_argument('--camera-views',action='store_true',help='Add blur, loose crops and JPEG variants')
    parser.add_argument('--evaluate-test',action='store_true',help='Score the source test split after recipe selection')
    args=parser.parse_args()
    epochs=args.epochs if args.epochs is not None else (6 if args.fine_tune_from else 30)
    run(args.manifest,args.output,epochs=epochs,base_weights=args.base_weights,
        imagenet=args.imagenet,evaluate_test=args.evaluate_test,camera_views=args.camera_views,
        fine_tune_from=args.fine_tune_from)
