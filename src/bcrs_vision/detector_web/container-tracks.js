"use strict";

// All geometry is normalized to the source frame, never display pixels.
const TRACK_COLOURS = ["#6ae4ff", "#c9f56b", "#ffad76", "#c4a1ff", "#ff82af", "#72e5bd", "#ffd976", "#92adff"];
function trackIoU(a, b) {
  if (!a || !b) return 0;
  const overlap = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) *
    Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const area = x => Math.max(0, x[2] - x[0]) * Math.max(0, x[3] - x[1]);
  return overlap / Math.max(Number.EPSILON, area(a) + area(b) - overlap);
}
function normalizedDetection(d, width, height) {
  return {...d, box: d.bbox_xyxy.map((v, i) => Math.max(0, Math.min(1, v / (i % 2 ? height : width)))),
    polygon: d.polygon_xy?.map(([x, y]) => [x / width, y / height])};
}
function regionCoverage(box, region) {
  const area = Math.max(0, region[2] - region[0]) * Math.max(0, region[3] - region[1]);
  const overlap = Math.max(0, Math.min(box[2], region[2]) - Math.max(box[0], region[0])) *
    Math.max(0, Math.min(box[3], region[3]) - Math.max(box[1], region[1]));
  return area > 0 ? overlap / area : 0;
}
function sameContainerBox(a, b) {
  if (trackIoU(a,b)>=.5) return true;
  const ax=a[2]-a[0], ay=a[3]-a[1], bx=b[2]-b[0], by=b[3]-b[1];
  const aligned=Math.min(ax,bx)<Math.min(ay,by)
    ? Math.abs(a[0]+a[2]-b[0]-b[2])/2<=.2*Math.min(ax,bx)
    : Math.abs(a[1]+a[3]-b[1]-b[3])/2<=.2*Math.min(ay,by);
  return aligned && Math.max(regionCoverage(a,b),regionCoverage(b,a))>=.80;
}
function distinctDetections(detections) {
  const kept=[];
  for(const d of [...detections].sort((a,b)=>b.confidence-a.confidence))
    if(!kept.some(p=>sameContainerBox(p.box,d.box)))kept.push(d);
  return detections.filter(d=>kept.includes(d));
}
class ContainerTracks {
  constructor({absenceMs = 3000, confirmationFrames = 2} = {}) {
    this.absenceMs = absenceMs;
    this.confirmationFrames = confirmationFrames;
    this.items = new Map();
    this.nextId = 1;
    this.generation = 0;
  }
  clear() { this.items.clear(); this.generation++; }
  expire(now) {
    for (const [id, t] of this.items) if (now - t.lastSeen > this.absenceMs) this.items.delete(id);
  }
  update(result, now, still = false) {
    if (!still) this.expire(now);
    for (const t of this.items.values()) { t.seenInLatest=false; t.current=false; }
    const detections = distinctDetections(result.detections.map(d => normalizedDetection(d, result.width, result.height)));
    const pairs = [];
    for (const t of this.items.values()) for (let i = 0; i < detections.length; i++) {
      const d = detections[i], overlap = trackIoU(t.box, d.box);
      // An item that moves a little can remain linked; remote same-class objects cannot.
      const dx = (t.box[0] + t.box[2] - d.box[0] - d.box[2]) / 2;
      const dy = (t.box[1] + t.box[3] - d.box[1] - d.box[3]) / 2;
      const area = b => (b[2] - b[0]) * (b[3] - b[1]);
      const ratio = area(d.box) / Math.max(.000001, area(t.box));
      if (overlap >= .15 && ratio > .35 && ratio < 2.85) pairs.push({id:t.id, i, score:overlap - Math.hypot(dx,dy) * .15});
    }
    pairs.sort((a,b) => b.score-a.score);
    const assigned = new Set(), used = new Set();
    for (const p of pairs) {
      if (assigned.has(p.id) || used.has(p.i)) continue;
      assigned.add(p.id); used.add(p.i);
      this.observe(this.items.get(p.id), detections[p.i], now, still);
    }
    for (let i=0; i<detections.length; i++) if (!used.has(i)) {
      const d=detections[i];
      if (d.confidence < .3) continue;
      const id=this.nextId++;
      const t={id, colour:id<=TRACK_COLOURS.length?TRACK_COLOURS[id-1]:`hsl(${(id*137.508)%360} 75% 72%)`, hits:0, firstSeen:now, lastSeen:now,
        type:null, typeVotes:[], bestScore:0, codes:new Map(), products:new Map(), mark:null,
        condition:null, conditionAt:0, barcodeLocated:false, detailAt:-Infinity, detailError:null,
        overlays:[], thumbnail:null, generation:this.generation, detailVersion:0};
      this.items.set(id,t); this.observe(t,d,now,still);
    }
    // A new complete view may replace a previously tracked partial crop.
    // Drop the obsolete overlapping card without transferring its evidence.
    const observed=[...this.items.values()].filter(t=>t.seenInLatest);
    for(const [id,t] of this.items)
      if(!t.seenInLatest && observed.some(p=>sameContainerBox(t.box,p.box)))this.items.delete(id);
    return this.visible(now, still);
  }
  observe(t,d,now,still) {
    t.hits++; t.lastSeen=now; t.current=true; t.seenInLatest=true; t.detection=d; t.box=d.box; t.polygon=d.polygon;
    t.score=d.confidence; t.bestScore=Math.max(t.bestScore,d.confidence);
    t.confirmed=still || t.hits>=this.confirmationFrames;
    t.typeVotes.push({type:d.class_name, score:d.confidence}); t.typeVotes=t.typeVotes.slice(-9);
    const totals=new Map();
    for (const v of t.typeVotes) if (v.score>=.5) totals.set(v.type,(totals.get(v.type)||0)+v.score);
    const winners=[...totals].sort((a,b)=>b[1]-a[1]);
    if (winners.length && (!t.type || !totals.has(t.type) || winners[0][1]>totals.get(t.type)*1.5)) t.type=winners[0][0];
  }
  visible(now,still=false) {
    return [...this.items.values()].filter(t=>t.confirmed && (still || now-t.lastSeen<=this.absenceMs))
      .map(t=>{t.current=Boolean(still ? t.seenInLatest : now-t.lastSeen<500); return t;});
  }
  snapshot(t) { return {id:t.id, generation:t.generation, version:++t.detailVersion, box:[...t.box]}; }
  ownsRegion(t, region) {
    const current=[...this.items.values()].filter(item=>item.confirmed && item.current);
    if (!region) return current.length===1 && current[0].id===t.id;
    const cx=(region[0]+region[2])/2, cy=(region[1]+region[3])/2;
    const owners=current.filter(item=>regionCoverage(item.box,region)>=.8).map(item=>({id:item.id,
      distance:Math.hypot((cx-(item.box[0]+item.box[2])/2)/Math.max(.01,item.box[2]-item.box[0]),
        (cy-(item.box[1]+item.box[3])/2)/Math.max(.01,item.box[3]-item.box[1]))})).sort((a,b)=>a.distance-b.distance);
    return owners[0]?.id===t.id && (owners.length===1 || owners[1].distance-owners[0].distance>.03);
  }
  applyDetail(snapshot, detail, now, still=false) {
    const t=this.items.get(snapshot.id);
    if (!t || snapshot.generation!==this.generation || snapshot.version!==t.detailVersion ||
        (!still && (now-t.lastSeen>700 || trackIoU(snapshot.box,t.box)<.35))) return false;
    const result=detail.barcode || {};
    // A crop can include its neighbour; reject any decoded region outside this item's geometry.
    const associated=(result.barcodes||[]).filter(b=>this.ownsRegion(t,b.frame_box));
    const codes=new Set(associated.filter(b=>b.value).map(b=>`${b.type}: ${b.value}`));
    for (const code of codes) t.codes.set(code,(t.codes.get(code)||0)+1);
    for (const p of result.product_matches||[]) {
      const key=`${p.barcode_type}: ${p.barcode}`;
      if (codes.has(key)) t.products.set(key,p);
    }
    t.barcodeLocated=Boolean(result.barcode_regions?.some(b=>this.ownsRegion(t,b.frame_box)));
    const marks=(detail.mark?.marks||[]).filter(m=>m.confidence>=.5 &&
      (this.ownsRegion(t,m.frame_box)));
    if (marks.length) t.mark={...marks.sort((a,b)=>b.confidence-a.confidence)[0], seenAt:now};
    if (detail.condition?.observations?.length) {
      t.condition={...detail.condition.observations[0],model:detail.condition.model}; t.conditionAt=now;
    }
    // A barcode-only request cannot erase a recent mark outline. Each channel
    // keeps its own measured geometry and expires after motion/time checks.
    const fresh=[...associated.filter(b=>b.frame_box).map(b=>({box:b.frame_box,kind:'barcode'})),
      ...(result.barcode_regions||[]).filter(b=>b.frame_box && this.ownsRegion(t,b.frame_box))
        .map(b=>({box:b.frame_box,kind:'reading'})),
      ...marks.filter(m=>m.frame_box).map(m=>({box:m.frame_box,kind:'mark'}))];
    t.overlays=[...t.overlays.filter(r=>r.kind==='mark' && !detail.mark && now-r.at<1600 && trackIoU(r.containerBox,snapshot.box)>.65),
      ...fresh.map(r=>({...r,at:now,containerBox:[...snapshot.box]}))];
    t.overlayBox=[...snapshot.box]; t.overlayAt=now; t.detailAt=now;
    t.cropPixels=detail.cropPixels; t.detailError=detail.error || null;
    return true;
  }
}
function trackProduct(t,still=false) {
  const reads=[...t.codes].filter(([,n])=>n>=(still?1:2)).sort((a,b)=>b[1]-a[1]);
  if (!reads.length) return {code:null,product:null,conflict:false};
  const accepted=reads.filter(([,n])=>n>=Math.ceil(reads[0][1]*.6));
  return accepted.length===1 ? {code:accepted[0][0],product:t.products.get(accepted[0][0])||null,conflict:false}
    : {code:null,product:null,conflict:true};
}
function trackChecklist(t,now,{still=false,markAvailable=true,conditionAvailable=true,conditionEnabled=true}={}) {
  const read=trackProduct(t,still), type=read.product?.container_class || t.type;
  const condition=t.condition && (still || now-t.conditionAt<3000) ? t.condition : null;
  const volume=read.product?.volume_ml;
  return [
    {name:'Container',state:t.current?'pass':'waiting',detail:t.current ? `${type==='plastic_bottle'?'Bottle':type==='metal_can'?'Can':'Type uncertain'} · ${Math.round(t.score*100)}% detector score`:(still?'Not in this view · saved evidence':'Out of view · removing after 3 s')},
    {name:'Barcode',state:read.code?'pass':t.codes.size || t.barcodeLocated?'working':'waiting',detail:read.conflict?'Conflicting reads for this item':read.code || (t.codes.size?'Decoded once · confirming':t.barcodeLocated?'Bars located · digits unread':'Searching original camera pixels')},
    {name:'Volume',state:volume==null?'waiting':volume>=150&&volume<=3000?'pass':'fail',detail:volume==null?(read.code?'Product volume not in local catalogue':'Waiting for decoded barcode'):`${volume} ml · ${read.product.name}`},
    {name:'BCRS mark',state:!markAvailable?'unavailable':t.mark&&t.mark.confidence>=.75?'pass':t.mark?'working':'waiting',detail:!markAvailable?'Mark model unavailable':t.mark?`${Math.round(t.mark.confidence*100)}% model score · seen on this item`:'Searching this container crop'},
    {name:'Bottle shape',state:!conditionAvailable || !conditionEnabled?'unavailable':condition?.label==='intact'?'pass':condition?.label==='crushed'?'warn':condition?'working':'waiting',detail:!conditionEnabled?'Shape check paused':!conditionAvailable?'Shape model unavailable':condition?`${condition.label==='intact'?'Intact':condition.label==='crushed'?'Crushed / flattened':'Unclear'}${condition.confidence==null?'':` · ${Math.round(condition.confidence*100)}%`}`:type==='metal_can'?'Plastic bottles only · experimental':'Waiting for a fresh crop · experimental'}
  ];
}
if (typeof module!=="undefined") module.exports={ContainerTracks,trackIoU,trackProduct,trackChecklist,regionCoverage,sameContainerBox};
