"use strict";

// All geometry is normalized to the source frame, never display pixels.
const TRACK_COLOURS = ["#12b5a5", "#7fb800", "#f08a24", "#9b6bf2", "#e8559a", "#3d8bf2", "#e5b700", "#2fae6a"];
function trackIoU(a, b) {
  if (!a || !b) return 0;
  const overlap = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) *
    Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const area = x => Math.max(0, x[2] - x[0]) * Math.max(0, x[3] - x[1]);
  return overlap / Math.max(Number.EPSILON, area(a) + area(b) - overlap);
}
function normalizedDetection(d, width, height) {
  return {...d, sourceAspect:width/height, box: d.bbox_xyxy.map((v, i) => Math.max(0, Math.min(1, v / (i % 2 ? height : width)))),
    polygon: d.polygon_xy?.map(([x, y]) => [x / width, y / height])};
}
function regionCoverage(box, region) {
  const area = Math.max(0, region[2] - region[0]) * Math.max(0, region[3] - region[1]);
  const overlap = Math.max(0, Math.min(box[2], region[2]) - Math.max(box[0], region[0])) *
    Math.max(0, Math.min(box[3], region[3]) - Math.max(box[1], region[1]));
  return area > 0 ? overlap / area : 0;
}
function sameContainerBox(a, b, aspect=1) {
  const ax=(a[2]-a[0])*aspect, ay=a[3]-a[1], bx=(b[2]-b[0])*aspect, by=b[3]-b[1];
  const sameAxis=(ax>ay)===(bx>by);
  const comparable=Math.max(Math.min(ax,ay),Math.min(bx,by))<=1.5*Math.min(ax,ay,bx,by);
  const aligned=Math.min(ax,bx)<Math.min(ay,by)
    ? Math.abs(a[0]+a[2]-b[0]-b[2])*aspect/2<=.2*Math.min(ax,bx)
    : Math.abs(a[1]+a[3]-b[1]-b[3])/2<=.2*Math.min(ay,by);
  const iou=trackIoU(a,b);
  return sameAxis && comparable && ((aligned || iou>=.85) && iou>=.5 ||
    aligned && Math.max(regionCoverage(a,b),regionCoverage(b,a))>=.80);
}
function distinctDetections(detections) {
  const kept=[];
  const area=b=>(b[2]-b[0])*(b[3]-b[1]);
  for(const d of [...detections].sort((a,b)=>b.confidence-a.confidence)) {
    const index=kept.findIndex(p=>sameContainerBox(p.box,d.box,d.sourceAspect));
    if(index<0)kept.push(d);
    else if(d.confidence>=.3 && area(d.box)>area(kept[index].box)*1.25 && regionCoverage(d.box,kept[index].box)>=.9)kept[index]=d;
  }
  return detections.filter(d=>kept.includes(d));
}
// Visit every view once per cycle, choosing least-covered regions first.
// Known items only rank crops; they never manufacture a detection.
function nextDiscoveryView(regions,items,visited) {
  if(visited.size>=regions.length)visited.clear();
  const current=items.filter(t=>t.current);
  let selected=-1,best=Infinity;
  regions.forEach((region,index)=>{
    if(visited.has(index))return;
    const coverage=Math.min(1,current.reduce((sum,t)=>sum+regionCoverage(t.box,region),0));
    if(coverage<best){best=coverage;selected=index;}
  });
  if(selected>=0)visited.add(selected);
  return selected;
}
// Recovery candidates: missing items (most recently lost first), then
// low-score or rotated-view items (least recently focused first).
const RECOVERY_COOLDOWN_MS = 350;
const DISCOVERY_MIN_CONFIDENCE = .7;
function nextRecoveryItem(items,now) {
  const focusAt=t=>t.focusAt ?? -Infinity;
  return items.filter(t=>(!t.current || t.score<.6 || t.detection.focused_view) && now-focusAt(t)>=RECOVERY_COOLDOWN_MS)
    .sort((a,b)=>Number(a.current)-Number(b.current) || (a.current ? 0 : b.lastSeen-a.lastSeen) || focusAt(a)-focusAt(b))[0];
}
class ContainerTracks {
  constructor({absenceMs = 3000, confirmationFrames = 2, reunionMs = 30000} = {}) {
    this.absenceMs = absenceMs;
    this.confirmationFrames = confirmationFrames;
    this.reunionMs = reunionMs;
    this.items = new Map();
    // Expired items with a confirmed barcode, keyed by that code, so a
    // container that leaves view and returns keeps its ID and batch record.
    this.retired = new Map();
    this.nextId = 1;
    this.generation = 0;
  }
  clear() { this.items.clear(); this.retired.clear(); this.generation++; this.lastLiveAt=null; this.replyGapMs=0; }
  // How long a live item stays "in view" between replies: 500 ms locally, longer
  // when replies arrive slowly (a hosted CPU server), but at most half the expiry.
  get currentMs() { return Math.min(this.absenceMs/2, Math.max(500, 1.5*(this.replyGapMs||0))); }
  expire(now) {
    for (const [id, t] of this.items) if (now - t.lastSeen > this.absenceMs) {
      const code = trackProduct(t).code;
      if (code) this.retired.set(code, t);
      this.items.delete(id);
    }
    for (const [code, t] of this.retired) if (now - t.lastSeen > this.reunionMs) this.retired.delete(code);
  }
  // Only a track first seen after the old one vanished can be its return;
  // an identical product that was already in view stays separate.
  reunite(t, still) {
    const code = trackProduct(t, still).code, old = code && this.retired.get(code);
    if (!old || t.firstSeen < old.lastSeen) return;
    this.retired.delete(code);
    for (const [key, n] of old.codes) t.codes.set(key, (t.codes.get(key) || 0) + n);
    for (const [key, p] of old.products) if (!t.products.has(key)) t.products.set(key, p);
    if (!t.mark && old.mark) t.mark = old.mark;
    this.items.delete(t.id);
    Object.assign(t, {id: old.id, colour: old.colour, batchKey: old.batchKey, firstSeen: old.firstSeen});
    this.items.set(t.id, t);
  }
  update(result, now, still = false) {
    if (!still) {
      const gap=this.lastLiveAt==null ? 0 : now-this.lastLiveAt;
      if (gap>0 && gap<this.absenceMs) this.replyGapMs=this.replyGapMs ? this.replyGapMs*.7+gap*.3 : gap;
      this.lastLiveAt=now;
      this.expire(now);
    }
    for (const t of this.items.values()) { t.seenInLatest=false; t.current=false; }
    // Weak boxes from zoomed discovery views recur on empty scenes and confirmed
    // phantom items; live tracks count them only when confident (live-phantoms-2026-11-13.md).
    const kept = still ? result.detections : result.detections.filter(d =>
      d.search_view == null || d.confidence >= DISCOVERY_MIN_CONFIDENCE);
    const detections = distinctDetections(kept.map(d => normalizedDetection(d, result.width, result.height)));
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
        type:null, typeVotes:[], bestScore:0, codes:new Map(), codeBoxes:new Map(), products:new Map(), mark:null,
        condition:null, conditionAt:0, barcodeLocated:false, detailAt:-Infinity, detailError:null,
        overlays:[], thumbnail:null, generation:this.generation, detailVersion:0};
      this.items.set(id,t); this.observe(t,d,now,still);
    }
    // A new complete view may replace a previously tracked partial crop.
    // Drop the obsolete overlapping card without transferring its evidence.
    const observed=[...this.items.values()].filter(t=>t.seenInLatest);
    for(const [id,t] of this.items)
      if(!t.seenInLatest && observed.some(p=>sameContainerBox(t.box,p.box,p.detection.sourceAspect)))this.items.delete(id);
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
      .map(t=>{t.current=Boolean(still ? t.seenInLatest : now-t.lastSeen<this.currentMs); return t;});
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
    for (const b of associated) if (b.value && b.frame_box) t.codeBoxes.set(`${b.type}: ${b.value}`,{box:[...b.frame_box],at:now});
    for (const p of result.product_matches||[]) {
      const key=`${p.barcode_type}: ${p.barcode}`;
      if (codes.has(key)) t.products.set(key,p);
    }
    t.barcodeLocated=Boolean(result.barcode_regions?.some(b=>this.ownsRegion(t,b.frame_box)));
    const marks=(detail.mark?.marks||[]).filter(m=>m.confidence>=.5 &&
      (this.ownsRegion(t,m.frame_box)));
    if (marks.length) t.mark={...marks.sort((a,b)=>b.confidence-a.confidence)[0], seenAt:now};
    if (detail.condition?.observations?.length) {
      const observation=detail.condition.observations[0];
      // A brief quality failure should not erase a recent score for the same can.
      const keepCanScore=!still && observation.container_class==='metal_can' &&
        !observation.probabilities && t.condition?.container_class==='metal_can' &&
        t.condition.probabilities && now-t.conditionAt<3000 &&
        t.conditionBox && trackIoU(t.conditionBox,snapshot.box)>.65;
      if (!keepCanScore) {
        t.condition={...observation,model:observation.model || detail.condition.model};
        t.conditionAt=now;
        t.conditionBox=snapshot.box;
      }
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
    // Count completed requests only, and discard hints from an older view.
    const previous=t.guidanceDetail, sameView=previous && trackIoU(previous.box,snapshot.box)>SAME_VIEW_IOU;
    t.guidanceDetail={box:[...snapshot.box],at:now,quality:detail.barcode?.frame_quality,
      barcodeAttempts:(sameView?previous.barcodeAttempts:0)+(detail.barcode?1:0),
      markAttempts:(sameView?previous.markAttempts:0)+(detail.mark?1:0)};
    this.reunite(t, still);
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
// Guidance never changes evidence or eligibility. Live hints must persist for
// HINT_HOLD_MS; resolved hints clear immediately rather than requesting a stale action.
const HINT_HOLD_MS=800, HINT_DETAIL_MS=2500, SAME_VIEW_IOU=.65, MARK_PASS=.75;
function trackGuidance(t,now,{still=false,frameSize=[0,0],markAvailable=true}={}) {
  let code=null, message='Checking…';
  const attempts=still?1:2;
  const hint=(key,text)=>{code=key;message=text;};
  const detail=t.guidanceDetail, read=trackProduct(t,still);
  const fresh=detail && (still || now-detail.at<HINT_DETAIL_MS) && trackIoU(detail.box,t.box)>SAME_VIEW_IOU;
  if(!t.current) { t.guidanceCandidate=null; return null; }
  const [x1,y1,x2,y2]=t.box, width=(x2-x1)*frameSize[0], height=(y2-y1)*frameSize[1];
  if(x1<=.005 || y1<=.005 || x2>=.995 || y2>=.995)
    hint('clipped','Keep the whole container in view');
  else if(width>0 && height>0 && (Math.min(width,height)<48 || Math.max(width,height)<96))
    hint('too_small','Move this container closer');
  else if(fresh && !read.code && detail.barcodeAttempts>=attempts && detail.quality?.reasons?.includes('blurred'))
    hint('blurred','Hold the camera and container steady; check focus');
  else if(fresh && !read.code && detail.barcodeAttempts>=attempts && !t.detailError) {
    if(read.conflict) hint('conflicting_codes','Keep only this container’s barcode in its box');
    else if(!t.codes.size) hint('barcode_unreadable','Turn the barcode toward the camera');
  } else if(fresh && read.code && markAvailable && detail.markAttempts>=attempts &&
      (!t.mark || t.mark.confidence<MARK_PASS) && !t.detailError)
    hint('mark_unresolved','Show the Deposit Mark beside the barcode');
  else if(read.code && (!markAvailable || t.mark?.confidence>=MARK_PASS)) message='';
  if(!code) { t.guidanceCandidate=null; return message?{code:'checking',message}:null; }
  if(t.guidanceCandidate?.code!==code)t.guidanceCandidate={code,since:now};
  return still || now-t.guidanceCandidate.since>=HINT_HOLD_MS ? {code,message} : {code:'checking',message:'Checking…'};
}
function trackShapeConfidence(t,now,{still=false,conditionAvailable=true,conditionEnabled=true,conditionClasses=['plastic_bottle']}={}) {
  const c=t.condition, type=trackProduct(t,still).product?.container_class || t.type;
  if(!conditionAvailable || !conditionEnabled || !conditionClasses.includes(type) || !t.current || !c ||
      c.container_class && c.container_class!==type || !still && now-t.conditionAt>=3000)return null;
  // Always target the crushed class, never the winning-class confidence.
  const score=c.probabilities?.crushed;
  return Number.isFinite(score) && score>=0 && score<=1 ? Math.round(score*100) : null;
}
function trackChecklist(t,now,{still=false,markAvailable=true,conditionAvailable=true,conditionEnabled=true,conditionClasses=['plastic_bottle']}={}) {
  const read=trackProduct(t,still), type=read.product?.container_class || t.type;
  const condition=t.condition && (!t.condition.container_class || t.condition.container_class===type) && (still || now-t.conditionAt<3000) ? t.condition : null;
  const shapeEnabled=conditionAvailable && conditionEnabled && conditionClasses.includes(type);
  const shapeScore=trackShapeConfidence(t,now,{still,conditionAvailable,conditionEnabled,conditionClasses});
  const volume=read.product?.volume_ml;
  return [
    {name:'Container',state:t.current?'pass':'waiting',
      detail:t.current?`${type==='plastic_bottle'?'Plastic bottle':type==='metal_can'?'Metal can':'Container, type unclear'} in view`:(still?'Not in this photo':'Out of view, leaving soon'),
      tech:`Detector score ${Math.round(t.score*100)}%`},
    {name:'Barcode',state:read.code?'pass':t.codes.size || t.barcodeLocated?'working':'waiting',
      detail:read.conflict?'Two different codes read. Hold it steady':read.code || (t.codes.size?'Read once, confirming':t.barcodeLocated?'Barcode found, reading the digits':'Looking for the barcode'),
      tech:t.codes.size?`Barcode reads: ${[...t.codes].map(([code,n])=>`${code} ×${n}`).join(', ')}`:''},
    {name:'Volume',state:volume==null?'waiting':volume>=150&&volume<=3000?'pass':'fail',
      detail:volume==null?(read.code?'Not in the product list':'Needs the barcode first'):`${volume} ml, ${read.product.name}${volume>=150&&volume<=3000?'':' (outside 150 ml to 3 L)'}`,
      tech:''},
    {name:'BCRS mark',state:!markAvailable?'unavailable':t.mark&&t.mark.confidence>=.75?'pass':t.mark?'working':'waiting',
      detail:!markAvailable?'Mark check is off':t.mark&&t.mark.confidence>=.75?'Mark seen on this item':t.mark?'Possible mark, checking':'Looking for the mark',
      tech:t.mark?`Mark score ${Math.round(t.mark.confidence*100)}%`:''},
    {name:type==='metal_can'?'Can shape':'Bottle shape',state:!shapeEnabled?'unavailable':condition?.label==='intact'?'pass':condition?.label==='crushed'?'warn':condition?'working':'waiting',
      detail:!conditionAvailable || !conditionEnabled?'Shape check is off':!shapeEnabled?'Shape model not loaded for this type':condition?.label==='intact'?'Looks intact':condition?.label==='crushed'?'Crushed or flattened. Check by hand':shapeScore!=null?`${shapeScore}% crushed-shape confidence${condition?.label==='unclear'?' · uncertain':''}`:condition?(condition.reason || 'Not enough detail'):'Checking the shape',
      tech:condition && condition.confidence!=null?`Shape score ${Math.round(condition.confidence*100)}% (experimental)`:''}
  ];
}
// Damage contract for the condition model: an observation may carry
// `damage_percent` (0-100) or `damage` (a 0-1 fraction). Nothing else is
// converted into a damage figure; the crushed probability is not damage.
const DAMAGE_SOME = 15, DAMAGE_HEAVY = 40;
function trackDamage(t) {
  const c=t.condition;
  if(!c) return null;
  const raw=Number.isFinite(c.damage_percent)?c.damage_percent:Number.isFinite(c.damage)?c.damage*100:null;
  if(raw==null) return null;
  const percent=Math.round(Math.max(0,Math.min(100,raw)));
  return {percent,level:percent>=DAMAGE_HEAVY?'heavy':percent>=DAMAGE_SOME?'some':'low'};
}
// The card meter: measured damage when the model gives it, otherwise the
// crushed-shape score. The score has its own level so it never reads as damage.
function trackMeter(t,now,options={}) {
  const damage=trackDamage(t);
  if(damage) return {kind:'damage',...damage};
  const percent=trackShapeConfidence(t,now,options);
  return percent==null?null:{kind:'shape',percent,level:'score'};
}
// One state per item: problem (any failed check or heavy damage), pass (every
// available check passed), otherwise working or waiting.
function itemState(checks,damage) {
  const states=checks.map(check=>check.state).filter(state=>state!=='unavailable');
  if(states.some(state=>state==='fail' || state==='warn') || damage?.level==='heavy') return 'problem';
  if(states.every(state=>state==='pass')) return 'pass';
  return states.includes('working')?'working':'waiting';
}
if (typeof module!=="undefined") module.exports={ContainerTracks,trackIoU,trackProduct,trackChecklist,trackDamage,trackShapeConfidence,trackMeter,itemState,regionCoverage,sameContainerBox,trackGuidance,nextDiscoveryView,nextRecoveryItem};
