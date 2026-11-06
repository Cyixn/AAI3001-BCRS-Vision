"use strict";
const $ = id => document.getElementById(id);
const tracks = new ContainerTracks();
let cameraStream = null, sourceImage = null, sourceUrl = null;
let liveScanning = false, stillView = false, liveSession = 0, liveTimer = null;
let detectorPending = false, detailRequest = null, sourceBusy = false;
let markAvailable = false, conditionAvailable = false, modelName = 'unknown';
let conditionClasses = ['plastic_bottle'];
let updateTimes = [], latestFrame = null, conditionOnly = null;
let closeupAvailable = false, closeupPending = false, closeupState = {history: []};
let sourceKind='none', liveSourceKey='', searchView=0, searchViews=48, liveTurn=0, cameraConnecting=false, activeCameraLabel='Camera';
const cards = new Map();
let searchRegions=[];
const searchedViews=new Set();
// The batch keeps finished item results across photos, stills and live adds.
const batch = new Map(), batchThumbs = new Set();
let batchSeq = 0, registerView = 'live', registerFilter = 'all', lastItems = [];
const releaseThumb = url => { if(url && !batchThumbs.has(url)) URL.revokeObjectURL(url); };
const groupOf = state => state==='pass' || state==='problem' ? state : 'checking';
const typeTitle = type => type==='plastic_bottle'?'Plastic bottle':type==='metal_can'?'Metal can':'Container, type unclear';
const now = () => performance.now();
const say = text => { $('message').textContent = text; };
const sourceSize = source => [source.videoWidth || source.naturalWidth || source.width,
  source.videoHeight || source.naturalHeight || source.height];

async function requestImage(url, blob) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 12000);
  try {
    const response = await fetch(url, {method:'POST',headers:{'Content-Type':blob.type},body:blob,signal:controller.signal});
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || 'Analysis request failed');
    return payload;
  } finally { clearTimeout(timeout); }
}
function canvasBlob(canvas, quality=.94) {
  return new Promise((resolve,reject) => canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('Image capture failed')), 'image/jpeg', quality));
}
function frameCanvas(source, maxEdge=1280) {
  const [width,height] = sourceSize(source), scale = Math.min(1,maxEdge/Math.max(width,height));
  const canvas=document.createElement('canvas');
  canvas.width=Math.round(width*scale); canvas.height=Math.round(height*scale);
  canvas.getContext('2d').drawImage(source,0,0,canvas.width,canvas.height);
  return canvas;
}
function itemCrop(source, box) {
  const [width,height]=sourceSize(source), padX=(box[2]-box[0])*.07, padY=(box[3]-box[1])*.04;
  const left=Math.max(0,Math.floor((box[0]-padX)*width)), top=Math.max(0,Math.floor((box[1]-padY)*height));
  const right=Math.min(width,Math.ceil((box[2]+padX)*width)), bottom=Math.min(height,Math.ceil((box[3]+padY)*height));
  const canvas=document.createElement('canvas'); canvas.width=right-left; canvas.height=bottom-top;
  canvas.getContext('2d').drawImage(source,left,top,canvas.width,canvas.height,0,0,canvas.width,canvas.height);
  return {canvas, box:[left/width,top/height,right/width,bottom/height]};
}
function mapCropGeometry(result, crop, fields) {
  if (!result) return result;
  const width=result.width || crop.canvas.width, height=result.height || crop.canvas.height;
  const map = b => b.map((v,i) => crop.box[i%2]+v/(i%2?height:width)*(crop.box[i%2+2]-crop.box[i%2]));
  const copy={...result};
  for (const field of fields) copy[field]=(result[field]||[]).map(item => ({...item,
    ...(item.bbox_xyxy ? {frame_box:map(item.bbox_xyxy)} : {})}));
  return copy;
}
async function inspectItem(t, source, session, still=false) {
  const snapshot=tracks.snapshot(t), crop=itemCrop(source,snapshot.box);
  t.detailAt=now(); // A moved/rejected crop must still yield the worker to other items.
  if (crop.canvas.width<16 || crop.canvas.height<16) { t.detailAt=now(); return; }
  const read=trackProduct(t,still), type=read.product?.container_class || t.type || 'unknown';
  $('detail-status').textContent=`Reading item ${String(t.id).padStart(2,'0')}`;
  const blob=await canvasBlob(crop.canvas,.98);
  const calls=[['barcode','/api/barcode']];
  if (markAvailable && (still || !t.mark || now()-t.mark.seenAt>(t.mark.confidence<.75?600:1200))) calls.push(['mark','/api/mark-preview']);
  if (conditionAvailable && $('condition-test').checked && conditionClasses.includes(type) && (still || !t.condition || t.condition.container_class && t.condition.container_class!==type || now()-t.conditionAt>2000)) calls.push(['condition',
    `/api/condition?regions=${encodeURIComponent('[[0,0,1,1]]')}&classes=${encodeURIComponent(JSON.stringify([type]))}`]);
  const results=await Promise.allSettled(calls.map(([,url])=>requestImage(url,blob)));
  if (session!==liveSession) return;
  const detail={cropPixels:[crop.canvas.width,crop.canvas.height]}, errors=[];
  results.forEach((r,i)=>{ if (r.status==='fulfilled') detail[calls[i][0]]=r.value;
    else errors.push(`${calls[i][0]}: ${r.reason.message}`); });
  detail.barcode=mapCropGeometry(detail.barcode,crop,['barcodes','barcode_regions']);
  detail.mark=mapCropGeometry(detail.mark,crop,['marks']);
  detail.error=errors.join(' · ');
  if (tracks.applyDetail(snapshot,detail,now(),still)) {
    const thumb=document.createElement('canvas'); thumb.width=60; thumb.height=76;
    const scale=Math.min(60/crop.canvas.width,76/crop.canvas.height);
    thumb.getContext('2d').drawImage(crop.canvas,(60-crop.canvas.width*scale)/2,(76-crop.canvas.height*scale)/2,
      crop.canvas.width*scale,crop.canvas.height*scale);
    const thumbUrl=URL.createObjectURL(await canvasBlob(thumb,.7));
    if(session===liveSession && tracks.items.get(t.id)===t){
      releaseThumb(t.thumbnail);t.thumbnail=thumbUrl;
    }else URL.revokeObjectURL(thumbUrl);
  }
  render();
}
function launchDetail(t,source,session,still=false) {
  const work=inspectItem(t,source,session,still).catch(error=>{
    if(session===liveSession && tracks.items.has(t.id)) { t.detailError=error.message; t.detailAt=now(); render(); }
  });
  detailRequest=work;
  work.finally(()=>{if(detailRequest===work){detailRequest=null; $('detail-status').textContent='Idle';}});
  return work;
}
function queueDetail(session) {
  if(detailRequest || session!==liveSession || !liveScanning) return;
  const candidates=tracks.visible(now()).filter(t=>t.current && now()-t.detailAt>(trackProduct(t).code?1000:250))
    .sort((a,b)=>a.detailAt-b.detailAt || a.id-b.id);
  if(candidates.length) launchDetail(candidates[0],$('camera'),session);
}
function pauseLive() {
  liveScanning=false; liveSession++; clearTimeout(liveTimer); liveTimer=null; resetCloseup();
  $('scan-button').textContent='Resume live scan'; $('live-dot').classList.remove('active');
  $('live-status-text').textContent=cameraStream?'Paused':'Not scanning';
}
async function detectLive(session) {
  if(!liveScanning || session!==liveSession) return;
  if(detectorPending || sourceBusy || !$('camera').videoWidth) {liveTimer=setTimeout(()=>detectLive(session),40);return;}
  detectorPending=true; let generation=tracks.generation;
  try {
    const dimensions=sourceSize($('camera')), key=dimensions.join('x');
    if(liveSourceKey && key!==liveSourceKey){clearTracks();generation=tracks.generation;}
    liveSourceKey=key;
    $('source-resolution').textContent=dimensions.join(' × ');
    $('camera-source-note').textContent=`${activeCameraLabel} · ${dimensions[0]>=dimensions[1]?'landscape':'portrait'} · ${dimensions.join(' × ')}`;
    $('camera-frame').style.setProperty('--source-ratio',dimensions[0]/dimensions[1]);
    // 1280 px at 0.85 matched 1920 px at 0.94 on the labelled test split at 2.5x less upload.
    const blob=await canvasBlob(frameCanvas($('camera'),1280),.85);
    const items=tracks.visible(now());
    const focus=nextRecoveryItem(items,now());
    // Two discovery slots per recovery slot, with a cooldown for known items.
    const useFocus=focus && liveTurn++%3===2;
    if(useFocus)focus.focusAt=now();
    const discovery=useFocus?null:searchRegions.length?nextDiscoveryView(searchRegions,items,searchedViews):searchView++%searchViews;
    if(!useFocus)searchedViews.add(discovery);
    const extra=useFocus?(focus.detection.search_view!=null?`&search=${focus.detection.search_view}`:
      `&focus=${encodeURIComponent(JSON.stringify(focus.box))}`):`&search=${discovery}`;
    const result=await requestImage(`/api/detect?mode=live&batch=1${extra}`,blob);
    if(session!==liveSession || generation!==tracks.generation) return;
    if(sourceSize($('camera')).some((value,i)=>value!==dimensions[i])){clearTracks();return;}
    latestFrame=result; tracks.update(result,now());
    if(result.search_views)searchViews=result.search_views;
    if(result.search_regions)searchRegions=result.search_regions;
    updateTimes.push(now()); updateTimes=updateTimes.filter(time=>now()-time<2000);
    $('update-rate').textContent=updateTimes.length>1 ? `${((updateTimes.length-1)*1000/(updateTimes.at(-1)-updateTimes[0])).toFixed(1)} Hz`:'—';
    $('timing').textContent=`${Math.round(result.inference_ms)} ms/frame`;
    render(); queueDetail(session); queueCloseup(blob, session);
  } catch(error) {if(session===liveSession) say(error.message);}
  finally {detectorPending=false; if(liveScanning && session===liveSession) liveTimer=setTimeout(()=>detectLive(session),0);}
}
function startLive() {
  if(!cameraStream || sourceBusy) return;
  if(sourceKind==='image' || sourceKind==='condition')clearTracks();
  sourceKind='camera';
  for(const t of tracks.items.values())t.lastSeen=now();
  sourceImage=null; conditionOnly=null; stillView=false; liveScanning=true; liveSession++; updateTimes=[]; resetDiscovery();
  $('image-stage').hidden=true; $('camera-panel').hidden=false;
  $('image-title').textContent='Live camera'; $('scan-button').textContent='Pause live scan';
  $('live-dot').classList.add('active'); $('live-status-text').textContent='Live';
  say('Each colour is one item. Cards disappear 3 seconds after the item leaves view.');
  detectLive(liveSession);
}
function preferredCamera(devices) {
  return devices.find(d=>/facetime|macbook.*camera|built.?in|integrated|internal/i.test(d.label) && !/iphone|continuity/i.test(d.label));
}
async function refreshCameras(activeId='') {
  if(!navigator.mediaDevices?.enumerateDevices)return [];
  const devices=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput');
  const select=$('camera-select'), selected=activeId || select.value;
  const automatic=element('option','','Automatic · prefer built-in');automatic.value='';
  const choices=devices.map((d,i)=>{const option=element('option','',d.label || `Camera ${i+1}`);option.value=d.deviceId;return option;});
  select.replaceChildren(automatic,...choices);
  select.value=devices.some(d=>d.deviceId===selected)?selected:'';
  return devices;
}
function cameraConstraints(deviceId='') {
  return {video:{width:{ideal:3840},height:{ideal:2160},aspectRatio:{ideal:16/9},frameRate:{ideal:30},
    ...(deviceId?{deviceId:{exact:deviceId}}:{})},audio:false};
}
async function connectCamera() {
  if(cameraConnecting || sourceBusy)return;
  cameraConnecting=true;$('camera-select').disabled=true;$('camera-button').disabled=true;
  const previous=cameraStream, wasLive=liveScanning;pauseLive();let opened=null;
  try {
    const requested=$('camera-select').value || '', devices=await refreshCameras();
    let deviceId=requested || preferredCamera(devices)?.deviceId || '';
    opened=await navigator.mediaDevices.getUserMedia(cameraConstraints(deviceId));
    // Labels may be hidden until permission is granted. Once available, prefer
    // the laptop camera rather than a browser-default Continuity Camera.
    const available=await refreshCameras(), builtIn=preferredCamera(available);
    if(!requested && builtIn && opened.getVideoTracks()[0].getSettings().deviceId!==builtIn.deviceId){
      opened.getTracks().forEach(track=>track.stop());opened=null;
      opened=await navigator.mediaDevices.getUserMedia(cameraConstraints(builtIn.deviceId));
    }
    cameraStream=opened;
    const video=$('camera'); video.srcObject=cameraStream;
    await video.play();
    if(!video.videoWidth) await new Promise(resolve=>video.addEventListener('loadedmetadata',resolve,{once:true}));
    previous?.getTracks().forEach(track=>track.stop());
    const track=opened.getVideoTracks()[0];activeCameraLabel=track.label || 'Camera';await refreshCameras(track.getSettings().deviceId);
    $('camera-source-note').textContent=`${track.label || 'Camera'} · ${video.videoWidth>=video.videoHeight?'landscape':'portrait'} · ${video.videoWidth} × ${video.videoHeight}`;
    $('source-resolution').textContent=`${video.videoWidth} × ${video.videoHeight}`;
    $('camera-frame').style.setProperty('--source-ratio',video.videoWidth/video.videoHeight);
    $('camera-button').hidden=true; $('scan-button').hidden=false; $('capture-button').hidden=false; $('stop-camera-button').hidden=false;
    clearTracks(); liveSourceKey=''; startLive();
  } catch(error){
    opened?.getTracks().forEach(track=>track.stop());cameraStream=previous;
    if(previous){$('camera').srcObject=previous;await $('camera').play();if(wasLive)startLive();}
    say(`Camera unavailable: ${error.message}`);
  }finally{cameraConnecting=false;$('camera-select').disabled=false;$('camera-button').disabled=false;}
}
function disconnectCamera() {
  pauseLive(); cameraStream?.getTracks().forEach(track=>track.stop()); cameraStream=null; $('camera').srcObject=null;
  $('camera-button').hidden=false; $('scan-button').hidden=true; $('capture-button').hidden=true; $('stop-camera-button').hidden=true;
  $('live-status-text').textContent='Disconnected';
  if(!sourceImage){
    $('camera-panel').hidden=true;$('image-stage').hidden=false;
    const offline=element('div','empty-feed');offline.innerHTML='<svg class="empty-icon" aria-hidden="true"><use href="#i-camera"/></svg>';
    offline.append(element('strong','','Camera disconnected'),element('small','','Reconnect a camera or open a photo.'));
    $('image-stage').replaceChildren(offline);$('image-title').textContent='Camera off';
    for(const t of tracks.items.values()){t.seenInLatest=false;t.current=false;}
  }
  // Freeze the last observations for review; fresh camera connections start new tracks.
  stillView=true; render();
}
// Close-up type: one request per analysed live frame at most, never two in flight.
function queueCloseup(blob, session) {
  if (!closeupAvailable || closeupPending) return;
  closeupPending = true;
  requestImage('/api/closeup-type', blob).then(result => {
    if (session !== liveSession) return;
    closeupState = rollingCloseupType(closeupState.history, {probabilities: result.probabilities, at: now()}, now());
    showCloseup();
  }).catch(() => {}).finally(() => { closeupPending = false; });
}
// Re-run the window without a new sample so a stalled detector cannot leave an old type on screen.
function showCloseup() {
  const box = $('closeup-type');
  if (!box || !closeupState.history.length) return;
  closeupState = closeupReadout(closeupState.history, now());
  box.hidden = !closeupState.history.length;
  box.textContent = closeupState.label
    ? `Close-up: ${typeTitle(closeupState.label)} ${Math.round(closeupState.confidence * 100)}%`
    : 'Close-up: Container';
}
setInterval(showCloseup, 250);
function resetCloseup() { closeupState = {history: []}; const box = $('closeup-type'); if (box) box.hidden = true; }
function resetDiscovery() { searchedViews.clear(); searchRegions=[]; searchView=0; liveTurn=0; }
function clearTracks() {
  resetDiscovery();
  for(const t of tracks.items.values())releaseThumb(t.thumbnail);
  tracks.clear(); cards.clear(); conditionOnly=null; latestFrame=null; resetCloseup();
  $('track-list').replaceChildren(); $('live-overlay').replaceChildren();
  document.getElementById('still-overlay')?.replaceChildren(); render();
  say('Tracks cleared. New items get new IDs.');
}
function element(tag,className,text) {
  const el=document.createElement(tag); if(className) el.className=className;
  if(text!==undefined) el.textContent=text; return el;
}
const verdictFrameSize=()=>latestFrame?[latestFrame.width,latestFrame.height]:[1,1];
function itemVerdict(t,checks,damage) {
  return containerVerdict(t,{still:stillView,markAvailable,frameSize:verdictFrameSize(),checks,damage});
}
function verdictTitle(v,type) {
  return v.verdict==='rejected'?`${typeTitle(v.listedType)} by barcode, camera sees ${typeWord(v.listedType==='metal_can'?'plastic_bottle':'metal_can')}`:typeTitle(type);
}
function createCard(t) {
  const card=element('article','track-card'); card.dataset.trackId=t.id; card.style.setProperty('--track-colour',t.colour);
  const head=element('div','track-head'), thumb=element('img','track-thumb'); thumb.alt='Container crop'; thumb.hidden=true;
  const identity=element('div','track-identity'), heading=element('h3'), id=element('span','track-id',`#${String(t.id).padStart(2,'0')}`);
  const title=element('span','track-title','Container'), summary=element('span','track-progress');
  heading.append(id,title); identity.append(heading); head.append(thumb,identity,summary);
  const verdict=element('p','track-verdict','Not accepted, try again'); verdict.dataset.verdict='try_again';
  const damage=element('div','damage'), damageTop=element('div','damage-top');
  const damageValue=element('strong','damage-value','—'), damageNote=element('small','damage-note','Not measured yet');
  const damageLabel=element('span','damage-label','Crushed-shape confidence');
  damageTop.append(damageLabel,damageValue,damageNote);
  const damageBar=element('div','damage-bar'), damageFill=element('span','damage-fill');
  damageBar.setAttribute('role','meter');damageBar.setAttribute('aria-label','Crushed-shape confidence');
  damageBar.setAttribute('aria-valuemin','0');damageBar.setAttribute('aria-valuemax','100');
  damageBar.append(damageFill); damage.append(damageTop,damageBar);
  const list=element('div','item-checks'), rows=Array.from({length:5},()=>{
    const row=element('div','item-check'), icon=element('span','check-icon'), text=element('div','check-text');
    const name=element('strong'), detail=element('small'); text.append(name,detail); row.append(icon,text); list.append(row);
    return {row,icon,name,detail};
  });
  const foot=element('div','track-foot'), tech=element('details','track-tech'), techBody=element('p');
  tech.append(element('summary','','Technical details'),techBody);
  const guidance=element('p','track-guidance'); guidance.hidden=true;
  card.append(head,verdict,damage,list,guidance,foot,tech); $('track-list').append(card);
  return {card,verdict,thumb,title,summary,rows,foot,guidance,techBody,damage,damageLabel,damageValue,damageNote,damageBar,damageFill};
}
function updateCard(t,time) {
  let c=cards.get(t.id); if(!c){c=createCard(t);cards.set(t.id,c);}
  const read=trackProduct(t,stillView),type=read.product?.container_class || t.type;
  c.card.classList.toggle('absent',!t.current);
  c.title.textContent=` ${typeTitle(type)}`;
  if(t.thumbnail){c.thumb.hidden=false;if(c.thumb.getAttribute('src')!==t.thumbnail)c.thumb.src=t.thumbnail;}
  const checks=trackChecklist(t,time,{still:stillView,markAvailable,conditionAvailable,conditionClasses,conditionEnabled:$('condition-test').checked});
  checks.forEach((check,i)=>{const row=c.rows[i];row.row.className=`item-check ${check.state}`;
    if(row.icon.dataset.state!==check.state){row.icon.dataset.state=check.state;row.icon.innerHTML=`<svg aria-hidden="true"><use href="#s-${check.state}"/></svg>`;}
    const stateWord={pass:'passed',fail:'failed',warn:'needs a look',working:'checking',unavailable:'not available'}[check.state] || 'waiting';
    row.icon.setAttribute('role','img');row.icon.setAttribute('aria-label',`${check.name}: ${stateWord}`);row.icon.title=`${check.name}: ${check.detail}`;
    row.name.textContent=check.name;row.detail.textContent=check.detail;});
  // Count only the checks that apply to this item (a can has no bottle-shape check).
  c.summary.textContent=`${checks.filter(check=>check.state==='pass').length} of ${checks.filter(check=>check.state!=='unavailable').length}`;
  const damage=trackDamage(t), state=itemState(checks,damage), v=itemVerdict(t,checks,damage);
  t.itemState=state; t.damage=damage; t.verdict=v;
  c.verdict.dataset.verdict=v.verdict; c.verdict.textContent=`${VERDICT_COPY[v.verdict]}: ${v.reason}`;
  c.title.textContent=` ${verdictTitle(v,type)}`;
  c.summary.dataset.state=state; c.card.dataset.state=state; c.card.dataset.group=groupOf(state);
  const meter=trackMeter(t,time,{still:stillView,conditionAvailable,conditionClasses,conditionEnabled:$('condition-test').checked});
  const measured=meter?.kind==='damage', meterName=measured?'Damage':'Crushed-shape confidence';
  c.damageLabel.textContent=meterName; c.damageBar.setAttribute('aria-label',meterName);
  c.damage.dataset.level=meter?.level || 'none';
  c.damageBar.hidden=!meter;
  c.damageValue.textContent=meter?`${meter.percent}%`:'—';
  c.damageFill.style.setProperty('--damage',`${meter?.percent ?? 0}%`);
  c.damageNote.textContent=!meter?checks[4].detail:
    measured?{low:'Light wear',some:'Some damage',heavy:'Heavy damage. Check by hand'}[meter.level]:
    t.condition.label==='unclear'?'Uncertain model score · not damage severity':'Model score · not damage severity';
  c.damageBar.setAttribute('aria-valuenow',String(meter?.percent ?? 0));
  c.damageBar.setAttribute('aria-valuetext',!meter?c.damageNote.textContent:
    measured?`${meter.percent}%, ${c.damageNote.textContent}`:`${meter.percent}% confidence in crushed shape; not damage severity`);
  c.foot.textContent=t.detailError?'Couldn’t read this item up close. It will try again.':!t.current?`Out of view, leaving in ${Math.max(0,(tracks.absenceMs-time+t.lastSeen)/1000).toFixed(1)} s`:
    t.cropPixels?(read.product?'Checked up close and found in the product list':'Checked up close'):'Waiting for a close-up look';
  const source=stillView?sourceImage:$('camera');
  const guidance=trackGuidance(t,time,{still:stillView,frameSize:source?sourceSize(source):[0,0],markAvailable});
  c.guidance.hidden=!guidance;
  if(guidance){c.guidance.dataset.code=guidance.code;if(c.guidance.textContent!==guidance.message)c.guidance.textContent=guidance.message;}
  c.techBody.textContent=[...checks.map(check=>check.tech).filter(Boolean),
    t.cropPixels?`Close-up crop ${t.cropPixels.join(' × ')} px`:'',t.detailError?`Error: ${t.detailError}`:''].filter(Boolean).join('\n') || 'No readings yet';
  return guidance;
}
function outline(overlay,box,colour,kind='container',polygon=null) {
  if(!box || box[2]<=box[0] || box[3]<=box[1]) return;
  const node=element('div',`container-outline${kind==='reading'?' detail-reading':kind==='mark'?' detail-mark':kind==='barcode'?' detail-barcode':''}`);
  node.style.borderColor=colour; node.style.setProperty('--track-colour',colour);
  if(polygon && kind==='container') {
    node.classList.add('oriented');node.style.inset='0';
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox','0 0 100 100');svg.setAttribute('preserveAspectRatio','none');
    const shape=document.createElementNS('http://www.w3.org/2000/svg','polygon');shape.setAttribute('points',polygon.map(p=>p.map(v=>v*100).join(',')).join(' '));
    shape.setAttribute('fill','none');shape.setAttribute('stroke',colour);shape.setAttribute('vector-effect','non-scaling-stroke');svg.append(shape);node.append(svg);
  } else {
    Object.assign(node.style,{left:`${box[0]*100}%`,top:`${box[1]*100}%`,width:`${(box[2]-box[0])*100}%`,height:`${(box[3]-box[1])*100}%`});
  }
  overlay.append(node);
}
function renderCameraGuidance(items,hints) {
  const panel=$('camera-guidance');
  panel.hidden=Boolean(conditionOnly) || !(cameraStream || sourceImage);
  const rows=items.filter(t=>hints.get(t.id) && hints.get(t.id).code!=='checking')
    .map(t=>({text:`#${String(t.id).padStart(2,'0')} · ${hints.get(t.id).message}`,colour:t.colour}));
  if(!rows.length)rows.push({text:!items.length?'Place containers fully in view with space between them':
    items.some(t=>hints.get(t.id)?.code==='checking')?'Checking containers…':'No capture adjustments needed'});
  const signature=JSON.stringify(rows);
  if(panel.dataset.signature===signature)return;
  panel.dataset.signature=signature;
  panel.replaceChildren(...rows.map(({text,colour})=>{
    const row=element('p','',text);if(colour)row.style.setProperty('--track-colour',colour);return row;
  }));
}
function render() {
  const time=now(); if(liveScanning) tracks.expire(time);
  const items=tracks.visible(time,stillView || !liveScanning);
  const inView=items.filter(t=>t.current);
  const diagnostics=latestFrame?.diagnostics, stages=$('detection-stages');
  stages.hidden=!diagnostics;
  if(diagnostics)stages.textContent=`Detection at ${diagnostics.full_frame_imgsz}px · `+
    Object.entries(diagnostics.counts).map(([name,count])=>`${name.replaceAll('_',' ')}: ${count}`).join(' · ');
  $('count').textContent=String(inView.length); $('tracked-count').textContent=String(items.length);
  $('register-count').textContent=items.length; $('report-button').disabled=!items.length && !conditionOnly && !batch.size;
  const saveable=conditionOnly?[]:items.filter(t=>t.current || t.seenInLatest), fresh=saveable.filter(t=>!t.batchKey).length;
  $('add-batch-button').disabled=!saveable.length || sourceBusy;
  $('add-batch-button').textContent=fresh?`Add ${fresh} item${fresh===1?'':'s'} to batch`:
    saveable.length?`Update ${saveable.length} item${saveable.length===1?'':'s'} in batch`:'Add items to batch';
  const ids=new Set(items.map(t=>t.id));
  for(const [id,c] of cards) if(!ids.has(id)){releaseThumb(c.thumb.src);c.card.remove();cards.delete(id);}
  $('track-list').querySelector('.empty-register')?.remove();
  const hints=new Map(items.map(t=>[t.id,updateCard(t,time)]));
  renderCameraGuidance(inView,hints);
  lastItems=items; renderSummary();
  if(!items.length && !conditionOnly) {
    const empty=element('div','empty-register');empty.innerHTML='<svg class="empty-icon" aria-hidden="true"><use href="#i-bottle"/></svg>';
    empty.append(element('strong','','No containers yet'),element('p','','Place containers fully in view with space between them and labels facing the camera.'));$('track-list').append(empty);
  }
  for(const overlay of [$('live-overlay'),$('still-overlay')].filter(Boolean)) {
    overlay.replaceChildren();
    for(const t of inView){outline(overlay,t.box,t.colour,'container',t.polygon);
      for(const region of t.overlays)
        if(stillView || time-region.at<1600 && trackIoU(t.box,region.containerBox)>.65)
          outline(overlay,region.box,t.colour,region.kind);}
  }
}
function showImage(image,title) {
  sourceImage=image; stillView=true; $('camera-panel').hidden=true;
  const [width,height]=sourceSize(image);$('image-stage').style.setProperty('--source-ratio',width/height); $('image-stage').hidden=false;
  $('image-stage').replaceChildren(image,element('div','overlay')); $('image-stage').lastChild.id='still-overlay';
  $('image-title').textContent=title; $('live-status-text').textContent='Still image';
  $('source-resolution').textContent=sourceSize(image).join(' × ');
}
async function imageFromBlob(blob) {
  const image=new Image(), url=URL.createObjectURL(blob);
  try{image.src=url;await image.decode();}catch(error){URL.revokeObjectURL(url);throw error;}
  if(sourceUrl)URL.revokeObjectURL(sourceUrl);sourceUrl=url;return image;
}
async function analyseStill(blob,{fresh=true,title='Photo'}={}) {
  sourceBusy=true; pauseLive(); const session=liveSession;
  $('capture-button').disabled=true; $('file-input').disabled=true; $('camera-button').disabled=true;
  try {
    if(fresh)clearTracks();
    const generation=tracks.generation;
    const image=await imageFromBlob(blob); if(session!==liveSession || generation!==tracks.generation)return;
    sourceKind=fresh?'image':'camera-still';
    showImage(image,title);say('Inspecting each container…');
    // Search a 2560 px copy (same test-split recall, ~3.6x smaller); item crops below still use full resolution.
    const upload=await canvasBlob(frameCanvas(image,2560),.9);
    const result=await requestImage('/api/detect?batch=1',upload);if(session!==liveSession || generation!==tracks.generation)return;
    latestFrame=result;tracks.update(result,now(),true);$('timing').textContent=`${Math.round(result.inference_ms)} ms/frame`;render();
    // Let a previous live crop finish before scheduling this still; its session cannot apply.
    if(detailRequest)await detailRequest;
    for(const t of tracks.visible(now(),true)) {
      if(session!==liveSession || generation!==tracks.generation)return;
      // Only inspect items found in this capture, never retained absent items.
      if(!t.seenInLatest)continue;
      await launchDetail(t,image,session,true);
    }
    if(session!==liveSession)return false;
    say('Still analysed. Resume the live scan to continue tracking.');
    return true;
  } catch(error){if(session===liveSession)say(error.message);return false;}
  finally{sourceBusy=false;$('capture-button').disabled=false;$('file-input').disabled=false;$('camera-button').disabled=false;render();}
}
async function captureStill() {
  if(!cameraStream || sourceBusy || !$('camera').videoWidth)return;
  const blob=await canvasBlob(frameCanvas($('camera'),Infinity),.98);
  if(await analyseStill(blob,{fresh:false,title:'Captured still'})){
    const added=addToBatch('Captured still');
    say(`Still analysed and saved to the batch${added?` (${added} new)`:''}. Resume the live scan to continue tracking.`);
  }
}
async function openPhotos(files) {
  const list=[...files]; if(!list.length)return;
  const before=batch.size; let failed=0;
  for(let i=0;i<list.length;i++) {
    const label=list.length>1?`Photo ${i+1} of ${list.length}`:'Photo';
    say(`Scanning ${label.toLowerCase()}…`);
    if(await analyseStill(list[i],{title:label}))addToBatch(list[i].name || label);else failed++;
  }
  const added=batch.size-before, photos=list.length-failed;
  say(`${photos} photo${photos===1?'':'s'} scanned, ${added} item${added===1?'':'s'} added to the batch.`+
    (failed?` ${failed} photo${failed===1?'':'s'} couldn’t be read.`:''));
  if(list.length>1)setView('batch');
}
function issueText(r) {
  const issue=r.checks.find(check=>check.state==='fail' || check.state==='warn');
  if(issue)return issue.detail;
  if(r.damage?.level==='heavy')return 'Heavy damage';
  if(r.state==='pass')return 'All checks passed';
  // Lower-case the first letter only for ordinary words, so "BCRS mark" keeps its capitals.
  const open=r.checks.filter(check=>check.state!=='pass' && check.state!=='unavailable')
    .map(check=>/^[A-Z]{2}/.test(check.name)?check.name:check.name.charAt(0).toLowerCase()+check.name.slice(1));
  return open.length?`Not yet: ${open.join(', ')}`:'Checks incomplete';
}
function addToBatch(source) {
  const time=now(); let added=0;
  for(const t of tracks.visible(time,true)) {
    if(!(t.current || t.seenInLatest))continue;
    const read=trackProduct(t,stillView), type=read.product?.container_class || t.type;
    const checks=trackChecklist(t,time,{still:stillView,markAvailable,conditionAvailable,conditionClasses,conditionEnabled:$('condition-test').checked});
    const damage=trackDamage(t);
    // Adding the same live track again updates its record instead of counting it twice.
    let record=t.batchKey && batch.get(t.batchKey);
    if(!record){record={key:`b${++batchSeq}`,number:batchSeq};t.batchKey=record.key;added++;}
    const verdict=itemVerdict(t,checks,damage);
    Object.assign(record,{source,colour:t.colour,type,title:verdictTitle(verdict,type),state:itemState(checks,damage),damage,verdict,
      checks:checks.map(({name,state,detail})=>({name,state,detail})),barcode:read.code,product:read.product?.name || null,
      container_shape:t.condition || null,
      crushed_shape_confidence_percent:trackShapeConfidence(t,time,{still:stillView,conditionAvailable,conditionClasses,conditionEnabled:$('condition-test').checked}),
      thumbnail:t.thumbnail || null,saved_at:new Date().toISOString()});
    if(record.thumbnail)batchThumbs.add(record.thumbnail);
    batch.set(record.key,record);
  }
  renderBatch(); render();
  return added;
}
function batchSummary(records=[...batch.values()]) {
  const counts={pass:0,checking:0,problem:0};
  for(const r of records)counts[groupOf(r.state)]++;
  const measured=records.filter(r=>r.damage);
  return {total:records.length,look_fine:counts.pass,need_a_look:counts.problem,checking:counts.checking,
    damage_measured:measured.length,
    average_damage_percent:measured.length?Math.round(measured.reduce((sum,r)=>sum+r.damage.percent,0)/measured.length):null};
}
function renderSummary() {
  const records=registerView==='batch'?[...batch.values()]:lastItems.map(t=>({state:t.itemState || 'waiting',damage:t.damage}));
  const s=batchSummary(records), shown={all:s.total,pass:s.look_fine,problem:s.need_a_look,checking:s.checking};
  for(const [key,value] of Object.entries(shown))$(`sum-${key}`).textContent=value;
  for(const [key,value] of [['pass',s.look_fine],['checking',s.checking],['problem',s.need_a_look]])
    $(`bar-${key}`).style.setProperty('--share',s.total?value/s.total:0);
  $('sum-damage').hidden=!s.damage_measured;
  $('sum-damage').textContent=s.damage_measured?`Average damage ${s.average_damage_percent}% across ${s.damage_measured} measured item${s.damage_measured===1?'':'s'}`:'';
  $('filter-empty').hidden=!s.total || shown[registerFilter]>0;
}
function renderBatch() {
  const list=$('batch-list'); list.replaceChildren();
  $('batch-count').textContent=batch.size; $('clear-batch-button').disabled=!batch.size; $('export-batch-button').disabled=!batch.size;
  if(!batch.size) {
    const empty=element('div','empty-register');empty.innerHTML='<svg class="empty-icon" aria-hidden="true"><use href="#i-stack"/></svg>';
    empty.append(element('strong','','Batch is empty'),element('p','','Open photos or capture stills, or add the items in view.'));list.append(empty);
  }
  for(const r of [...batch.values()].reverse()) {
    const row=element('details','batch-row'); row.dataset.state=r.state; row.dataset.group=groupOf(r.state);
    row.style.setProperty('--track-colour',r.colour);
    const head=element('summary','batch-head'), thumb=element('span','batch-thumb');
    if(r.thumbnail){const img=element('img');img.src=r.thumbnail;img.alt='';thumb.append(img);}
    else thumb.innerHTML=`<svg class="batch-glyph" aria-hidden="true"><use href="#${r.type==='metal_can'?'i-can':'i-bottle'}"/></svg>`;
    const text=element('span','batch-text');
    text.append(element('strong','',`#${String(r.number).padStart(2,'0')} ${r.title}`),element('small','',issueText(r)),element('small','batch-source',r.source));
    // Measured damage wins; a shape score keeps its own neutral level.
    const score=r.crushed_shape_confidence_percent, shown=r.damage?r.damage.percent:score;
    const damage=element('span','batch-damage',shown==null?'—':`${shown}%`);
    damage.dataset.level=r.damage?.level || (score==null?'none':'score');
    // Only a shape score needs a caption, so it cannot be read as damage.
    if(!r.damage && score!=null)damage.append(element('small','batch-score-label','Crushed-shape confidence'));
    damage.setAttribute('aria-label',r.damage?`Damage ${r.damage.percent}%`:score==null?'Shape confidence not available':`Crushed-shape confidence ${score}%; not damage severity`);
    const pill=element('span','track-progress',{pass:'Looks fine',problem:'Needs a look'}[r.state] || 'Checking'); pill.dataset.state=r.state;
    head.append(thumb,text,damage,pill);
    const checks=element('div','item-checks');
    for(const check of r.checks) {
      const line=element('div',`item-check ${check.state}`), icon=element('span','check-icon'), body=element('div','check-text');
      icon.innerHTML=`<svg aria-hidden="true"><use href="#s-${check.state}"/></svg>`;
      body.append(element('strong','',check.name),element('small','',check.detail)); line.append(icon,body); checks.append(line);
    }
    row.append(head,checks); list.append(row);
  }
  renderSummary();
}
function clearBatch() {
  const inUse=new Set([...tracks.items.values()].map(t=>t.thumbnail));
  for(const url of batchThumbs)if(!inUse.has(url))URL.revokeObjectURL(url);
  batchThumbs.clear(); batch.clear(); batchSeq=0;
  for(const t of tracks.items.values())t.batchKey=null;
  renderBatch(); render(); say('Batch cleared.');
}
function setView(view) {
  registerView=view;
  for(const [name,tab] of [['live',$('tab-live')],['batch',$('tab-batch')]]) {
    tab.setAttribute('aria-selected',String(name===view)); tab.setAttribute('tabindex',name===view?'0':'-1');
  }
  $('live-panel').hidden=view!=='live'; $('batch-panel').hidden=view!=='batch'; $('compact-toggle').hidden=view!=='live';
  renderSummary();
}
function setFilter(filter) {
  registerFilter=filter; $('track-list').dataset.filter=filter; $('batch-list').dataset.filter=filter;
  for(const name of ['all','problem','pass','checking'])$(`filter-${name}`).setAttribute('aria-pressed',String(name===filter));
  renderSummary();
}
async function testConditionPhoto(blob) {
  sourceBusy=true; pauseLive();clearTracks();const session=liveSession, generation=tracks.generation;
  try {
    const image=await imageFromBlob(blob);if(session!==liveSession || generation!==tracks.generation)return;sourceKind='condition';showImage(image,'Bottle shape test');
    const result=await requestImage(`/api/condition?regions=${encodeURIComponent('[[0,0,1,1]]')}&classes=${encodeURIComponent('["plastic_bottle"]')}`,blob);
    if(session!==liveSession || generation!==tracks.generation)return;
    conditionOnly=result;render();
    const card=element('article','track-card');card.style.setProperty('--track-colour',TRACK_COLOURS[0]);
    card.append(element('h3','','Bottle shape test'));
    const item=result.observations?.[0];
    card.append(element('p','message',Number.isFinite(item?.probabilities?.crushed)?`Crushed-shape confidence: ${Math.round(item.probabilities.crushed*100)}%`:'Shape confidence not available'));
    card.append(element('p','detail-note',item?.reason || 'Experimental. Container, barcode, volume and mark were not assessed.'));
    $('track-list').replaceChildren(card);say('Shape-only photo test. This does not verify a container or its label.');
  }catch(error){if(session===liveSession)say(error.message);}finally{sourceBusy=false;}
}
function exportScan() {
  const report={schema_version:3,official_refund_decision:false,created_at:new Date().toISOString(),model:modelName,source_pixels:$('source-resolution').textContent,
    acceptance_verified:false,emptiness_verified:false,condition_experimental:true,condition_photo_test:conditionOnly,
    items:tracks.visible(now(),stillView || !liveScanning).map(t=>{
      const checks=trackChecklist(t,now(),{still:stillView,markAvailable,conditionAvailable,conditionClasses,conditionEnabled:$('condition-test').checked}),damage=trackDamage(t);
      const type=trackProduct(t,stillView).product?.container_class || t.type;
      return {id:t.id,colour:t.colour,in_view:t.current,bbox:t.box,
      type:t.type,detector_score:t.score,barcode_reads:Object.fromEntries(t.codes),product:trackProduct(t,stillView).product,
      bcrs_mark:t.mark,container_shape:t.condition,bottle_shape:type==='plastic_bottle'?t.condition:null,
      crushed_shape_confidence_percent:trackShapeConfidence(t,now(),{still:stillView,conditionAvailable,conditionClasses,conditionEnabled:$('condition-test').checked}),
      damage,checks,verdict:itemVerdict(t,checks,damage)};}),
    ...(latestFrame?.diagnostics?{detection_diagnostics:latestFrame.diagnostics}:{}),
    batch:{summary:batchSummary(),items:[...batch.values()].map(({thumbnail,...record})=>record)}};
  const url=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'})),link=element('a');
  link.href=url;link.download=`bcrs-scan-${Date.now()}.json`;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
$('camera-button').addEventListener('click',connectCamera);
$('camera-select').addEventListener('change',()=>{if(cameraStream)connectCamera();});
if(typeof navigator!=='undefined')refreshCameras().catch(()=>{});
$('scan-button').addEventListener('click',()=>liveScanning?pauseLive():startLive());
$('stop-camera-button').addEventListener('click',disconnectCamera);
$('capture-button').addEventListener('click',captureStill);
$('reset-button').addEventListener('click',clearTracks);
$('report-button').addEventListener('click',exportScan);
$('condition-test').addEventListener('change',render);
$('file-input').addEventListener('change',async event=>{const files=[...event.target.files];event.target.value='';await openPhotos(files);});
$('add-batch-button').addEventListener('click',()=>{
  const added=addToBatch(liveScanning?'Live camera':$('image-title').textContent || 'Camera');
  say(added?`${added} item${added===1?'':'s'} added to the batch.`:'Batch updated with the latest checks for these items.');
});
$('clear-batch-button').addEventListener('click',clearBatch);
$('export-batch-button').addEventListener('click',exportScan);
$('tab-live').addEventListener('click',()=>setView('live'));
$('tab-batch').addEventListener('click',()=>setView('batch'));
for(const tab of [$('tab-live'),$('tab-batch')])tab.addEventListener('keydown',event=>{
  if(event.key!=='ArrowLeft' && event.key!=='ArrowRight')return;
  event.preventDefault(); const next=registerView==='live'?'batch':'live'; setView(next); $(`tab-${next}`).focus();
});
for(const name of ['all','problem','pass','checking'])$(`filter-${name}`).addEventListener('click',()=>setFilter(name));
$('compact-toggle').addEventListener('click',()=>{
  const compact=$('track-list').dataset.density!=='compact';
  $('track-list').dataset.density=compact?'compact':'comfortable'; $('compact-toggle').setAttribute('aria-pressed',String(compact));
});
renderBatch(); setView('live');
$('condition-photo').addEventListener('change',async event=>{const file=event.target.files[0];if(file)await testConditionPhoto(file);event.target.value='';});
setInterval(()=>{if(liveScanning)render();},250);
const clockTime=new Intl.DateTimeFormat('en-SG',{hour:'numeric',minute:'2-digit',second:'2-digit',hour12:true});
const clockDate=new Intl.DateTimeFormat('en-SG',{weekday:'short',day:'numeric',month:'short'});
function tickClock() {
  const date=new Date();
  $('clock-time').textContent=clockTime.format(date);$('clock-date').textContent=clockDate.format(date);
  $('clock').setAttribute('datetime',date.toISOString());
}
tickClock();setInterval(tickClock,1000);
fetch('/api/health').then(response=>response.json()).then(health=>{
  modelName=health.model;markAvailable=Boolean(health.experimental_mark_available);conditionAvailable=Boolean(health.experimental_condition_available);closeupAvailable=Boolean(health.experimental_closeup_available);
  conditionClasses=health.experimental_condition_classes || (conditionAvailable?['plastic_bottle']:[]);
  $('condition-note').textContent=conditionClasses.includes('metal_can')?'Bottle and can shape models loaded. Shape is not a damage percentage or an emptiness check.':'Bottle shape only; can shape model not loaded. Shape does not verify all damage or emptiness.';
  if(health.status!=='ready')say('The detection model is offline. Restart the scanner to load it.');
  $('condition-controls').hidden=!conditionAvailable;render();
}).catch(()=>{say('The local analysis server is unavailable.');});
