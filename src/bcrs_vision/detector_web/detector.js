"use strict";
const $ = id => document.getElementById(id);
const tracks = new ContainerTracks();
let cameraStream = null, sourceImage = null, sourceUrl = null;
let liveScanning = false, stillView = false, liveSession = 0, liveTimer = null;
let detectorPending = false, detailRequest = null, sourceBusy = false;
let markAvailable = false, conditionAvailable = false, modelName = 'unknown';
let updateTimes = [], latestFrame = null, conditionOnly = null;
let sourceKind='none', liveSourceKey='', searchView=0, searchViews=48, liveTurn=0, cameraConnecting=false, activeCameraLabel='Camera';
const cards = new Map();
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
  if (conditionAvailable && $('condition-test').checked && type==='plastic_bottle' && (still || !t.condition || now()-t.conditionAt>2000)) calls.push(['condition',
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
      if(t.thumbnail)URL.revokeObjectURL(t.thumbnail);t.thumbnail=thumbUrl;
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
  liveScanning=false; liveSession++; clearTimeout(liveTimer); liveTimer=null;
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
    const blob=await canvasBlob(frameCanvas($('camera'),1920),.94);
    const focus=tracks.visible(now()).filter(t=>!t.current || t.score<.6 || t.detection.focused_view)
      .sort((a,b)=>(a.focusAt || 0)-(b.focusAt || 0))[0];
    // One extra view per frame: alternate discovery with native item tracking.
    // Avoid periodic long sweeps freezing all boxes together.
    const useFocus=focus && liveTurn++%2===1;
    if(useFocus)focus.focusAt=now();
    const extra=useFocus?(focus.detection.search_view!=null?`&search=${focus.detection.search_view}`:
      `&focus=${encodeURIComponent(JSON.stringify(focus.box))}`):`&search=${searchView++%searchViews}`;
    const result=await requestImage(`/api/detect?mode=live&batch=1${extra}`,blob);
    if(session!==liveSession || generation!==tracks.generation) return;
    if(sourceSize($('camera')).some((value,i)=>value!==dimensions[i])){clearTracks();return;}
    latestFrame=result; tracks.update(result,now());
    if(result.search_views)searchViews=result.search_views;
    updateTimes.push(now()); updateTimes=updateTimes.filter(time=>now()-time<2000);
    $('update-rate').textContent=updateTimes.length>1 ? `${((updateTimes.length-1)*1000/(updateTimes.at(-1)-updateTimes[0])).toFixed(1)} Hz`:'—';
    $('timing').textContent=`${Math.round(result.inference_ms)} ms/frame`;
    render(); queueDetail(session);
  } catch(error) {if(session===liveSession) say(error.message);}
  finally {detectorPending=false; if(liveScanning && session===liveSession) liveTimer=setTimeout(()=>detectLive(session),0);}
}
function startLive() {
  if(!cameraStream || sourceBusy) return;
  if(sourceKind==='image' || sourceKind==='condition')clearTracks();
  sourceKind='camera';
  for(const t of tracks.items.values())t.lastSeen=now();
  sourceImage=null; conditionOnly=null; stillView=false; liveScanning=true; liveSession++; updateTimes=[]; searchView=0;liveTurn=0;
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
function clearTracks() {
  for(const t of tracks.items.values())if(t.thumbnail)URL.revokeObjectURL(t.thumbnail);
  tracks.clear(); cards.clear(); conditionOnly=null; latestFrame=null;
  $('track-list').replaceChildren(); $('live-overlay').replaceChildren();
  document.getElementById('still-overlay')?.replaceChildren(); render();
  say('Tracks cleared. New items get new IDs.');
}
function element(tag,className,text) {
  const el=document.createElement(tag); if(className) el.className=className;
  if(text!==undefined) el.textContent=text; return el;
}
function createCard(t) {
  const card=element('article','track-card'); card.dataset.trackId=t.id; card.style.setProperty('--track-colour',t.colour);
  const head=element('div','track-head'), thumb=element('img','track-thumb'); thumb.alt='Container crop'; thumb.hidden=true;
  const identity=element('div','track-identity'), id=element('span','track-id',`Item ${String(t.id).padStart(2,'0')}`);
  const title=element('h3','','Container'), summary=element('span','track-progress'); identity.append(id,title); head.append(thumb,identity,summary);
  const list=element('div','item-checks'), rows=Array.from({length:5},()=>{
    const row=element('div','item-check'), icon=element('span','check-icon'), text=element('div','check-text');
    const name=element('strong'), detail=element('small'); text.append(name,detail); row.append(icon,text); list.append(row);
    return {row,icon,name,detail};
  });
  const foot=element('div','track-foot'), tech=element('details','track-tech'), techBody=element('p');
  tech.append(element('summary','','Technical details'),techBody);
  card.append(head,list,foot,tech); $('track-list').append(card);
  return {card,thumb,title,summary,rows,foot,techBody};
}
function updateCard(t,time) {
  let c=cards.get(t.id); if(!c){c=createCard(t);cards.set(t.id,c);}
  const read=trackProduct(t,stillView),type=read.product?.container_class || t.type;
  c.card.classList.toggle('absent',!t.current);
  c.title.textContent=type==='plastic_bottle'?'Plastic bottle':type==='metal_can'?'Metal can':'Container, type unclear';
  if(t.thumbnail){c.thumb.hidden=false;if(c.thumb.getAttribute('src')!==t.thumbnail)c.thumb.src=t.thumbnail;}
  const checks=trackChecklist(t,time,{still:stillView,markAvailable,conditionAvailable,conditionEnabled:$('condition-test').checked});
  checks.forEach((check,i)=>{const row=c.rows[i];row.row.className=`item-check ${check.state}`;
    if(row.icon.dataset.state!==check.state){row.icon.dataset.state=check.state;row.icon.innerHTML=`<svg aria-hidden="true"><use href="#s-${check.state}"/></svg>`;}
    row.icon.setAttribute('role','img');row.icon.setAttribute('aria-label',{pass:'Passed',fail:'Failed',warn:'Needs a look',working:'Checking',unavailable:'Not available'}[check.state] || 'Waiting');
    row.name.textContent=check.name;row.detail.textContent=check.detail;});
  c.summary.textContent=`${checks.filter(check=>check.state==='pass').length} of 5`;
  const states=checks.map(check=>check.state).filter(state=>state!=='unavailable');
  c.summary.dataset.state=states.some(state=>state==='fail' || state==='warn')?'problem':states.every(state=>state==='pass')?'pass':states.includes('working')?'working':'waiting';
  c.card.dataset.state=c.summary.dataset.state;
  c.foot.textContent=t.detailError?'Couldn’t read this item up close. It will try again.':!t.current?`Out of view, leaving in ${Math.max(0,(tracks.absenceMs-time+t.lastSeen)/1000).toFixed(1)} s`:
    t.cropPixels?(read.product?'Checked up close and found in the product list':'Checked up close'):'Waiting for a close-up look';
  c.techBody.textContent=[...checks.map(check=>check.tech).filter(Boolean),
    t.cropPixels?`Close-up crop ${t.cropPixels.join(' × ')} px`:'',t.detailError?`Error: ${t.detailError}`:''].filter(Boolean).join('\n') || 'No readings yet';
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
function render() {
  const time=now(); if(liveScanning) tracks.expire(time);
  const items=tracks.visible(time,stillView || !liveScanning);
  const inView=items.filter(t=>t.current);
  $('count').textContent=String(inView.length); $('tracked-count').textContent=String(items.length);
  $('register-count').textContent=items.length; $('report-button').disabled=!items.length && !conditionOnly;
  const ids=new Set(items.map(t=>t.id));
  for(const [id,c] of cards) if(!ids.has(id)){if(c.thumb.src)URL.revokeObjectURL(c.thumb.src);c.card.remove();cards.delete(id);}
  $('track-list').querySelector('.empty-register')?.remove();
  for(const t of items) updateCard(t,time);
  if(!items.length && !conditionOnly) {
    const empty=element('div','empty-register');empty.innerHTML='<svg class="empty-icon" aria-hidden="true"><use href="#i-bottle"/></svg>';
    empty.append(element('strong','','No containers yet'),element('p','','Hold bottles or cans up with their labels facing the camera.'));$('track-list').append(empty);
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
    showImage(image,title);say('Inspecting each container at the image’s original resolution…');
    const result=await requestImage('/api/detect?batch=1',blob);if(session!==liveSession || generation!==tracks.generation)return;
    latestFrame=result;tracks.update(result,now(),true);$('timing').textContent=`${Math.round(result.inference_ms)} ms/frame`;render();
    // Let a previous live crop finish before scheduling this still; its session cannot apply.
    if(detailRequest)await detailRequest;
    for(const t of tracks.visible(now(),true)) {
      if(session!==liveSession || generation!==tracks.generation)return;
      // Only inspect items found in this capture, never retained absent items.
      if(!t.seenInLatest)continue;
      await launchDetail(t,image,session,true);
    }
    if(session===liveSession)say('Still analysed. Resume the live scan to continue tracking.');
  } catch(error){if(session===liveSession)say(error.message);}
  finally{sourceBusy=false;$('capture-button').disabled=false;$('file-input').disabled=false;$('camera-button').disabled=false;render();}
}
async function captureStill() {
  if(!cameraStream || sourceBusy || !$('camera').videoWidth)return;
  const blob=await canvasBlob(frameCanvas($('camera'),Infinity),.98);
  await analyseStill(blob,{fresh:false,title:'Captured still'});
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
    card.append(element('p','message',item?`${item.label} · ${Math.round((item.confidence||0)*100)}% model score`:'No result'));
    card.append(element('p','detail-note',item?.reason || 'Experimental. Container, barcode, volume and mark were not assessed.'));
    $('track-list').replaceChildren(card);say('Shape-only photo test. This does not verify a container or its label.');
  }catch(error){if(session===liveSession)say(error.message);}finally{sourceBusy=false;}
}
function exportScan() {
  const report={schema_version:2,created_at:new Date().toISOString(),model:modelName,source_pixels:$('source-resolution').textContent,
    acceptance_verified:false,emptiness_verified:false,condition_experimental:true,condition_photo_test:conditionOnly,
    items:tracks.visible(now(),stillView || !liveScanning).map(t=>({id:t.id,colour:t.colour,in_view:t.current,bbox:t.box,
      type:t.type,detector_score:t.score,barcode_reads:Object.fromEntries(t.codes),product:trackProduct(t,stillView).product,
      bcrs_mark:t.mark,bottle_shape:t.condition,checks:trackChecklist(t,now(),{still:stillView,markAvailable,conditionAvailable,conditionEnabled:$('condition-test').checked})}))};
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
$('file-input').addEventListener('change',async event=>{const file=event.target.files[0];if(file){await analyseStill(file);}event.target.value='';});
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
  modelName=health.model;markAvailable=Boolean(health.experimental_mark_available);conditionAvailable=Boolean(health.experimental_condition_available);
  if(health.status!=='ready')say('The detection model is offline. Restart the scanner to load it.');
  $('condition-controls').hidden=!conditionAvailable;render();
}).catch(()=>{say('The local analysis server is unavailable.');});
