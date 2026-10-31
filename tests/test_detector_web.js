const {test}=require('node:test');const assert=require('node:assert/strict');
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
function scanner(){
 let time=0;const ids=new Map();
 class Element {
  constructor(){this.children=[];this.attrs={};this.dataset={};this.textContent='';this.checked=true;this.style={setProperty(){}};this.classList={add(){},remove(){},toggle(){}};this.width=1000;this.height=1000;this.listeners={};}
  get lastChild(){return this.children.at(-1);}
  append(...els){for(const e of els){e.parent=this;this.children.push(e);}}
  replaceChildren(...els){this.children=[];this.append(...els);}
  remove(){if(this.parent)this.parent.children=this.parent.children.filter(x=>x!==this);}
  querySelector(selector){return this.children.find(x=>x.className===selector.slice(1))||null;}
  getAttribute(name){return this.attrs[name]||null;}
  setAttribute(name,val){this.attrs[name]=val;}
  addEventListener(name,fn){this.listeners[name]=fn;}
  getContext(){return {drawImage(){}};}
  toBlob(fn){fn({type:'image/jpeg'});}
  toDataURL(){return 'data:image/jpeg,test';}
  click(){}
 }
 const element=id=>{if(!ids.has(id))ids.set(id,new Element());return ids.get(id);};
 class ImageElement extends Element {async decode(){}}
 const context=vm.createContext({console,Image:ImageElement,document:{getElementById:element,createElement:()=>new Element(),createElementNS:()=>new Element()},
  performance:{now:()=>time},AbortController,URL:{createObjectURL:()=>'',revokeObjectURL(){}},Blob,
  setTimeout:()=>1,clearTimeout(){},setInterval(){},fetch:async()=>({ok:true,json:async()=>({status:'ready',model:'test',experimental_mark_available:true,experimental_condition_available:true})})});
 for(const name of ['container-tracks.js','verdict.js','detector.js'])vm.runInContext(fs.readFileSync(path.join(__dirname,'../src/bcrs_vision/detector_web',name),'utf8'),context);
 return {run:code=>vm.runInContext(code,context),element,advance:ms=>time+=ms};
}
const frame={width:1000,height:1000,detections:[{class_name:'plastic_bottle',confidence:.85,bbox_xyxy:[100,100,300,900]},{class_name:'metal_can',confidence:.9,bbox_xyxy:[600,200,850,800]}]};
test('loaded can condition model runs per item and reaches cards, batch and export',async()=>{
 const s=scanner();for(let i=0;i<4;i++)await Promise.resolve();
 s.run(`tracks.update(${JSON.stringify(frame)},0,true);stillView=true;liveSession=5;conditionAvailable=true;
 conditionClasses=['plastic_bottle','metal_can'];markAvailable=false;let requests=[];
 fetch=async url=>{requests.push(url);return {ok:true,json:async()=>url.startsWith('/api/condition')?
 {model:'router',observations:[{label:'crushed',confidence:.95,probabilities:{intact:.05,crushed:.95},container_class:'metal_can',model:'psu-can'}]}:{barcodes:[]}}};`);
 await s.run('launchDetail(tracks.items.get(2),{width:1000,height:1000},5,true)');
 assert.match(s.run('requests.find(url=>url.startsWith("/api/condition"))'),/metal_can/);
 assert.equal(s.run('cards.get(2).rows[4].name.textContent'),'Can shape');
 assert.equal(s.run('cards.get(2).rows[4].detail.textContent'),'Crushed or flattened. Check by hand');
 assert.equal(s.run('cards.get(2).damageValue.textContent'),'95%');
 assert.match(s.run('cards.get(2).damageNote.textContent'),/not damage severity/);
 // A shape score is not damage, so it never takes the damage colours.
 assert.equal(s.run('cards.get(2).damage.dataset.level'),'score');
 assert.equal(s.run('cards.get(2).damageLabel.textContent'),'Crushed-shape confidence');
 assert.equal(s.run('tracks.items.get(1).condition'),null);
 assert.equal(s.run('tracks.items.get(2).condition.model'),'psu-can');
 s.run('addToBatch("test");let exported;URL.createObjectURL=blob=>{exported=blob;return "test";};exportScan();');
 const report=JSON.parse(await s.run('exported.text()'));
 assert.equal(report.items[1].container_shape.label,'crushed');
 assert.equal(report.items[1].bottle_shape,null);
 assert.equal(report.batch.items[1].container_shape.model,'psu-can');
 assert.equal(report.items[1].crushed_shape_confidence_percent,95);
 assert.equal(report.items[1].damage,null);
 assert.equal(report.batch.items[1].crushed_shape_confidence_percent,95);
 assert.equal(s.element('batch-list').children[0].children[0].children[2].dataset.level,'score');
 // The caption separates a shape score from damage; a dash or a damage figure needs none.
 const figure=i=>s.element('batch-list').children[i].children[0].children[2];
 assert.equal(figure(0).children.length,1);assert.equal(figure(1).children.length,0);
 // A measured damage figure takes the meter back, with the damage levels.
 s.run('tracks.items.get(2).condition.damage_percent=45;render();');
 assert.equal(s.run('cards.get(2).damageLabel.textContent'),'Damage');
 assert.equal(s.run('cards.get(2).damageValue.textContent'),'45%');
 assert.equal(s.run('cards.get(2).damage.dataset.level'),'heavy');
 s.run('addToBatch("test");');
 assert.equal(s.element('batch-list').children[0].children[0].children[2].dataset.level,'heavy');
 assert.equal(figure(0).children.length,0);
 s.run('delete tracks.items.get(2).condition.damage_percent;');
 s.run(`stillView=false;liveScanning=true;tracks.items.get(2).lastSeen=4000;`);
 s.advance(4000);s.run('render()');assert.equal(s.run('cards.get(2).damageBar.hidden'),true);
});
test('native crops keep camera pixels and map evidence back to source coordinates',()=>{
 const s=scanner();s.run('const crop=itemCrop({width:3840,height:2160},[.1,.2,.3,.8]);');
 assert.equal(s.run('crop.canvas.width'),876);assert.equal(s.run('crop.canvas.height'),1400);
 assert.equal(s.run('mapCropGeometry({width:100,height:100,barcodes:[{bbox_xyxy:[0,0,100,100]}]},crop,["barcodes"]).barcodes[0].frame_box[0]'),330/3840);
});
test('item cards have separate five-check lists and video outlines contain no text',()=>{
 const s=scanner();s.run(`stillView=true;tracks.update(${JSON.stringify(frame)},0,true);render();`);
 assert.equal(s.run('cards.size'),2);assert.equal(s.run('cards.get(1).rows.length'),5);
 assert.equal(s.element('live-overlay').children.length,2);
 for(const box of s.element('live-overlay').children)assert.equal(box.textContent,'');
});
test('optional detection stages appear only in scan details',()=>{
 const s=scanner();s.run(`latestFrame={diagnostics:{full_frame_imgsz:1280,counts:{full_frame:3,merged:2,displayed:1}}};render();`);
 assert.equal(s.element('detection-stages').hidden,false);
 assert.match(s.element('detection-stages').textContent,/1280px.*full frame: 3.*displayed: 1/);
 s.run('latestFrame=null;render();');assert.equal(s.element('detection-stages').hidden,true);
});
test('guidance stays on its item card and clears after the scan recovers',async()=>{
 const s=scanner();await Promise.resolve();
 s.run(`stillView=true;sourceImage={width:1000,height:1000};tracks.update(${JSON.stringify(frame)},0,true);
 tracks.applyDetail(tracks.snapshot(tracks.items.get(1)),{barcode:{barcodes:[],frame_quality:{reasons:[]}}},0,true);render();`);
 assert.equal(s.run('cards.get(1).guidance.dataset.code'),'barcode_unreadable');
 assert.equal(s.run('cards.get(2).guidance.textContent'),'Checking…');
 s.run(`const t=tracks.items.get(1);t.codes.set('EAN_13: 123',1);t.mark={confidence:.9};render();`);
 assert.equal(s.run('cards.get(1).guidance.hidden'),true);
 assert.equal(s.run('cards.get(2).guidance.hidden'),false);
});
test('camera guidance identifies actionable items and clears when they leave view',async()=>{
 const s=scanner();await Promise.resolve();
 s.run(`stillView=true;sourceImage={width:1000,height:1000};tracks.update(${JSON.stringify(frame)},0,true);
 tracks.applyDetail(tracks.snapshot(tracks.items.get(1)),{barcode:{barcodes:[]}},0,true);render();`);
 const panel=s.element('camera-guidance');
 assert.equal(panel.hidden,false);
 assert.equal(panel.children.length,1);
 assert.equal(panel.children[0].textContent,'#01 · Turn the barcode toward the camera');
 // The camera panel is the only live region, so a hint is announced once.
 assert.equal(s.run("cards.get(1).guidance.getAttribute('role')"),null);
 const row=panel.children[0];s.run('render()');assert.equal(panel.children[0],row);
 s.run('tracks.update({width:1000,height:1000,detections:[]},0,true);render();');
 assert.equal(panel.children[0].textContent,'Place containers fully in view with space between them');
 s.run('sourceImage=null;render();');assert.equal(panel.hidden,true);
});
test('shape result applies to one crop and catalogue reads do not leak to another item',async()=>{
 const s=scanner();await Promise.resolve();s.run(`tracks.update(${JSON.stringify(frame)},0,true);stillView=true;liveSession=4;markAvailable=true;conditionAvailable=true;
 fetch=async url=>({ok:true,json:async()=>url.startsWith('/api/condition')?{model:'public',observations:[{label:'intact',confidence:.92}]}:
 url.startsWith('/api/barcode')?{width:228,height:864,barcodes:[{type:'EAN_13',value:'123',bbox_xyxy:[35,500,120,550]}],product_matches:[{barcode_type:'EAN_13',barcode:'123',name:'Test',container_class:'plastic_bottle',volume_ml:425}]}:{marks:[]}});`);
 await s.run('launchDetail(tracks.items.get(1),{width:1000,height:1000},4,true)');
 assert.equal(s.run('tracks.items.get(1).condition.label'),'intact');assert.equal(s.run('trackProduct(tracks.items.get(1),true).product.volume_ml'),425);
 assert.equal(s.run('tracks.items.get(2).codes.size'),0);assert.equal(s.run('tracks.items.get(2).condition'),null);
});
test('pending detail never queues a second item and does not block detection',async()=>{
 const s=scanner();await Promise.resolve();s.run(`tracks.update(${JSON.stringify(frame)},0,true);liveScanning=true;liveSession=1;
 markAvailable=true;conditionAvailable=true;let calls=0;fetch=()=>{calls++;return new Promise(()=>{})};queueDetail(1);queueDetail(1);`);
 await Promise.resolve();assert.equal(s.run('detectorPending'),false);assert.ok(s.run('detailRequest!==null'));assert.equal(s.run('calls'),3);
});
test('fair worker selects the least recently inspected visible item',()=>{
 const s=scanner();s.run(`tracks.update(${JSON.stringify(frame)},0,true);liveScanning=true;liveSession=1;tracks.items.get(1).detailAt=0;
 let selected;launchDetail=t=>selected=t.id;queueDetail(1);`);assert.equal(s.run('selected'),2);
});
test('a reset during a detail request discards the late response',async()=>{
 const s=scanner();await Promise.resolve();s.run(`tracks.update(${JSON.stringify(frame)},0,true);liveSession=1;
 fetch=async()=>{clearTracks();return {ok:true,json:async()=>({marks:[{confidence:.99}],observations:[{label:'intact'}],barcodes:[{type:'EAN_13',value:'stale'}]})}};`);
 await s.run('launchDetail(tracks.items.get(1),{width:1000,height:1000},1,true)');assert.equal(s.run('tracks.items.size'),0);assert.equal(s.run('cards.size'),0);
});
test('pausing invalidates an in-flight crop and keeps completed evidence',async()=>{
 const s=scanner();await Promise.resolve();s.run(`tracks.update(${JSON.stringify(frame)},0,true);liveSession=1;tracks.items.get(1).condition={label:'crushed'};
 fetch=async()=>{pauseLive();return {ok:true,json:async()=>({observations:[{label:'intact'}]})}};`);
 await s.run('launchDetail(tracks.items.get(1),{width:1000,height:1000},1,true)');assert.equal(s.run('tracks.items.get(1).condition.label'),'crushed');
});

test('live detector frames are bounded in either orientation; still captures preserve native pixels',()=>{
 const s=scanner();assert.equal(s.run('frameCanvas({width:1080,height:1920}).height'),1280);
 assert.equal(s.run('frameCanvas({width:1080,height:1920}).width'),720);
 assert.equal(s.run('frameCanvas({width:3840,height:2160},Infinity).width'),3840);
});

test('a rejected moving-item detail yields its turn to the next item',async()=>{
 const s=scanner();await Promise.resolve();s.run(`tracks.update(${JSON.stringify(frame)},0,true);liveSession=1;
 fetch=async()=>{tracks.items.get(1).box=[.4,.1,.55,.9];return {ok:true,json:async()=>({barcodes:[]})}};`);
 await s.run('launchDetail(tracks.items.get(1),{width:1000,height:1000},1)');
 assert.equal(s.run('tracks.items.get(1).detailAt'),0);assert.equal(s.run('tracks.items.get(2).detailAt'),-Infinity);
});

test('captured still retains condition while a superseded live detail finishes, then assesses fresh shape',async()=>{
 const s=scanner();await Promise.resolve();s.run(`tracks.update({width:1000,height:1000,detections:[${JSON.stringify(frame.detections[0])}]},0,true);
 tracks.items.get(1).condition={label:'intact',confidence:.95};tracks.items.get(1).conditionAt=0;liveSession=1;conditionAvailable=true;markAvailable=false;
 let releaseOld;detailRequest=new Promise(resolve=>releaseOld=resolve);
 fetch=async url=>({ok:true,json:async()=>url.startsWith('/api/detect')?{width:1000,height:1000,inference_ms:1,detections:[${JSON.stringify(frame.detections[0])}]}:
 url.startsWith('/api/condition')?{model:'public',observations:[{label:'crushed',confidence:.9,probabilities:{intact:.1,crushed:.9}}]}:{width:200,height:800,barcodes:[]}});`);
 const capture=s.run('analyseStill({type:"image/jpeg"},{fresh:false})');
 for(let i=0;i<8;i++)await Promise.resolve();
 assert.equal(s.run('tracks.items.get(1).condition.label'),'intact');assert.equal(s.run('stillView'),true);
 s.run('releaseOld()');await capture;assert.equal(s.run('tracks.items.get(1).condition.label'),'crushed');
 s.advance(10000);s.run('render()');assert.equal(s.run('cards.get(1).rows[4].detail.textContent'),'Crushed or flattened. Check by hand');assert.equal(s.run('cards.get(1).damageValue.textContent'),'90%');
});
test('clear during still capture cannot repopulate tracks with a delayed detector response',async()=>{
 const s=scanner();await Promise.resolve();s.run(`fetch=async()=>{clearTracks();return {ok:true,json:async()=>(${JSON.stringify(frame)})}};`);
 await s.run('analyseStill({type:"image/jpeg"})');assert.equal(s.run('tracks.items.size'),0);
});

test('resuming camera clears uploaded-image evidence but retains its own captured-still evidence',()=>{
 const s=scanner();s.run(`tracks.update(${JSON.stringify(frame)},0,true);cameraStream={};sourceKind='image';detectLive=()=>{};startLive();`);
 assert.equal(s.run('tracks.items.size'),0);
 s.run(`tracks.update(${JSON.stringify(frame)},0,true);sourceKind='camera-still';startLive();`);
 assert.equal(s.run('tracks.items.size'),2);
});

test('camera prefers built-in device and requests landscape without stretching source pixels',()=>{
 const s=scanner();s.run(`const devices=[{deviceId:'phone',label:'iPhone Camera'},{deviceId:'laptop',label:'FaceTime HD Camera (Built-in)'}];`);
 assert.equal(s.run('preferredCamera(devices).deviceId'),'laptop');
 assert.equal(s.run("cameraConstraints('laptop').video.deviceId.exact"),'laptop');
 assert.equal(s.run("cameraConstraints('laptop').video.aspectRatio.ideal"),16/9);
 assert.equal(s.run("cameraConstraints('laptop').audio"),false);
});
test('live discovery advances one view per update without blocking full sweeps',async()=>{
 const s=scanner();await Promise.resolve();
 s.run(`liveScanning=true;liveSession=1;let requested=[];queueDetail=()=>{};
 $('camera').videoWidth=1920;$('camera').videoHeight=1080;
 fetch=async url=>{requested.push(url);return {ok:true,json:async()=>({width:1280,height:720,detections:[],inference_ms:20})}};`);
 await s.run('detectLive(1)');s.advance(100);await s.run('detectLive(1)');s.advance(1001);await s.run('detectLive(1)');
 assert.match(s.run('requested[0]'),/search=0/);assert.match(s.run('requested[1]'),/search=1/);assert.match(s.run('requested[2]'),/search=2/);
 assert.doesNotMatch(s.run('requested.join()'),/recover/);
});
test('live crop scheduling uses server regions, favours discovery and resets with tracks',async()=>{
 const s=scanner();await Promise.resolve();
 s.run(`liveScanning=true;liveSession=1;queueDetail=()=>{};
 tracks.update({width:1000,height:1000,detections:[{class_name:'plastic_bottle',confidence:.4,bbox_xyxy:[100,100,300,900]}]},0,true);
 $('camera').videoWidth=1000;$('camera').videoHeight=1000;
 searchRegions=[[.1,.1,.3,.9],[.5,0,1,1]];searchViews=2;
 let requested=[];fetch=async url=>{requested.push(url);return {ok:true,json:async()=>({width:1000,height:1000,
 detections:[{class_name:'plastic_bottle',confidence:.4,bbox_xyxy:[100,100,300,900]}],inference_ms:20})}};`);
 await s.run('detectLive(1)');await s.run('detectLive(1)');await s.run('detectLive(1)');
 assert.match(s.run('requested[0]'),/search=1/);
 assert.match(s.run('requested[1]'),/search=0/);
 assert.match(s.run('requested[2]'),/focus=/);
 // Focus cooldown gives discovery another slot, even while the item stays weak.
 await s.run('detectLive(1)');assert.match(s.run('requested[3]'),/search=/);
 s.run('clearTracks()');assert.equal(s.run('searchedViews.size'),0);assert.equal(s.run('searchRegions.length'),0);
});

test('small tracked items get one native focus hint between periodic recoveries',async()=>{
 const s=scanner();await Promise.resolve();s.advance(200);
 s.run(`liveScanning=true;liveSession=1;liveTurn=2;queueDetail=()=>{};
 tracks.update({width:1000,height:1000,detections:[{class_name:'plastic_bottle',confidence:.4,bbox_xyxy:[100,100,300,900]}]},0,true);
 $('camera').videoWidth=1920;$('camera').videoHeight=1080;
 let requested;fetch=async url=>{requested=url;return {ok:true,json:async()=>({width:1280,height:720,detections:[],inference_ms:20})}};`);
 await s.run('detectLive(1)');assert.match(s.run('requested'),/focus=/);assert.doesNotMatch(s.run('requested'),/recover=/);
});

test('a discovered bottle reuses its successful search context for live tracking',async()=>{
 const s=scanner();await Promise.resolve();s.advance(200);
 s.run(`liveScanning=true;liveSession=1;liveTurn=2;queueDetail=()=>{};
 tracks.update({width:1000,height:1000,detections:[{class_name:'plastic_bottle',confidence:.45,bbox_xyxy:[100,100,300,900],focused_view:true,search_view:19}]},0,true);
 $('camera').videoWidth=1920;$('camera').videoHeight=1080;
 let requested;fetch=async url=>{requested=url;return {ok:true,json:async()=>({width:1920,height:1080,detections:[],inference_ms:20})}};`);
 await s.run('detectLive(1)');assert.match(s.run('requested'),/search=19/);assert.doesNotMatch(s.run('requested'),/focus=/);
});

const webFile=name=>fs.readFileSync(path.join(__dirname,'../src/bcrs_vision/detector_web',name),'utf8');
test('index loads verdict.js before detector.js and states the limitations',()=>{
 const html=webFile('index.html');
 assert.ok(html.indexOf('/verdict.js')>0 && html.indexOf('/verdict.js')<html.indexOf('/detector.js'));
 assert.match(html,/No weight or emptiness check\. Product list is from team photos, not the official BCRS registry\./);
});
test('scan export is schema 3 and never an official refund decision',()=>{
 const js=webFile('detector.js');
 assert.match(js,/schema_version:3/);assert.match(js,/official_refund_decision:false/);
});
test('each card shows a verdict headline, and batch records keep it',()=>{
 const s=scanner();s.run(`stillView=true;tracks.update(${JSON.stringify(frame)},0,true);render();`);
 assert.equal(s.run('cards.get(1).verdict.dataset.verdict'),'try_again');
 assert.match(s.run('cards.get(1).verdict.textContent'),/Not accepted, try again/);
 s.run('addToBatch("test")');
 assert.equal(s.run('[...batch.values()][0].verdict.verdict'),'try_again');
});
