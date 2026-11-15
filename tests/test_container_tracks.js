const {test}=require('node:test');
const assert=require('node:assert/strict');
const {ContainerTracks,trackProduct,trackChecklist}=require('../src/bcrs_vision/detector_web/container-tracks.js');
const frame=(positions,classes=[])=>({width:1000,height:1000,detections:positions.map((box,i)=>({bbox_xyxy:box.map(v=>v*1000),class_name:classes[i]||'plastic_bottle',confidence:.8}))});
const positions=Array.from({length:5},(_,i)=>[.02+i*.19,.2,.17+i*.19,.8]);
const decoded=(value,box)=>({barcode:{barcodes:[{type:'EAN_13',value,frame_box:box}],product_matches:[{barcode_type:'EAN_13',barcode:value,container_class:'plastic_bottle',volume_ml:425,name:'Test catalogue'}]}});
const {nextDiscoveryView,sameContainerBox}=require('../src/bcrs_vision/detector_web/container-tracks.js');

test('a blurry can crop keeps a recent score on the same view without refreshing its age',()=>{
 const ts=new ContainerTracks();
 const update=now=>{ts.update(frame([positions[0]],['metal_can']),now);return ts.items.get(1);};
 update(0);const t=update(100);
 const apply=(now,observation)=>{
  update(now);
  assert.equal(ts.applyDetail(ts.snapshot(t),{condition:{observations:[{container_class:'metal_can',...observation}]}},now),true);
 };
 apply(200,{label:'crushed',probabilities:{crushed:.91}});
 apply(2500,{label:'unclear',reason:'Blurry'});
 assert.equal(t.condition.label,'crushed');
 assert.equal(t.conditionAt,200);
 apply(3200,{label:'unclear',reason:'Blurry'});
 assert.equal(t.condition.label,'unclear');
 assert.equal(t.conditionAt,3200);
 apply(3400,{label:'crushed',probabilities:{crushed:.91}});
 apply(3600,{label:'unclear',probabilities:{crushed:.52}});
 assert.equal(t.condition.probabilities.crushed,.52);
});

test('discovery prioritises uncovered crops without starving covered or rotated views',()=>{
 const regions=[[0,0,.5,1],[.5,0,1,1],[.5,0,1,1]],visited=new Set();
 const items=[{current:true,box:[0,0,.5,1]}];
 assert.deepEqual(Array.from({length:3},()=>nextDiscoveryView(regions,items,visited)),[1,2,0]);
 assert.equal(nextDiscoveryView(regions,items,visited),1);
 assert.equal(nextDiscoveryView(regions,[{...items[0],current:false}],new Set()),0);
});
test('browser merging preserves overlapping neighbours and crossing outlines',()=>{
 const boxes=[[.1,.1,.3,.7],[.16,.1,.36,.7]];
 assert.equal(sameContainerBox(...boxes),false);
 const ts=new ContainerTracks();ts.update(frame(boxes),0,true);assert.equal(ts.visible(0,true).length,2);
 assert.equal(sameContainerBox(boxes[0],[.09,.3,.31,.45]),false);
 assert.equal(sameContainerBox(boxes[0],[.105,.105,.305,.705]),true);
});
test('a more confident end fragment cannot replace the credible whole outline',()=>{
 const ts=new ContainerTracks();const result=frame([[.1,.2,.9,.4],[.5,.205,.9,.395]]);
 result.detections[0].confidence=.63;result.detections[1].confidence=.67;
 ts.update(result,0,true);assert.equal(ts.visible(0,true).length,1);
 assert.deepEqual(ts.visible(0,true)[0].box,[.1,.2,.9,.4]);
});
test('browser shape comparisons use source pixels rather than stretched normalised axes',()=>{
 const a=[.1,.2,.5,.6],b=[.3,.21,.5,.59];
 assert.equal(sameContainerBox(a,b,2),true);
 const ts=new ContainerTracks();ts.update({width:2000,height:1000,detections:[
  {bbox_xyxy:[200,200,1000,600],class_name:'plastic_bottle',confidence:.7},
  {bbox_xyxy:[600,210,1000,590],class_name:'plastic_bottle',confidence:.8}]},0,true);
 assert.equal(ts.visible(0,true).length,1);assert.deepEqual(ts.items.get(1).box,a);
});
test('five objects keep independent IDs and evidence when detection order reverses',()=>{
 const ts=new ContainerTracks();ts.update(frame(positions),0);ts.update(frame([...positions].reverse()),100);
 assert.equal(ts.visible(100).length,5);assert.equal(new Set(ts.visible(100).map(t=>t.colour)).size,5);
 for(const t of ts.visible(100)){ts.applyDetail(ts.snapshot(t),decoded(String(t.id),t.box),100);ts.applyDetail(ts.snapshot(t),decoded(String(t.id),t.box),200);}
 ts.update(frame(positions.map(b=>b.map((v,i)=>v+(i%2?0:.005)))),300);
 for(const t of ts.visible(300))assert.equal(trackProduct(t).code,`EAN_13: ${t.id}`);
});
test('a neighbouring barcode cannot set barcode or product evidence',()=>{
 const ts=new ContainerTracks();ts.update(frame(positions.slice(0,2)),0,true);const t=ts.items.get(1);
 ts.applyDetail(ts.snapshot(t),{...decoded('neighbour',positions[1]),mark:{marks:[{confidence:.99,frame_box:positions[1]}]}},20,true);
 assert.equal(t.codes.size,0);assert.equal(t.products.size,0);assert.equal(t.mark,null);
});
test('missing object disappears after 3 seconds without donating its results',()=>{
 const ts=new ContainerTracks();ts.update(frame(positions.slice(0,2)),0,true);const t=ts.items.get(1);
 ts.applyDetail(ts.snapshot(t),decoded('old',t.box),0,true);
 ts.update(frame([positions[1]]),1000);assert.equal(ts.visible(1000).find(t=>t.id===1).current,false);
 ts.update(frame([positions[1]]),3101);assert.equal(ts.items.has(1),false);
 ts.update(frame(positions.slice(0,2)),3200,true);assert.equal(ts.items.get(3).codes.size,0);
});
test('reset, removal, replacement and stale detail versions invalidate delayed evidence',()=>{
 const ts=new ContainerTracks();ts.update(frame([positions[0]]),0,true);const t=ts.items.get(1),snapshot=ts.snapshot(t);
 ts.snapshot(t);assert.equal(ts.applyDetail(snapshot,decoded('stale',t.box),100),false);
 const moved=ts.snapshot(t);ts.update(frame([[.5,.2,.65,.8]]),200,true);
 assert.equal(ts.applyDetail(moved,decoded('moved',t.box),1000),false);
 const reset=ts.snapshot(t);ts.clear();assert.equal(ts.applyDetail(reset,decoded('reset',t.box),1100),false);
});
test('barcode repeat and volume lookup remain distinct from locating bars',()=>{
 const ts=new ContainerTracks();ts.update(frame([positions[0]]),0,true);const t=ts.items.get(1);
 ts.applyDetail(ts.snapshot(t),{barcode:{barcode_regions:[{frame_box:[.05,.6,.1,.7]}]}},10);
 assert.equal(trackChecklist(t,10)[1].state,'working');assert.equal(trackChecklist(t,10)[2].state,'waiting');
 ts.applyDetail(ts.snapshot(t),decoded('real',t.box),20);assert.equal(trackProduct(t).code,null);
 ts.applyDetail(ts.snapshot(t),decoded('real',t.box),30);assert.equal(trackChecklist(t,30)[2].state,'pass');
});
test('still condition survives elapsed time; live condition expires and missing items are not current',()=>{
 const ts=new ContainerTracks();ts.update(frame([positions[0]]),0,true);const t=ts.items.get(1);
 ts.applyDetail(ts.snapshot(t),{condition:{model:'public',observations:[{label:'intact',confidence:.9}]}},10,true);
 assert.equal(trackChecklist(t,5000,{still:true})[4].state,'pass');assert.equal(trackChecklist(t,5000)[4].state,'waiting');
 ts.update(frame([]),5000,true);assert.equal(ts.visible(5000,true)[0].current,false);
});
test('weak and one-frame proposals cannot become tracked containers',()=>{
 const ts=new ContainerTracks();ts.update({width:100,height:100,detections:[{bbox_xyxy:[10,10,90,90],confidence:.19,class_name:'plastic_bottle'}]},0);
 assert.equal(ts.items.size,0);ts.update(frame([positions[0]]),100);assert.equal(ts.visible(100).length,0);
});

test('overlapping item boxes cannot both claim the same barcode region',()=>{
 const ts=new ContainerTracks();ts.update(frame([[.1,.1,.5,.9],[.35,.1,.75,.9]]),0,true);
 const region=[.39,.65,.44,.72],a=ts.items.get(1),b=ts.items.get(2);
 ts.applyDetail(ts.snapshot(a),decoded('shared',region),10,true);ts.applyDetail(ts.snapshot(b),decoded('shared',region),10,true);
 assert.equal(a.codes.size+b.codes.size,1);
 const ambiguous={barcode:{barcodes:[{type:'EAN_13',value:'unlocalized'}]}};
 ts.applyDetail(ts.snapshot(a),ambiguous,20,true);assert.equal(a.codes.has('EAN_13: unlocalized'),false);
});

test('one full bottle and its offset top-half proposal produce one card',()=>{
 const ts=new ContainerTracks();
 const f=frame([[.63,.157,.804,.728],[.605,.132,.799,.478]]);
 f.detections[0].confidence=.75;f.detections[1].confidence=.68;
 ts.update(f,0,true);assert.equal(ts.visible(0,true).length,1);
 assert.deepEqual(ts.items.get(1).box,f.detections[0].bbox_xyxy.map(v=>v/1000));
});
test('obsolete partial track is removed when a complete bottle view replaces it',()=>{
 const ts=new ContainerTracks();ts.update(frame([[.605,.132,.799,.478]]),0,true);
 // Simulate an old duplicate before this fix; ensure its evidence is discarded.
 const stale=ts.items.get(1);ts.update(frame([[.63,.157,.804,.728]]),50,true);
 assert.equal(ts.visible(50,true).length,1);assert.equal(ts.items.get(1),stale);
 ts.items.set(9,{...stale,id:9,box:[.605,.132,.799,.478],codes:new Map([['stale',1]])});
 ts.update(frame([[.63,.157,.804,.728]]),100,true);
 assert.equal(ts.items.has(9),false);assert.equal(ts.items.get(1).codes.size,0);
});

test('brief missed fast frames hold the last measured outline for at most 500 ms',()=>{
 const ts=new ContainerTracks();ts.update(frame([positions[0]]),0,true);
 ts.update(frame([]),100);assert.equal(ts.visible(100)[0].current,true);
 assert.equal(ts.visible(501)[0].current,false);assert.equal(ts.items.get(1).hits,1);
});
test('slow hosted replies keep a held item in view between replies, within half the expiry',()=>{
 const ts=new ContainerTracks();
 for(let now=0;now<=4000;now+=800)ts.update(frame([positions[0]]),now);
 assert.equal(ts.currentMs,1200);
 assert.equal(ts.visible(4900)[0].current,true);assert.equal(ts.visible(5300)[0].current,false);
 for(let now=5000;now<=20000;now+=2500)ts.update(frame([positions[0]]),now);
 assert.equal(ts.currentMs,1500);
});

test('barcode-only refresh keeps the recent mark geometry but movement and expiry remove it',()=>{
 const ts=new ContainerTracks();ts.update(frame([positions[0]]),0,true);const t=ts.items.get(1);
 const mark={mark:{marks:[{confidence:.61,frame_box:[.05,.65,.1,.7]}]}};
 ts.applyDetail(ts.snapshot(t),mark,10,true);
 ts.applyDetail(ts.snapshot(t),decoded('code',[.05,.4,.1,.5]),100,true);
 assert.equal(t.overlays.filter(r=>r.kind==='mark').length,1);
 assert.equal(trackChecklist(t,100,{still:true})[3].state,'working');
 ts.applyDetail(ts.snapshot(t),decoded('code',[.05,.4,.1,.5]),1700,true);
 assert.equal(t.overlays.filter(r=>r.kind==='mark').length,0);
 ts.applyDetail(ts.snapshot(t),mark,1800,true);
 t.box=[.5,.2,.65,.8];ts.applyDetail(ts.snapshot(t),{},1900,true);
 assert.equal(t.overlays.filter(r=>r.kind==='mark').length,0);
});

test('codeBoxes keeps the latest box per decoded code',()=>{
 const ts=new ContainerTracks();ts.update(frame([positions[0]]),0,true);const t=ts.items.get(1);
 ts.applyDetail(ts.snapshot(t),decoded('111',[.1,.5,.15,.55]),100,true);
 ts.applyDetail(ts.snapshot(t),decoded('111',[.12,.5,.17,.55]),200,true);
 assert.deepEqual(t.codeBoxes.get('EAN_13: 111'),{box:[.12,.5,.17,.55],at:200});
 ts.applyDetail(ts.snapshot(t),{barcode:{barcodes:[{type:'EAN_13',value:'222'}]}},300,true);
 assert.equal(t.codeBoxes.has('EAN_13: 222'),false);
});
test('can shape is assessed only when its model is loaded and evidence matches its type',()=>{
 const ts=new ContainerTracks();ts.update(frame([positions[0]],['metal_can']),0,true);
 const t=ts.items.get(1),options={still:true,conditionClasses:['plastic_bottle','metal_can']};
 assert.equal(trackChecklist(t,0,options)[4].state,'waiting');
 ts.applyDetail(ts.snapshot(t),{condition:{model:'can',observations:[{label:'intact',container_class:'metal_can',confidence:.9,probabilities:{intact:.9,crushed:.1}}]}},100,true);
 assert.equal(trackChecklist(t,100,options)[4].detail,'Looks intact');
 assert.equal(trackChecklist(t,3101,{...options,still:false})[4].state,'waiting');
 t.type='plastic_bottle';assert.equal(trackChecklist(t,100,options)[4].state,'waiting');
});

// Leave the frame, expire, come back somewhere else: confirm a barcode in two live reads.
const confirmRead=(ts,t,value,at)=>{ts.applyDetail(ts.snapshot(t),decoded(value,t.box),at);ts.applyDetail(ts.snapshot(t),decoded(value,t.box),at+10);};
const leaveAndReturn=(ts,value,away)=>{
 ts.update(frame([positions[0]]),0);ts.update(frame([positions[0]]),50);const old=ts.items.get(1);
 confirmRead(ts,old,value,60);old.batchKey='b1';
 ts.update(frame([]),100+away);ts.expire(100+away);
 ts.update(frame([positions[4]]),200+away);ts.update(frame([positions[4]]),250+away);
 return [old,[...ts.items.values()][0]];
};
test('a container that returns with the same confirmed barcode gets its old ID, colour and batch record back',()=>{
 const ts=new ContainerTracks(),[old,back]=leaveAndReturn(ts,'same',5000);
 assert.notEqual(back.id,old.id);
 confirmRead(ts,back,'same',5300);
 assert.equal(back.id,1);assert.equal(back.colour,old.colour);assert.equal(back.batchKey,'b1');
 assert.deepEqual([...ts.items.keys()],[1]);assert.equal(back.codes.get('EAN_13: same'),4);
});
test('a returning container with a different barcode stays a new item',()=>{
 const ts=new ContainerTracks(),[old,back]=leaveAndReturn(ts,'first',5000);
 confirmRead(ts,back,'second',5300);
 assert.notEqual(back.id,old.id);assert.equal(back.batchKey,undefined);
});
test('an expired item is forgotten after 30 seconds and on reset',()=>{
 const late=new ContainerTracks(),[,back]=leaveAndReturn(late,'same',31000);
 late.expire(31300);confirmRead(late,back,'same',31300);assert.notEqual(back.id,1);
 const reset=new ContainerTracks(),[,again]=leaveAndReturn(reset,'same',5000);
 reset.clear();reset.update(frame([positions[4]]),5300);reset.update(frame([positions[4]]),5350);
 const fresh=[...reset.items.values()][0];confirmRead(reset,fresh,'same',5400);assert.notEqual(fresh.id,1);
});
test('an identical product already in view does not take over an item that left',()=>{
 const ts=new ContainerTracks();
 ts.update(frame([positions[0],positions[4]]),0);ts.update(frame([positions[0],positions[4]]),50);
 const [left,stayed]=[ts.items.get(1),ts.items.get(2)];
 confirmRead(ts,left,'twin',60);
 ts.update(frame([positions[4]]),1000);ts.update(frame([positions[4]]),3500);ts.expire(3500);
 assert.equal(ts.items.has(1),false);
 confirmRead(ts,stayed,'twin',3600);assert.equal(stayed.id,2);
});

const {nextRecoveryItem}=require('../src/bcrs_vision/detector_web/container-tracks.js');
test('recovery picks the most recently missing item, then the least recently focused small or rotated one',()=>{
 const item=(id,extra)=>({id,current:false,score:.9,detection:{},lastSeen:0,...extra});
 const longGone=item(1,{lastSeen:100}),justGone=item(2,{lastSeen:2900});
 const small=item(3,{current:true,score:.5,lastSeen:3000,focusAt:500}),rotated=item(4,{current:true,detection:{focused_view:true},lastSeen:3000,focusAt:200});
 const confident=item(5,{current:true,lastSeen:3000});
 assert.equal(nextRecoveryItem([longGone,justGone,small,rotated,confident],3000).id,2);
 assert.equal(nextRecoveryItem([small,rotated,confident],3000).id,4);
 assert.equal(nextRecoveryItem([{...justGone,focusAt:2800},confident],3000),undefined);
});
test('live discovery-view boxes below 0.7 neither start nor confirm a track',()=>{
 const live=(confidence,search_view)=>({width:1000,height:1000,detections:[{bbox_xyxy:[200,200,400,800],
  class_name:'plastic_bottle',confidence,...(search_view==null?{}:{search_view})}]});
 const weak=new ContainerTracks();weak.update(live(.6,3),0);weak.update(live(.6,4),100);
 assert.equal(weak.visible(100).length,0);
 const strong=new ContainerTracks();strong.update(live(.75,3),0);strong.update(live(.75,4),100);
 assert.equal(strong.visible(100).length,1);
 const full=new ContainerTracks();full.update(live(.4),0);full.update(live(.4),100);
 assert.equal(full.visible(100).length,1);
 const still=new ContainerTracks();still.update(live(.6,3),0,true);
 assert.equal(still.visible(0,true).length,1);
});
