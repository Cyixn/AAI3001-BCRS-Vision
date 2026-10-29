const {test}=require('node:test');
const assert=require('node:assert/strict');
const {ContainerTracks,trackGuidance}=require('../src/bcrs_vision/detector_web/container-tracks.js');
const options={frameSize:[1000,1000],markAvailable:true};
function setup(box=[.1,.1,.3,.9]) {
  const tracks=new ContainerTracks();
  tracks.update({width:1000,height:1000,detections:[{bbox_xyxy:box.map(x=>x*1000),class_name:'plastic_bottle',confidence:.9}]},0,true);
  return {tracks,item:tracks.items.get(1)};
}
function inspect(tracks,item,at,{blur=false,code=false,mark=false}={}) {
  return tracks.applyDetail(tracks.snapshot(item),{barcode:{frame_quality:{reasons:blur?['blurred']:[]},
    barcodes:code?[{type:'EAN_13',value:'123',frame_box:item.box}]:[]},
    mark:{marks:mark?[{confidence:.9,frame_box:item.box}]:[]}},at,true);
}
test('queued and failed requests do not trigger barcode instructions',()=>{
  const {tracks,item}=setup();
  assert.equal(trackGuidance(item,1000,options).code,'checking');
  tracks.applyDetail(tracks.snapshot(item),{error:'timeout'},1100,true);
  assert.equal(trackGuidance(item,2000,options).code,'checking');
  inspect(tracks,item,2100);
  assert.equal(trackGuidance(item,2200,options).code,'checking');
});
test('live hints need completed retries and dwell, then clear on successful reads',()=>{
  const {tracks,item}=setup();inspect(tracks,item,0);inspect(tracks,item,100);
  assert.equal(trackGuidance(item,100,options).code,'checking');
  assert.equal(trackGuidance(item,899,options).code,'checking');
  assert.equal(trackGuidance(item,900,options).code,'barcode_unreadable');
  inspect(tracks,item,1000,{code:true,mark:true});inspect(tracks,item,1100,{code:true,mark:true});
  assert.equal(trackGuidance(item,1100,options),null);
});
test('framing takes priority and small hints use source pixels, including sideways items',()=>{
  const {item}=setup([0,.1,.02,.2]);
  assert.equal(trackGuidance(item,0,{...options,still:true}).code,'clipped');
  item.box=[.1,.1,.2,.13];
  assert.equal(trackGuidance(item,0,{...options,still:true}).code,'too_small');
  assert.equal(trackGuidance(item,0,{...options,still:true,frameSize:[4000,4000]}).code,'checking');
});
test('blur uses per-item quality and resolves to label guidance after focus improves',()=>{
  const {tracks,item}=setup();inspect(tracks,item,0,{blur:true});inspect(tracks,item,100,{blur:true});
  trackGuidance(item,100,options);
  assert.equal(trackGuidance(item,900,options).code,'blurred');
  inspect(tracks,item,1000);assert.equal(trackGuidance(item,1000,options).code,'checking');
  assert.equal(trackGuidance(item,1800,options).code,'barcode_unreadable');
});
test('stills give immediate feedback, mark hints require an attempted mark check',()=>{
  const {tracks,item}=setup();inspect(tracks,item,0);
  assert.equal(trackGuidance(item,0,{...options,still:true}).code,'barcode_unreadable');
  inspect(tracks,item,100,{code:true});
  assert.equal(trackGuidance(item,100,{...options,still:true}).code,'mark_unresolved');
  assert.equal(trackGuidance(item,100,{...options,still:true,markAvailable:false}),null);
  item.guidanceDetail.markAttempts=0;
  assert.equal(trackGuidance(item,100,{...options,still:true}).code,'checking');
});
test('stale, moved, absent and reset tracks cannot keep corrective hints',()=>{
  const {tracks,item}=setup();inspect(tracks,item,0);inspect(tracks,item,100);
  assert.equal(trackGuidance(item,3000,options).code,'checking');
  item.box=[.5,.1,.7,.9];assert.equal(trackGuidance(item,100,options).code,'checking');
  inspect(tracks,item,200);assert.equal(item.guidanceDetail.barcodeAttempts,1);
  item.current=false;assert.equal(trackGuidance(item,200,options),null);
  const snapshot=tracks.snapshot(item);tracks.clear();
  assert.equal(tracks.applyDetail(snapshot,{barcode:{barcodes:[]}},300),false);
});
test('one barcode observation is confirmed before asking the user to rotate it',()=>{
  const {tracks,item}=setup();inspect(tracks,item,0,{code:true});inspect(tracks,item,100);
  assert.equal(trackGuidance(item,1000,options).code,'checking');
});
test('slowly scheduled items retain completed attempts without reusing stale quality',()=>{
  const {tracks,item}=setup();inspect(tracks,item,0);
  assert.equal(trackGuidance(item,3000,options).code,'checking');
  inspect(tracks,item,3100);
  trackGuidance(item,3100,options);
  assert.equal(trackGuidance(item,3900,options).code,'barcode_unreadable');
});
