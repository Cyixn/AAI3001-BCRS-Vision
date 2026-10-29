const {test}=require('node:test');
const assert=require('node:assert/strict');
const {trackDamage,itemState}=require('../src/bcrs_vision/detector_web/container-tracks.js');

test('damage reads damage_percent or a 0-1 damage fraction, and nothing else',()=>{
  assert.equal(trackDamage({condition:null}),null);
  assert.equal(trackDamage({condition:{label:'crushed',confidence:.9}}),null);
  assert.deepEqual(trackDamage({condition:{damage_percent:6}}),{percent:6,level:'low'});
  assert.deepEqual(trackDamage({condition:{damage:.24}}),{percent:24,level:'some'});
  assert.deepEqual(trackDamage({condition:{damage_percent:40}}),{percent:40,level:'heavy'});
  assert.deepEqual(trackDamage({condition:{damage_percent:140}}),{percent:100,level:'heavy'});
  assert.deepEqual(trackDamage({condition:{damage_percent:-3}}),{percent:0,level:'low'});
});

test('item state: failed checks or heavy damage need a look; unavailable checks are ignored',()=>{
  const checks=states=>states.map(state=>({state}));
  assert.equal(itemState(checks(['pass','pass','unavailable']),null),'pass');
  assert.equal(itemState(checks(['pass','warn']),null),'problem');
  assert.equal(itemState(checks(['pass','pass']),{percent:55,level:'heavy'}),'problem');
  assert.equal(itemState(checks(['pass','pass']),{percent:20,level:'some'}),'pass');
  assert.equal(itemState(checks(['pass','working']),null),'working');
  assert.equal(itemState(checks(['pass','waiting']),null),'waiting');
});

test('a can with no loaded can model is unavailable rather than pending',()=>{
  const {ContainerTracks,trackChecklist}=require('../src/bcrs_vision/detector_web/container-tracks.js');
  const tracks=new ContainerTracks();
  const frame={width:1000,height:1000,detections:[{bbox_xyxy:[100,100,300,900],class_name:'metal_can',confidence:.9}]};
  tracks.update(frame,0,true);
  const can=[...tracks.items.values()][0];
  const shape=trackChecklist(can,0,{still:true}).find(check=>check.name==='Can shape');
  assert.equal(shape.state,'unavailable');
  assert.equal(shape.detail,'Shape model not loaded for this type');
});
