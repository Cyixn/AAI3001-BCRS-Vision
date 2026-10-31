const {test}=require('node:test');
const assert=require('node:assert/strict');
const {trackShapeConfidence,trackDamage,trackChecklist,trackMeter}=require('../src/bcrs_vision/detector_web/container-tracks.js');
const options={conditionClasses:['plastic_bottle','metal_can']};
const item=()=>({type:'metal_can',codes:new Map(),products:new Map(),current:true,conditionAt:100,
  condition:{label:'intact',container_class:'metal_can',confidence:.95,probabilities:{intact:.95,crushed:.05}}});

test('meter always targets crushed shape and never converts confidence into physical damage',()=>{
 const t=item();assert.equal(trackShapeConfidence(t,100,options),5);
 assert.equal(trackDamage(t),null);
 t.condition={...t.condition,label:'crushed',confidence:.95,probabilities:{intact:.05,crushed:.95}};
 assert.equal(trackShapeConfidence(t,100,options),95);assert.equal(trackDamage(t),null);
});
test('uncertain predictions still expose the actual class score',()=>{
 const t=item();t.condition={...t.condition,label:'unclear',confidence:.62,probabilities:{intact:.38,crushed:.62}};
 assert.equal(trackShapeConfidence(t,100,options),62);
 t.score=.8;
 assert.match(trackChecklist(t,100,options)[4].detail,/62%.*uncertain/);
});
test('expired, absent, disabled and wrong-type evidence cannot display a current score',()=>{
 const t=item();assert.equal(trackShapeConfidence(t,3100,options),null);
 assert.equal(trackShapeConfidence(t,3100,{...options,still:true}),5);
 assert.equal(trackShapeConfidence(t,100,{...options,conditionEnabled:false}),null);
 assert.equal(trackShapeConfidence(t,100,{...options,conditionAvailable:false}),null);
 assert.equal(trackShapeConfidence(t,100,{conditionClasses:['plastic_bottle']}),null);
 t.current=false;assert.equal(trackShapeConfidence(t,100,options),null);
 t.current=true;t.type='plastic_bottle';assert.equal(trackShapeConfidence(t,100,options),null);
});
test('missing, non-finite and out-of-range probabilities are unavailable, not zero',()=>{
 const t=item();
 for(const value of [undefined,NaN,Infinity,-.1,1.1,'0.9']){
  t.condition.probabilities.crushed=value;assert.equal(trackShapeConfidence(t,100,options),null);
 }
 t.condition.probabilities.crushed=0;assert.equal(trackShapeConfidence(t,100,options),0);
});
test('the meter shows real damage when measured, otherwise the shape score with its own neutral level',()=>{
 const t=item();t.condition={...t.condition,label:'crushed',probabilities:{intact:.05,crushed:.95}};
 assert.deepEqual(trackMeter(t,100,options),{kind:'shape',percent:95,level:'score'});
 t.condition.damage_percent=45;
 assert.deepEqual(trackMeter(t,100,options),{kind:'damage',percent:45,level:'heavy'});
 assert.equal(trackMeter({...item(),condition:null},100,options),null);
});
test('shape rows keep plain-words verdicts; only uncertain results show the score',()=>{
 const t=item();t.score=.8;
 assert.equal(trackChecklist(t,100,options)[4].detail,'Looks intact');
 t.condition={...t.condition,label:'crushed',probabilities:{intact:.05,crushed:.95}};
 assert.equal(trackChecklist(t,100,options)[4].detail,'Crushed or flattened. Check by hand');
});
