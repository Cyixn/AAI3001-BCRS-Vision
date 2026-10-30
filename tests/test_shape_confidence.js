const {test}=require('node:test');
const assert=require('node:assert/strict');
const {trackShapeConfidence,trackDamage,trackChecklist}=require('../src/bcrs_vision/detector_web/container-tracks.js');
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
