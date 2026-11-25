const {test}=require('node:test');
const assert=require('node:assert/strict');
const {cameraContradicts,markNextToBarcode,containerVerdict}=require('../src/bcrs_vision/detector_web/verdict.js');

const CODE='EAN_13: 9555';
const product={barcode_type:'EAN_13',barcode:'9555',container_class:'metal_can',volume_ml:325,name:'Test can'};
const BARCODE_BOX=[.40,.50,.46,.53];   // 60 x 30 px in a 1000x1000 frame
const NEAR_MARK=[.47,.50,.50,.53];     // 10 px to the right
const passChecks=[{name:'Container',state:'pass'},{name:'Barcode',state:'pass'},{name:'Volume',state:'pass'},
  {name:'BCRS mark',state:'pass'},{name:'Bottle shape',state:'unavailable'}];
const votes=(n,type,score)=>Array.from({length:n},()=>({type,score}));
function track({listed=true,reads=2,typeVotes=votes(9,'metal_can',.9),mark={confidence:.9,frame_box:NEAR_MARK,seenAt:1000},
  barcodeBox=BARCODE_BOX,barcodeAt=1000,type='metal_can'}={}) {
  const t={type,typeVotes,mark,codes:new Map(),products:new Map(),codeBoxes:new Map()};
  if (reads) {
    t.codes.set(CODE,reads);
    if (listed) t.products.set(CODE,product);
    t.codeBoxes.set(CODE,{box:barcodeBox,at:barcodeAt});
  }
  return t;
}
const opts=(o={})=>({still:false,markAvailable:true,frameSize:[1000,1000],checks:passChecks,damage:null,...o});

test('accepts listed code with mark next to barcode',()=>{
  const v=containerVerdict(track(),opts());
  assert.equal(v.verdict,'accepted');assert.equal(v.listedType,'metal_can');assert.equal(v.cameraType,'metal_can');
});
test('unlisted barcode with the mark next to it is accepted, whatever the camera type',()=>{
  const v=containerVerdict(track({listed:false,type:'plastic_bottle',typeVotes:votes(9,'plastic_bottle',.95)}),opts());
  assert.equal(v.verdict,'accepted');assert.equal(v.listedType,null);
});
test('unlisted barcode without the mark is try_again',()=>{
  const v=containerVerdict(track({listed:false,mark:null}),opts());
  assert.equal(v.verdict,'try_again');assert.match(v.reason,/BCRS mark not seen/);
});
test('no barcode read is try_again',()=>{
  const v=containerVerdict(track({reads:0}),opts());
  assert.equal(v.verdict,'try_again');assert.match(v.reason,/barcode not read/);
});
test('a code read once live is not yet confirmed',()=>{
  assert.equal(containerVerdict(track({reads:1}),opts()).verdict,'try_again');
});
test('rejects when 6 of 9 votes are the other type at mean >= 0.8',()=>{
  const t=track({typeVotes:[...votes(6,'plastic_bottle',.85),...votes(3,'metal_can',.6)]});
  const v=containerVerdict(t,opts());
  assert.equal(v.verdict,'rejected');assert.match(v.reason,/camera sees/);
});
test('rejection does not need a mark',()=>{
  const t=track({mark:null,typeVotes:votes(9,'plastic_bottle',.9)});
  assert.equal(containerVerdict(t,opts()).verdict,'rejected');
});
test('does not reject at 5 of 9, and stays eligible to accept while the camera agrees',()=>{
  const t=track({typeVotes:[...votes(5,'plastic_bottle',.6),...votes(4,'metal_can',.95)]});
  assert.equal(containerVerdict(t,opts()).verdict,'accepted');
});
test('5 of 9 other-type votes that sway the camera type give try_again, not accept or reject',()=>{
  const t=track({type:'plastic_bottle',typeVotes:[...votes(5,'plastic_bottle',.95),...votes(4,'metal_can',.6)]});
  const v=containerVerdict(t,opts());
  assert.equal(v.verdict,'try_again');assert.match(v.reason,/camera is unsure of the type/);
});
test('a live track with fewer than 6 type votes is not accepted yet',()=>{
  const v=containerVerdict(track({typeVotes:votes(3,'metal_can',.9)}),opts());
  assert.equal(v.verdict,'try_again');assert.match(v.reason,/still checking the type/);
  const swapped=track({type:'plastic_bottle',typeVotes:votes(3,'plastic_bottle',.95)});
  assert.notEqual(containerVerdict(swapped,opts()).verdict,'accepted');
});
test('a live track moved to still mode keeps its live rejection',()=>{
  const t=track({type:'plastic_bottle',typeVotes:[...votes(7,'plastic_bottle',.85),{type:'metal_can',score:.9}]});
  assert.equal(containerVerdict(t,opts({still:true})).verdict,'rejected');
});
test('does not reject at 6 votes with mean 0.75',()=>{
  const t=track({typeVotes:[...votes(6,'plastic_bottle',.75),...votes(3,'metal_can',.6)]});
  assert.notEqual(containerVerdict(t,opts()).verdict,'rejected');
});
test('other-type votes below 0.5 do not count toward rejection',()=>{
  const t={typeVotes:[...votes(5,'plastic_bottle',.95),...votes(4,'plastic_bottle',.4)]};
  assert.equal(cameraContradicts(t,'metal_can',{still:false}),false);
});
test('single photo rejects at other-type score 0.8',()=>{
  const v=containerVerdict(track({reads:1,typeVotes:[{type:'plastic_bottle',score:.8}]}),opts({still:true}));
  assert.equal(v.verdict,'rejected');
});
test('single photo does not reject at 0.79, and does not accept either',()=>{
  const v=containerVerdict(track({reads:1,type:'plastic_bottle',typeVotes:[{type:'plastic_bottle',score:.79}]}),opts({still:true}));
  assert.equal(v.verdict,'try_again');
});
test('single photo accepts when its one vote agrees with the listed type',()=>{
  const v=containerVerdict(track({reads:1,typeVotes:[{type:'metal_can',score:.6}]}),opts({still:true}));
  assert.equal(v.verdict,'accepted');
});
test('mark far from barcode is try_again',()=>{
  // 31 px gap, barcode short side 30 px.
  const t=track({mark:{confidence:.9,frame_box:[.491,.50,.52,.53],seenAt:1000}});
  const v=containerVerdict(t,opts());
  assert.equal(v.verdict,'try_again');assert.match(v.reason,/BCRS mark not seen next to the barcode/);
});
test('mark within one short side passes',()=>{
  const t=track({mark:{confidence:.9,frame_box:[.489,.50,.52,.53],seenAt:1000}});  // 29 px gap
  assert.equal(containerVerdict(t,opts()).verdict,'accepted');
});
test('distance uses frame pixels, not normalised units, on a wide frame',()=>{
  // Barcode .40-.46 x .50-.53 in 1920x1080: 115.2 x 32.4 px, short side 32.4 px.
  // Mark .02 to the right: 38.4 px gap > 32.4 px, though .02 < the normalised short side .03.
  const code={box:BARCODE_BOX,at:0},mark={confidence:.9,frame_box:[.48,.50,.50,.53],seenAt:0};
  assert.equal(markNextToBarcode(mark,code,[1920,1080]),false);
  assert.equal(markNextToBarcode(mark,code,[1000,1000]),true);
  // Vertical: .02 below in 1920x1080 is 21.6 px, within 32.4 px.
  assert.equal(markNextToBarcode({...mark,frame_box:[.40,.55,.46,.58]},code,[1920,1080]),true);
});
test('mark overlapping the barcode counts as next to it',()=>{
  assert.equal(markNextToBarcode({confidence:.9,frame_box:[.44,.51,.48,.55],seenAt:0},{box:BARCODE_BOX,at:0},[1000,1000]),true);
});
test('mark on another item\'s barcode does not count',()=>{
  const t=track({mark:{confidence:.95,frame_box:[.85,.20,.90,.25],seenAt:1000}});
  assert.equal(containerVerdict(t,opts()).verdict,'try_again');
});
test('mark seen 1600 ms apart from barcode is try_again',()=>{
  const t=track({mark:{confidence:.9,frame_box:NEAR_MARK,seenAt:1000},barcodeAt:2600});
  assert.equal(containerVerdict(t,opts()).verdict,'try_again');
});
test('mark seen 1400 ms apart from barcode passes',()=>{
  const t=track({mark:{confidence:.9,frame_box:NEAR_MARK,seenAt:1000},barcodeAt:2400});
  assert.equal(containerVerdict(t,opts()).verdict,'accepted');
});
test('mark below 0.75 does not count',()=>{
  const t=track({mark:{confidence:.74,frame_box:NEAR_MARK,seenAt:1000}});
  assert.equal(containerVerdict(t,opts()).verdict,'try_again');
});
test('mark check off is try_again with reason "mark check is off"',()=>{
  const v=containerVerdict(track(),opts({markAvailable:false}));
  assert.equal(v.verdict,'try_again');assert.equal(v.reason,'mark check is off');
});
test('volume fail is try_again',()=>{
  const checks=passChecks.map(c=>c.name==='Volume'?{...c,state:'fail',detail:'5000 ml, Big (outside 150 ml to 3 L)'}:c);
  const v=containerVerdict(track(),opts({checks}));
  assert.equal(v.verdict,'try_again');assert.match(v.reason,/Volume/);
});
test('crushed shape alone does not block when barcode and mark are read',()=>{
  const checks=passChecks.map(c=>c.name==='Bottle shape'?{...c,state:'warn',detail:'Crushed'}:c);
  assert.equal(containerVerdict(track(),opts({checks})).verdict,'accepted');
});
test('heavy damage alone does not block when barcode and mark are read',()=>{
  assert.equal(containerVerdict(track(),opts({damage:{percent:60,level:'heavy'}})).verdict,'accepted');
});
test('two different confirmed codes are try_again',()=>{
  const t=track();t.codes.set('EAN_13: 7777',2);
  assert.equal(containerVerdict(t,opts()).verdict,'try_again');
});

test('two containers: barcode on one, mark on the other, neither is accepted',()=>{
  const {ContainerTracks}=require('../src/bcrs_vision/detector_web/container-tracks.js');
  const ts=new ContainerTracks();
  const boxes=[[.1,.1,.3,.9],[.6,.1,.8,.9]];
  ts.update({width:1000,height:1000,detections:boxes.map(b=>({bbox_xyxy:b.map(v=>v*1000),class_name:'metal_can',confidence:.9}))},0,true);
  const [a,b]=[ts.items.get(1),ts.items.get(2)];
  const code=[.15,.5,.25,.55];
  ts.applyDetail(ts.snapshot(a),{barcode:{barcodes:[{type:'EAN_13',value:'9555',frame_box:code}],
    product_matches:[{barcode_type:'EAN_13',barcode:'9555',container_class:'metal_can',volume_ml:325,name:'Test can'}]}},10,true);
  ts.applyDetail(ts.snapshot(b),{mark:{marks:[{confidence:.95,frame_box:[.65,.5,.7,.55]}]}},10,true);
  for (const t of [a,b]) assert.equal(containerVerdict(t,opts({still:true})).verdict,'try_again');
  assert.match(containerVerdict(a,opts({still:true})).reason,/mark not seen/);
});
