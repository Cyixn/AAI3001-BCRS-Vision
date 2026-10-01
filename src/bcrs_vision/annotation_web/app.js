const $ = id => document.getElementById(id);
const names = {plastic_bottle:"Plastic bottle",metal_can:"Metal can"};
const attributeOptions = {
  deposit_mark_visibility:["visible","not_detected","unclear"],
  barcode_visibility:["clear","degraded","not_detected","unclear"],
  label_condition:["intact","damaged","missing","not_visible","unclear"],
  deformation:["intact","light","severe","unclear"],
  liquid_evidence:["none_visible","visible","cannot_determine"],
  occlusion:["none","partial","heavy"],
  truncated:["true","false"]
};
let records = [], selected = null, box = null, drawing = null;
const pretty = value => String(value).replaceAll("_"," ");
function statusText(record){return {pending:"To check",checked:"Checked",skip:"Skipped",pilot_reviewed:"Already in pilot"}[record.status] || record.status;}
function renderQueue(){
  const filter = $("filter").value, queue = $("queue"); queue.replaceChildren();
  const shown = records.filter(record => filter === "all" || record.status === filter);
  for(const record of shown){
    const button=document.createElement("button"); button.type="button";button.className=record.image_id===selected?.image_id?"active":"";
    const left=document.createElement("span"), title=document.createElement("strong"), detail=document.createElement("small");
    title.textContent=record.filename;detail.textContent=record.group;left.append(title,detail);
    const pill=document.createElement("span");pill.className=`pill ${record.status}`;pill.textContent=statusText(record);
    button.append(left,pill);button.addEventListener("click",()=>select(record.image_id));queue.append(button);
  }
  const done=records.filter(r=>r.status==="checked"||r.status==="skip").length;
  const todo=records.filter(r=>r.status==="pending").length;
  $("progress").textContent=`${done} checked or skipped · ${todo} to check · ${records.filter(r=>r.status==="pilot_reviewed").length} in pilot`;
  if(!shown.length)queue.textContent="No photos in this view.";
}
function renderBox(){
  const node=$("box");node.hidden=!box;if(!box||!selected)return;
  const [x1,y1,x2,y2]=box,w=selected.width,h=selected.height;
  Object.assign(node.style,{left:`${100*x1/w}%`,top:`${100*y1/h}%`,width:`${100*(x2-x1)/w}%`,height:`${100*(y2-y1)/h}%`});
}
function select(id){
  selected=records.find(r=>r.image_id===id);if(!selected)return;
  drawing=null;$("draw-box").hidden=true;
  box=selected.bbox_xyxy?.slice()||null;renderQueue();
  $("group-name").textContent=`${selected.group.toUpperCase()} · ${selected.image_id}`;
  $("filename").textContent=selected.filename;$("status").textContent=statusText(selected);
  $("photo").src=`/images/${encodeURIComponent(id)}`;$("photo").onload=renderBox;
  renderBox();$("class-name").value=selected.class_name||"";$("notes").value=selected.notes||"";
  for(const [key] of Object.entries(attributeOptions))$("attr-"+key).value=selected.attributes?.[key]===undefined?"":String(selected.attributes[key]);
  $("editor").hidden=selected.status==="pilot_reviewed";
  $("hint").textContent=selected.status==="pilot_reviewed"
    ?`Already reviewed in the frozen pilot as ${selected.container_id}. Shown only as a reference; it will not be added twice.`
    : selected.box_origin==="model_suggestion"?"Green box is only a suggestion. Redraw it by dragging, or click two opposite corners."
      :"Draw around the visible container: drag, or click two opposite corners. Then choose its type and save.";
  $("save-message").textContent="";
}
function coordinate(event){
  const rect=$("photo").getBoundingClientRect();
  return [Math.max(0,Math.min(selected.width,(event.clientX-rect.left)*selected.width/rect.width)),
          Math.max(0,Math.min(selected.height,(event.clientY-rect.top)*selected.height/rect.height))];
}
function drawPreview(end){
  const [x1,y1]=drawing.start,[x2,y2]=end,n=$("draw-box");
  n.hidden=false;Object.assign(n.style,{left:`${100*Math.min(x1,x2)/selected.width}%`,top:`${100*Math.min(y1,y2)/selected.height}%`,width:`${100*Math.abs(x2-x1)/selected.width}%`,height:`${100*Math.abs(y2-y1)/selected.height}%`});
}
function finishBox(end){
  const [x1,y1]=drawing.start,[x2,y2]=end;
  drawing=null;$("draw-box").hidden=true;
  if(Math.abs(x2-x1)<8||Math.abs(y2-y1)<8){
    $("hint").textContent="That box is too small. Try again using two opposite corners of the container.";
    return;
  }
  box=[Math.min(x1,x2),Math.min(y1,y2),Math.max(x1,x2),Math.max(y1,y2)].map(v=>Math.round(v*10)/10);
  renderBox();$("hint").textContent="New green box drawn. Check the container type, then save.";
}
const frame=$("image-frame");
frame.addEventListener("pointerdown",event=>{
  if(!selected||selected.status==="pilot_reviewed"||!$("photo").complete)return;
  event.preventDefault();
  if(drawing?.waiting){finishBox(coordinate(event));return;}
  drawing={start:coordinate(event),clientX:event.clientX,clientY:event.clientY,dragged:false,waiting:false};
  frame.setPointerCapture(event.pointerId);drawPreview(drawing.start);
});
frame.addEventListener("pointermove",event=>{
  if(!drawing)return;
  if(!drawing.waiting&&Math.hypot(event.clientX-drawing.clientX,event.clientY-drawing.clientY)>5)drawing.dragged=true;
  drawPreview(coordinate(event));
});
frame.addEventListener("pointerup",event=>{
  if(!drawing||drawing.waiting)return;
  if(drawing.dragged)finishBox(coordinate(event));
  else{drawing.waiting=true;drawPreview(drawing.start);$("hint").textContent="First corner set. Click the opposite corner to finish the box, or press Esc to cancel.";}
});
frame.addEventListener("pointercancel",()=>{drawing=null;$("draw-box").hidden=true;});
document.addEventListener("keydown",event=>{if(event.key==="Escape"&&drawing){drawing=null;$("draw-box").hidden=true;$("hint").textContent="Drawing cancelled. Drag or click two corners to try again.";}});
$("clear-box").addEventListener("click",()=>{drawing=null;$("draw-box").hidden=true;box=null;renderBox();});
async function save(status){
  if(!selected||selected.status==="pilot_reviewed")return;
  const attrs={};for(const key of Object.keys(attributeOptions)){const value=$("attr-"+key).value;if(value)attrs[key]=key==="truncated"?value==="true":value;}
  const payload={image_id:selected.image_id,status,class_name:$("class-name").value,bbox_xyxy:box,attributes:attrs,notes:$("notes").value};
  $("save").disabled=$("skip").disabled=true;$("save-message").textContent="Saving…";
  try{
    const response=await fetch("/api/annotation",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
    if(!response.ok){const message=await response.text();throw Error(message.match(/<p>Message: ([^<]+)/)?.[1]||`HTTP ${response.status}`);}
    const updated=await response.json(),index=records.findIndex(r=>r.image_id===updated.image_id);records[index]=updated;
    const next=records.slice(index+1).find(r=>r.status==="pending")||records.find(r=>r.status==="pending");
    if(next)select(next.image_id);else{select(updated.image_id);$("save-message").textContent="Saved. No more pending photos in this batch.";}
  }catch(error){$("save-message").textContent=`Could not save: ${error.message}`;}
  finally{$("save").disabled=$("skip").disabled=false;}
}
$("save").addEventListener("click",()=>save("checked"));$("skip").addEventListener("click",()=>save("skip"));
$("filter").addEventListener("change",renderQueue);
for(const [key,values] of Object.entries(attributeOptions)){
  const label=document.createElement("label"),select=document.createElement("select");select.id="attr-"+key;label.textContent=pretty(key);
  const blank=document.createElement("option");blank.value="";blank.textContent="Not assessed";select.append(blank);
  for(const value of values){const option=document.createElement("option");option.value=value;option.textContent=pretty(value);select.append(option);}
  label.append(select);$("attribute-fields").append(label);
}
fetch("/api/records").then(response=>{if(!response.ok)throw Error(`HTTP ${response.status}`);return response.json();}).then(data=>{
  records=data.records;renderQueue();const first=records.find(r=>r.status==="pending")||records[0];if(first)select(first.image_id);
}).catch(error=>{$("progress").textContent=`Could not load: ${error.message}`;});
