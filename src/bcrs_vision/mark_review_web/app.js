const $ = id => document.getElementById(id);
let records = [], selected = null, boxes = [], drawing = null;
const statusText = status => ({pending:"To review",positive:"Mark boxed",negative:"No mark visible",skip:"Skipped"}[status] || status);
const needsReview = row => row.review_status === "assistant_first_pass" || row.status === "pending";
function renderQueue(){
  const filter = $("filter").value, shown = records.filter(r => filter === "all" || (filter === "pending" ? needsReview(r) : r.status === filter));
  $("queue").replaceChildren();
  for(const row of shown){
    const button=document.createElement("button");button.type="button";button.className=row.image_id===selected?.image_id?"active":"";
    const title=document.createElement("strong"),detail=document.createElement("small");title.textContent=row.filename;detail.textContent=`${row.split_group_id||row.physical_container_id} · ${needsReview(row)?"Draft":"Confirmed"} · ${statusText(row.status)}`;
    button.append(title,detail);button.addEventListener("click",()=>select(row.image_id));$("queue").append(button);
  }
  if(!shown.length)$("queue").textContent=filter==="pending"?"All photos confirmed. Annotation complete.":"No photos in this view.";
  const pending=records.filter(needsReview).length;
  $("progress").textContent=`${records.length-pending}/${records.length} confirmed · ${pending} to review · ${new Set(records.map(r=>r.split_group_id||r.physical_container_id)).size} split groups`;
}
function rectElement(box,index,draft=false){
  const [x1,y1,x2,y2]=box,node=document.createElement("div");node.className=draft?"box draft":"box";
  node.dataset.number=draft?"":String(index+1);
  Object.assign(node.style,{left:`${100*x1/selected.width}%`,top:`${100*y1/selected.height}%`,width:`${100*(x2-x1)/selected.width}%`,height:`${100*(y2-y1)/selected.height}%`});
  return node;
}
function renderBoxes(preview=null){
  $("overlay").replaceChildren(...boxes.map((box,index)=>rectElement(box,index)));
  if(preview)$("overlay").append(rectElement(preview,0,true));
  $("box-count").textContent=`${boxes.length} mark box${boxes.length===1?"":"es"}`;
}
function select(id){
  selected=records.find(r=>r.image_id===id);if(!selected)return;
  drawing=null;boxes=selected.boxes_xyxy.map(box=>box.slice());
  $("group").textContent=`${(selected.physical_container_ids||[selected.physical_container_id]).join(" + ")} · split ${selected.split_group_id||selected.physical_container_id} · ${selected.image_id}`;
  $("filename").textContent=selected.filename;$("status").textContent=`${needsReview(selected)?"Draft":"Confirmed"} · ${statusText(selected.status)}`;
  $("photo").src=`/images/${encodeURIComponent(id)}`;
  $("notes").value=selected.review_status==="assistant_first_pass"?"":selected.notes||"";
  $("message").textContent="";renderQueue();renderBoxes();
}
function coordinate(event){
  const rect=$("photo").getBoundingClientRect();
  return [Math.max(0,Math.min(selected.width,(event.clientX-rect.left)*selected.width/rect.width)),
          Math.max(0,Math.min(selected.height,(event.clientY-rect.top)*selected.height/rect.height))];
}
function sortedBox(a,b){return [Math.min(a[0],b[0]),Math.min(a[1],b[1]),Math.max(a[0],b[0]),Math.max(a[1],b[1])].map(x=>Math.round(x*10)/10);}
function finish(end){
  const box=sortedBox(drawing.start,end);drawing=null;
  if(box[2]-box[0]<8||box[3]-box[1]<8){$("message").textContent="Box too small; draw around the whole mark.";renderBoxes();return;}
  boxes.push(box);renderBoxes();$("message").textContent="Mark box added. Draw another if needed, then save.";
}
$("frame").addEventListener("pointerdown",event=>{
  if(!selected||!$("photo").complete)return;
  event.preventDefault();
  if(drawing?.waiting){finish(coordinate(event));return;}
  drawing={start:coordinate(event),clientX:event.clientX,clientY:event.clientY,dragged:false,waiting:false};
  $("frame").setPointerCapture(event.pointerId);renderBoxes(sortedBox(drawing.start,drawing.start));
});
$("frame").addEventListener("pointermove",event=>{
  if(!drawing)return;
  if(!drawing.waiting&&Math.hypot(event.clientX-drawing.clientX,event.clientY-drawing.clientY)>5)drawing.dragged=true;
  renderBoxes(sortedBox(drawing.start,coordinate(event)));
});
$("frame").addEventListener("pointerup",event=>{
  if(!drawing||drawing.waiting)return;
  if(drawing.dragged)finish(coordinate(event));
  else{drawing.waiting=true;$("message").textContent="First corner set. Click the opposite corner, or press Esc to cancel.";}
});
$("frame").addEventListener("pointercancel",()=>{drawing=null;renderBoxes();});
document.addEventListener("keydown",event=>{if(event.key==="Escape"&&drawing){drawing=null;renderBoxes();$("message").textContent="Drawing cancelled.";}});
$("undo").addEventListener("click",()=>{drawing=null;boxes.pop();renderBoxes();});
$("clear").addEventListener("click",()=>{drawing=null;boxes=[];renderBoxes();});
async function save(status){
  if(!selected)return;
  const buttons=[$("save-positive"),$("save-negative"),$("skip")];buttons.forEach(b=>b.disabled=true);
  $("message").textContent="Saving…";
  try{
    const response=await fetch("/api/review",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({image_id:selected.image_id,status,boxes_xyxy:status==="positive"?boxes:[],notes:$("notes").value})});
    if(!response.ok){const body=await response.text();throw Error(body.match(/<p>Message: ([^<]+)/)?.[1]||`HTTP ${response.status}`);}
    const updated=await response.json(),index=records.findIndex(r=>r.image_id===updated.image_id);records[index]=updated;
    const next=records.slice(index+1).find(needsReview)||records.find(needsReview);
    select(next?.image_id||updated.image_id);
    if(!next)$("message").textContent="All photos confirmed. Annotation complete. Use All photos to revisit a saved image.";
  }catch(error){$("message").textContent=`Could not save: ${error.message}`;}
  finally{buttons.forEach(b=>b.disabled=false);}
}
$("save-positive").addEventListener("click",()=>save("positive"));
$("save-negative").addEventListener("click",()=>save("negative"));
$("skip").addEventListener("click",()=>save("skip"));
$("filter").addEventListener("change",renderQueue);
fetch("/api/records").then(r=>{if(!r.ok)throw Error(`HTTP ${r.status}`);return r.json();}).then(data=>{
  records=data.records;
  const complete=!records.some(needsReview);
  if(complete)$("filter").value="all";
  renderQueue();select(records.find(needsReview)?.image_id||records[0]?.image_id);
  if(complete)$("message").textContent="All photos confirmed. Annotation complete. Use All photos to revisit a saved image.";
}).catch(error=>{$("progress").textContent=`Could not load: ${error.message}`;});
