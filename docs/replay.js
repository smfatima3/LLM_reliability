"use strict";
const el = id => document.getElementById(id);
const chart = el("chart"), threshold = el("threshold"), selector = el("scenario");
const names = ["Llama-3-8B", "Mistral-7B", "GPT-4-style MoE", "Llama-3-8B", "GPT-2"];
let trace, cursor, scaleX;
const fmt = x => x.toLocaleString("en-US");
const svg = (tag, attrs, text) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
};
function draw() {
  const limit = Number(threshold.value);
  const {points, injection, failure} = trace;
  const last = failure || points.at(-1)[0];
  const crossings = points.filter((p, i) => p[1] > limit && (!i || points[i-1][1] <= limit));
  const early = injection ? crossings.filter(p => p[0] < injection).length : 0;
  const hit = crossings.find(p => failure && p[0] >= injection && p[0] < failure);
  const result = failure ? (hit ? fmt(failure-hit[0]) + " steps of warning" : "No advance warning")
                         : (crossings.length ? "False alarm" : "No alarm");
  el("outcome").textContent = result;
  el("value").textContent = limit.toFixed(2);
  const which = selector.selectedIndex;
  el("kind").textContent = (which < 3 ? "Synthetic" : "Archived simulation") + "  /  " + names[which];
  let note;
  if (failure) {
    note = injection === failure ? "Injection and failure coincide at step " + fmt(failure) + "."
      : "Injection " + fmt(injection) + " · " + (hit ? "Warning " + fmt(hit[0]) + " · " : "") +
        "Failure " + fmt(failure) + ".";
    note += " " + early + " pre-fault " + (early === 1 ? "alert" : "alerts") + " excluded.";
  } else {
    note = "This control completed " + fmt(last) + " steps without a fault. " +
      crossings.length + " " + (crossings.length === 1 ? "crossing" : "crossings") + " recorded.";
  }
  el("explain").textContent = note;
  const w = chart.clientWidth, h = chart.clientHeight, left = 31, right = w-9, bottom=h-30, top=30;
  scaleX = step => left + step / last * (right-left);
  const sy = score => bottom-score/1.32*(bottom-top);
  const root = svg("svg",{viewBox:"0 0 "+w+" "+h,role:"img","aria-label":result+". "+note});
  const add = (tag,attrs,text) => root.append(svg(tag,attrs,text));
  const label = (x,y,text,color="#aec5bc",align="start") => add("text",{
    x,y,fill:color,"font-size":11,"font-family":"Consolas, monospace","text-anchor":align},text);
  const line = (x1,y1,x2,y2,stroke,dash="") => add("line",{x1,y1,x2,y2,stroke,"stroke-dasharray":dash});
  const lime="#ddf79f", orange="#ffab85";
  const defs=svg("defs",{}), grad=svg("linearGradient",{id:"fade",x1:"0",y1:"0",x2:"0",y2:"1"});
  grad.append(svg("stop",{offset:"0%","stop-color":lime,"stop-opacity":.25}),
              svg("stop",{offset:"100%","stop-color":lime,"stop-opacity":.01}));
  defs.append(grad);root.append(defs);
  if (injection && injection < last) {
    add("rect",{x:scaleX(injection),y:top,width:right-scaleX(injection),height:bottom-top,fill:orange,opacity:.08});
  }
  for (let value of [0,.4,.8,1.2]) {
    line(left,sy(value),right,sy(value),"#37574f");
    label(left-7,sy(value)+4,value.toFixed(1),"#abc0b8","end");
  }
  for (let f of [0, .25, .5, .75, 1]) {
    const t = Math.round(f*last);
    label(scaleX(t),h-10,fmt(t),"#b7cdc2",f===0?"start":f===1?"end":"middle");
  }
  const path = points.map(p => scaleX(p[0])+","+sy(p[1])).join(" ");
  add("polygon",{points:scaleX(points[0][0])+","+bottom+" "+path+" "+scaleX(points.at(-1)[0])+","+bottom,fill:"url(#fade)"});
  line(left,sy(limit),right,sy(limit),"#f1e5c4","5 5");
  add("polyline",{points:path,stroke:lime,fill:"none","stroke-width":2.6,"stroke-linejoin":"round"});
  if (failure) {
    line(right,top,right,bottom,orange,"4 3");
    label(right,18,"Failure",orange,"end");
    if (injection < last && (last-injection)/last > .08) {
      line(scaleX(injection),top,scaleX(injection),bottom,"#f6d0a4","3 4");
      label(Math.min(scaleX(injection),right-54),18,"Fault ↓","#f6d0a4","end");
    }
  }
  line(left,14,left+15,14,lime);
  label(left+20,18,"R(t)",lime);
  if (w>315) {
    line(left+64,14,left+81,14,"#f1e5c4","4 3");
    label(left+86,18,"Limit","#f1e5c4");
  }
  for (const p of crossings) {
    add("circle",{cx:scaleX(p[0]),cy:sy(p[1]),r:4.5,fill:p===hit?lime:orange,stroke:"#112f2a","stroke-width":2});
  }
  if (cursor === undefined) cursor = hit ? points.indexOf(hit) : points.length-1;
  const sample = points[cursor], x=scaleX(sample[0]), y=sy(sample[1]);
  line(x,top,x,bottom,"#c5ded0","1 4");
  add("circle",{cx:x,cy:y,r:7.5,fill:"none",stroke:"#fff","stroke-width":1.4});
  chart.replaceChildren(root);
  const v = i => sample[i].toFixed(2);
  el("readout").textContent = "Step "+fmt(sample[0])+"  ·  R "+v(1)+"  ·  λ̃ "+v(3)+"  ·  σ̃² "+v(4)+"  ·  ΔL̃ "+v(5);
}
function reset(){
  trace=traces[selector.selectedIndex];
  threshold.value=trace.threshold;
  cursor=undefined;
  draw();
}
el("reset").onclick=reset;
selector.onchange=reset;
threshold.oninput=()=>{cursor=undefined;draw()};
chart.onpointermove=e=>{
  const x=e.clientX-chart.getBoundingClientRect().left;
  const dist=p=>Math.abs(scaleX(p[0])-x);
  cursor=trace.points.reduce((best,p,i)=>dist(p)<dist(trace.points[best])?i:best,0);
  draw();
};
chart.onkeydown=e=>{
  if(!["ArrowLeft","ArrowRight"].includes(e.key))return;
  e.preventDefault();
  cursor=Math.max(0,Math.min(trace.points.length-1,cursor+(e.key==="ArrowLeft"?-1:1)));
  draw();
};
el("save").onclick=()=>{
  const csv="step,r_metric,validation_loss,lambda_norm,sigma_sq_norm,delta_l_norm\n"+
    trace.points.map(p=>p.join(",")).join("\n")+"\n";
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv"}));
  a.download=trace.id+".csv";a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
reset();
new ResizeObserver(()=>draw()).observe(chart);

// Chrome may navigate to local .bib files instead of downloading them.
if (location.protocol === "file:") {
  document.querySelector('a[href="citation.bib"]').onclick = event => {
    event.preventDefault();
    const link = document.createElement("a");
    link.download = "citation.bib";
    link.href = URL.createObjectURL(new Blob([el("bib").textContent], {type:"application/x-bibtex"}));
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
}
