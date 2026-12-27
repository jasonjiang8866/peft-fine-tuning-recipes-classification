const $=id=>document.getElementById(id),sc=data.scenarios,cc=data.changed;
const f=(v,k=3)=>(v>0?"+":v<0?"−":"")+Math.abs(v).toFixed(k),net=n=>f(n,0),pct=n=>(n*100).toFixed(3);
const titles={official:"官方原标",drop_high12:"排除 12 条高置信疑点",first_read_high12:"12 条疑点按首选",drop_questions15:"排除 15 条标注疑点",first_read_questions15:"15 条疑点按首选",drop_persistent32:"排除 32 条全错",first_read_persistent32:"32 条全错按首选",single_switch:"32 条单选分歧按首选",single_drop:"排除 32 条单选分歧",all_first:"258 条全部按首选",second_to_first:"55 条原标为备选，改首选",business_angle:"24 条科技转商业",dual_first:"43 条双解按首选",dual_business:"43 条双解全按商业",dual_tech:"43 条双解全按科技"};
let metric="accuracy",scope="main";
function cellRow(id,values){
 const tr=document.createElement("tr");for(const v of values){const td=document.createElement("td");td.textContent=v;tr.append(td)}$(id).append(tr);
}
const notes={
 main:"P1 的 32 条在两个优化器的所有种子上都错。排除它们后，净正确次数仍为 +75。P2 只替换单选有分歧的 32 条，净值变为 +55。包含有两种读法的样本后，点估计可能变号。",
 p1:"全错 32 条中，首读会改变 26 条。12 条高置信疑点的首选标签不改变净正确次数，却会改变各类的误报与漏报分布，因此两个 F1 差值仍可能变化。",
 p2:"单选分歧是预先指定的主检查。24 条和 43 条属于事后分组。不同角度的合理分类可改变点估计方向，区间仍跨零。请同时查看下方对称口径。",
 all:"每行从原始 1,024 条独立开始。各行存在重叠，不可累加。95% 区间针对单个情景的优化器差值，不能用区间相减评估情景之间的差别。"
};
function paint(){
 const names=Object.keys(titles);
 const subset=scope==="main"?["official","drop_persistent32","first_read_persistent32","single_switch","all_first","business_angle","dual_business","dual_tech"]:scope==="p1"?names.slice(0,7):scope==="p2"?[names[0],...names.slice(7)]:names;
 $("forest").innerHTML='<div class="forestrow head"><div class="desc">情景</div><div class="n">保留</div><div class="axis"><span>−1.2</span><span>0</span><span>+1.2</span></div><div class="numbers">均值与 95% 区间</div></div>';
 $("scores").replaceChildren();
 for(const key of subset){
  const r=sc[key],v=r.metrics[metric],d=v.delta_pp,[low,high]=v.paired_95_pp;
  const pos=x=>50+x/2.4*100;
  const row=document.createElement("div");row.className="forestrow";
  const part=key==="official"?"原":names.indexOf(key)<7?"P1":"P2";
  row.innerHTML='<div class="desc"><span class="badge">'+part+'</span>'+titles[key]+'</div><div class="n">'+r.n+'</div><div class="track '+(d>=0?'plus':'minus')+'"><i style="left:'+pos(low)+'%;width:'+(pos(high)-pos(low))+'%"></i><b style="left:'+pos(d)+'%"></b></div><div class="numbers '+(d>=0?'plus':'minus')+'"><b>'+f(d)+'</b><span>['+f(low)+', '+f(high)+']</span></div>';
  $("forest").append(row);
  cellRow("scores",[titles[key],r.n,r.changed_ids?.length||0,pct(v.adamw),pct(v.muon),r.corrections+" / "+r.regressions,[v.wins,v.ties,v.losses].join(" / ")]);
 }
 $("note").textContent=notes[scope];
}
for(const id of ["metric","scope"]) $(id).onclick=e=>{
 if(e.target.tagName!=="BUTTON")return;
 for(const b of $(id).children)b.setAttribute("aria-pressed",String(b===e.target));
 if(id==="metric")metric=e.target.dataset.m;else scope=e.target.dataset.s;paint();
};
paint();
for(const [name,r] of Object.entries(sc)){
 if(!r.accuracy_shift) continue;
 const v=r.accuracy_shift;
 cellRow("shifts",[titles[name],f(v.shift_pp),"["+v.paired_95_pp.map(x=>f(x)).join(", ")+"]"]);
}
for(const k of ["World","Sports","Business","Sci/Tech"]){
 const r=cc.by_original[k],box=document.createElement("div");
 box.innerHTML='<div class="pairline"><span>'+k+' · '+r.n+' 条</span><span>'+r.corrections+' / '+r.regressions+'</span><b class="'+(r.net<0?'minus':'plus')+'">'+net(r.net)+'</b></div><div class="bar" style="width:'+((r.corrections+r.regressions)*100/313)+'%"><i style="flex:'+r.corrections+'"></i><b style="flex:'+r.regressions+'"></b></div>';
 $("classbars").append(box);
}
for(const [k,label] of Object.entries({single_same:"单选一致",single_different:"单选不同",two_first:"双选，原标为首选",two_second:"双选，原标为备选",two_neither:"双选，原标均不符"})){
 const r=cc.by_reading[k];cellRow("groups",[label,r.n,net(r.net),net(r.net_if_first)]);
}
for(const key of ["official","dual_first","dual_business","dual_tech"]){
 const r=sc[key];cellRow("dual",[titles[key],r.changed_ids?.length||0,net(r.corrections-r.regressions),...["accuracy","macro_f1","weighted_f1"].map(k=>f(r.metrics[k].delta_pp))]);
}
function bound(){
 const k=$("rule").value;
 $("budget").max=({single_only:32,first_only:94,reading:151,any:258})[k];
 const budget=+$("budget").value,curve=cc.curves[k],[a,b]=curve[budget],first=curve.findIndex(r=>r[0]<0);
 $("budgetN").textContent=budget;$("limit").textContent=net(a)+" ～ "+net(b);
 $("pp").textContent="净正确次数对应 "+f(a*100/17408)+" 至 "+f(b*100/17408)+" 个百分点";
 $("boundnote").textContent=first<0?"在这 32 条内，即使只挑最不利于 Muon 的首选改标，净差也至少还有 +22。所有允许组合的净值介于 +22 和 +108。":"按此规则，最少需要有针对性地改动 "+first+" 条，净差才可能为负。最多改动 "+(first-1)+" 条时，净差下界为 "+net(curve[first-1][0])+"。";
}
$("budget").oninput=bound;$("rule").onchange=bound;bound();
for(const [k,name] of Object.entries({mask_all:"遮蔽来源 · 全体",mask_eligible:"遮蔽来源 · 命中标记",remove_title:"遮蔽后再移除标题"})){
 const v=data.cue[k];
 cellRow("cues",[name,v.n,v.flips,v.fixes,v.losses,v.flips-v.fixes-v.losses,pct(v.before.accuracy)+" → "+pct(v.after.accuracy),f(100*(v.after.macro_f1-v.before.macro_f1)),f(100*(v.after.weighted_f1-v.before.weighted_f1))]);
}
const all=[...cc.rows,...data.missed].sort((a,b)=>Math.abs(b.swing)-Math.abs(a.swing)||a.row_id-b.row_id);
function cases(){
 const k=$("cohort").value,cls=$("cls").value,q=$("filter").value.trim().toLowerCase();
 const filtered=all.filter(r=>{
  if(cls&&r.original!==cls)return false;
  if(q&&!(String(r.row_id)+" "+r.topic).toLowerCase().includes(q))return false;
  if(k==="all")return true;
  if(k==="miss")return r.missed;if(k==="changed")return !r.missed;
  return sc[({focus:"business_angle",dual:"dual_first",single:"single_switch"})[k]].selected_ids.includes(r.row_id);
 });
 $("rows").replaceChildren();$("cases").scrollTop=0;
 $("rowcount").textContent=filtered.length+" 条 · 原净值 "+net(filtered.reduce((a,r)=>a+r.net,0))+"　首选净值 "+net(filtered.reduce((a,r)=>a+r.net_if_first,0));
 for(const r of filtered)cellRow("rows",[r.row_id,r.topic,r.original,r.first_read,r.alternate||"—",r.corrections,r.regressions,net(r.net),net(r.net_if_first)]);
 if(!filtered.length)cellRow("rows",["无匹配","请调整样本组或关键词"]);
}
$("cohort").onchange=$("cls").onchange=$("filter").oninput=cases;
$("clear").onclick=()=>{$("cls").value=$("filter").value="";$("cohort").value="all";cases()};cases();
