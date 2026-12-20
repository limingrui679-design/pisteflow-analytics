"use strict";
const $=id=>document.getElementById(id);
const controls=[...document.querySelectorAll('select')];
const overview=JSON.parse($('source').textContent);
const count=x=>x.toLocaleString('en-US');
const sign=(x,d=2)=> (x>0?'+':x<0?'−':'')+Math.abs(x).toFixed(d);
const put=(id,t)=>{$(id).textContent=t};
function paint(metric,unit,conclusion,heading,subtitle,values,places,center,caption,extra) {
  put('number',metric);put('unit',unit);put('conclusion',conclusion);
  put('heading',heading);put('subtitle',subtitle);put('note',caption);put('extra',extra);
  const scale=Math.max(0.000001,...values.map(v=>Math.abs(v[1])))*1.05;
  $('plot').classList.toggle('splitbar',center);
  $('plot').replaceChildren(...values.map(([name,x,light])=>{
    const bar=document.createElement('div');
    bar.className='item';
    const track=document.createElement('span');
    track.className='track';
    track.setAttribute('aria-hidden','true');
    const ink=document.createElement('span');
    ink.className='fill'+(light?' ghost':'')+(x<0?' negative':'');
    ink.style.width=(Math.abs(x)/scale*(center?50:100))+'%';
    ink.style.left=(center?50+Math.min(0,x)/scale*50:0)+'%';
    track.append(ink);
    const label=document.createElement('span'), value=document.createElement('b');
    label.textContent=name;
    value.textContent=center?sign(x,places):x.toFixed(places);
    bar.append(label,track,value);
    return bar;
  }));
}
function update() {
  const keys=Object.fromEntries(controls.map(node=>[node.id,node.value]));
  const state=new URLSearchParams(keys).toString();
  const link=document.body.dataset.address+'?'+state;
  $('share').href=link;
  try{history.replaceState(null,'','?'+state)}catch{}
  put('status','');
  const [fields,rows]=draw(keys);
  const body=$('comparison');
  body.replaceChildren(...[fields,...rows].map((parts,i)=>{
    const line=document.createElement('tr');
    for(const [j,word] of parts.entries()){
      const cell=document.createElement(!i||!j?'th':'td');
      if(!i||!j)cell.scope=!i?'col':'row';
      cell.textContent=word;
      line.append(cell);
    }
    return line;
  }));
  $('save').onclick=()=>{
    const rec=[fields,...rows].map(r=>[...Object.keys(keys).map(k=>r===fields?k:keys[k]),...r]);
    const csv=rec.map(r=>r.map(x=>'"'+String(x).replaceAll('"','""')+'"').join(',')).join('\r\n')+'\r\n';
    const a=document.createElement('a');
    a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
    a.download=document.body.dataset.report+'.csv';
    a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
    put('status','CSV prepared.');
  };
}
function restore(){
  const query=new URLSearchParams(location.search);
  for(const node of controls) {
    const key=query.get(node.id);
    node.value=key && [...node.options].some(o=>o.value===key)?key:node.dataset.initial;
  }
  update();
}
$('reset').onclick=()=>{for(const node of controls)node.value=node.dataset.initial;update()};
$('copy').onclick=async()=>{
  try {await navigator.clipboard.writeText($('share').href);put('status','Link copied.')}
  catch {put('status','Share the Public view link.');$('share').focus()}
};
for(const node of controls){node.dataset.initial=node.value;node.addEventListener('change',update)}
window.addEventListener('popstate',restore);
restore();

function draw({panel,lag,missing}){
  const scenario=overview.scenarios.find(t=>t.lag===+lag&&t.missing===missing);
  const r=scenario.views[panel];
  const [w,t,l]=r.host_wtl;
  const varied=r.drop_host?'Omit one country from the score and the per-bout gain ranges from '+sign(r.drop_host[0],6)+' to '+sign(r.drop_host[1],6)+'.':'';
  const marks=[['Per bout',r.gain],['Per event',r.equal_event],['Per country',r.equal_country]];
  const change=r.gain===0?'The forecasts agree on this panel.':(r.gain>0?'Adding points reduces':'Adding points raises')+' log loss on average per bout.';
  paint(sign(r.gain,6),'log loss saved · positive favors points',change+' '+count(r.bouts)+' bouts across '+r.events+' events in '+r.hosts+' countries.',
    'Whose results count most?','Calibrated Elo loss minus blended loss',marks,6,true,
    w+' countries favor points and '+l+' favor Elo. '+(t?t+' tied. ':'')+varied,
    (r.correct_flips+r.wrong_flips?('The favorite changed in '+count(r.correct_flips+r.wrong_flips)+' bouts. The change corrected '+r.correct_flips+' calls and introduced '+r.wrong_flips+' errors.'): 'No outright favorites changed.')+' Ties are excluded.');
  put('context',Object.entries(scenario.policies).filter(([d])=>!['men','women'].includes(panel)||panel===d).map(([d,p])=> (d==='men'?'Men':'Women')+' used a '+Math.round(100*p.weight)+'% points weight from '+count(p.eligible)+' eligible calibration bouts in the '+(p.trained_on==='women'?'women’s':'men’s')+' division.').join(' '));
  return [['Measure','Value','Unit'],[
    ['Raw Elo',r.raw,'log loss'],['Calibrated Elo',r.base,'log loss'],['Add points',r.points,'log loss'],
    ['Elo Brier',r.brier_base,'score'],['Blended Brier',r.brier_points,'score'],
    ...marks.map(([a,x])=>[a,x,'gain']),['Bouts',r.bouts,'bouts'],['Tournaments',r.events,'events'],['Hosts',r.hosts,'countries'],
    ['Corrected favorites',r.correct_flips,'bouts'],['New errors',r.wrong_flips,'bouts']
  ]];
}
