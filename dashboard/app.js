'use strict';
const $=id=>document.getElementById(id);
const tabs=['Training','Benchmarks','Checkpoints','Settings'];
const icons=['M3 17l6-7 4 3 8-9m-5 0h5v5','M4 20v-7m7 7V4m7 16V9','M4 4h16v16H4z','M3 6h18M3 17h18M8 3v6m8 5v6'];
const tasks={survive_5min:'Survive 5 minutes',gather_8_logs:'Gather 8 logs',break_16_stone:'Mine 16 stone',kill_1_hostile:'Kill 1 hostile',survive_combat_1min:'Survive combat for 1 minute'};
const fields={trainingWorld:'Training world label',evaluationWorld:'Evaluation world label',trainPort:'Training bridge port',evalPort:'Evaluation bridge port',episodes:'Evaluation episodes per task'};
let state, page='Training', lastFrame, formKey, busy=false;
const fmt=n=>Number(n).toLocaleString();
function duration(s){return Math.floor(s/60)+'m '+Math.floor(s%60)+'s';}
function cell(row,value){const c=row.insertCell();c.textContent=value;return c;}
tabs.forEach((name,i)=>{
  const a=document.createElement('a');a.href='#'+name.toLowerCase();
  a.innerHTML='<svg aria-hidden="true" viewBox="0 0 24 24"><path d="'+icons[i]+'"/></svg>';
  a.append(name);document.querySelector('nav').append(a);
});
for(const [key,text] of Object.entries(fields)){
  const label=document.createElement('label'), input=document.createElement('input');
  input.name=key; input.required=true;
  if(['trainPort','evalPort','episodes'].includes(key)){input.type='number';input.min=1;input.max=key==='episodes'?100:65535;}
  else input.maxLength=64;
  label.append(text,input);$('fields').append(label);
}
function route(){
  page=tabs.find(t=>'#'+t.toLowerCase()===location.hash)||'Training';
  document.title='Harvy · '+page;$('title').textContent=page;
  document.querySelectorAll('nav a').forEach(a=>a.setAttribute('aria-current',a.textContent===page?'page':'false'));
  for(const [id,show] of Object.entries({training:page==='Training',bench:['Training','Benchmarks'].includes(page),checkpoints:page==='Checkpoints',settings:page==='Settings',trainLog:page==='Training',evalLog:page==='Benchmarks'})) $(id).hidden=!show;
  if(state) render();
}
function chart(){
  const canvas=$('chart'), r=canvas.getBoundingClientRect();if(!r.width||!state)return;
  const scale=window.devicePixelRatio||1;canvas.width=r.width*scale;canvas.height=r.height*scale;
  const c=canvas.getContext('2d');c.scale(scale,scale);
  const data=state.trend, left=49,right=r.width-14,top=17,bottom=r.height-46;
  const ys=data.map(p=>p[1]),low=Math.floor(Math.min(...ys,0)),high=Math.max(low+1,Math.ceil(Math.max(...ys,1)));
  const hi=Math.max(1,state.live.step||0,...data.map(p=>p[0])),lo=Math.min(data[0]?.[0]||0,hi-1);
  const X=s=>left+(s-lo)/(hi-lo)*(right-left),Y=s=>bottom-(s-low)/(high-low)*(bottom-top);
  c.font='12px system-ui';c.fillStyle='#bfc0bf';c.strokeStyle='#393b3c';c.lineWidth=1;
  for(let i=0;i<5;i++){const y=top+i*(bottom-top)/4,x=left+i*(right-left)/4;
    c.beginPath();c.moveTo(left,y);c.lineTo(right,y);c.moveTo(x,top);c.lineTo(x,bottom);c.stroke();
    c.textAlign='right';c.fillText(Number((high-i*(high-low)/4).toFixed(1)),left-6,y+4);
    c.textAlign='center';c.fillText(Intl.NumberFormat('en',{notation:'compact'}).format(lo+i*(hi-lo)/4),x,bottom+18);}
  c.fillText('Training steps',(left+right)/2,r.height-4);
  if(!data.length){c.fillText('Waiting for a completed episode',(left+right)/2,(top+bottom)/2);return;}
  c.beginPath();data.forEach(([x,y],i)=>i?c.lineTo(X(x),Y(y)):c.moveTo(X(x),Y(y)));
  c.strokeStyle='#a9cd74';c.lineWidth=2;c.stroke();
  for(const p of state.checkpoints){const i=data.findIndex(row=>row[0]>=p.step);if(i<0||p.step<lo)continue;
    const value=i===0?data[0][1]:data[i-1][1]+(data[i][1]-data[i-1][1])*(p.step-data[i-1][0])/Math.max(1,data[i][0]-data[i-1][0]);
    c.fillStyle='#151617';c.fillRect(X(p.step)-3,Y(value)-3,6,6);c.strokeRect(X(p.step)-3,Y(value)-3,6,6);}
}
function render(){
  const s=state, settings=s.settings, live=s.live;
  $('subtitle').textContent='Run '+s.run+'  /  PPO  /  '+(live.device||'Auto').toUpperCase()+'  /  '+s.phase;
  $('control').textContent=s.training?(s.phase==='Saving'?'Saving…':'Pause training'):s.checkpoints.length?'Resume training':'Start training';
  $('control').disabled=busy||s.phase==='Saving';
  $('steps').textContent=fmt(Math.max(live.step||0, s.checkpoints[0]?.step||0));
  $('mean').textContent=s.mean==null?'—':(s.mean>0?'+':'')+s.mean.toFixed(1);
  $('survival').textContent=s.survival==null?'—':duration(s.survival);
  $('worldLabel').textContent=settings.trainingWorld;
  $('caption').textContent=settings.trainingWorld+' · '+(live.time?new Date(live.time*1000).toLocaleTimeString():'Offline');
  $('viewStatus').hidden=!!live.voxels;
  $('hud').hidden=!live.self;
  if(live.self){
    $('vitals').textContent='Health '+Math.round(live.self.health||0)+' / 20     Food '+Math.round(live.self.food||0)+' / 20';
    $('held').textContent=live.self.held_item && live.self.held_item!=='air'?live.self.held_item.replaceAll('_',' '):'Empty hand';
  }
  if(page==='Training'){chart();if(live.time&&lastFrame!==live.time){drawWorld($('world'),live,s.terrain);lastFrame=live.time;}}
  const scores=$('scores');scores.replaceChildren();
  for(const [key,label] of Object.entries(tasks)){const row=scores.insertRow();cell(row,label);for(const phase of ['initial','latest']){
    const v=s.results[phase]?.[key];cell(row,v?Math.round(v.success_rate*v.n_episodes)+' / '+v.n_episodes:'—');}}
  $('last').textContent=s.checkpoints.length?'Last checkpoint: '+fmt(s.checkpoints[0].step)+' steps':'No checkpoint saved';
  $('evalWorld').textContent='Evaluation world: '+(s.results.world||settings.evaluationWorld);
  $('evalStatus').textContent=s.evaluating||s.evaluation.includes('failed')?s.evaluation:s.results.name?'Showing '+s.results.name+' · '+new Date(s.results.saved*1000).toLocaleString():'No evaluation results yet.';
  $('evaluate').disabled=busy||s.evaluating||!s.checkpoints.length;
  $('files').replaceChildren();$('noFiles').hidden=s.checkpoints.length>0;
  for(const p of s.checkpoints){const row=$('files').insertRow();for(const v of [p.name,fmt(p.step),(p.size/1048576).toFixed(1)+' MiB',new Date(p.saved*1000).toLocaleString()])cell(row,v);
    const c=cell(row,''),a=document.createElement('a'),b=document.createElement('button');
    a.href='/download?name='+encodeURIComponent(p.name);a.textContent='Download';b.textContent='Evaluate';b.disabled=busy||s.evaluating;b.onclick=()=>evaluate(p.name);c.append(a,b);}
  if(formKey!==JSON.stringify(settings)){for(const k of Object.keys(fields))document.forms[0].elements[k].value=settings[k];formKey=JSON.stringify(settings);}
  for(const el of document.forms[0].elements)el.disabled=busy||s.training||s.evaluating;
}
async function refresh(){
  const r=await fetch('/api/state',{cache:'no-store'});if(!r.ok)throw Error('Dashboard connection lost');
  state=await r.json();render();
}
async function command(name,body={}){
  busy=true;if(state)render();
  try{const r=await fetch('/api/'+name,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const result=await r.json();if(!r.ok)throw Error(result.error||'Request failed');
    $('notice').textContent=name==='settings'?'Settings saved.':'';await refresh();
  }catch(e){$('notice').textContent=e.message;}finally{busy=false;if(state)render();}
}
function evaluate(name){return command('evaluate',{name});}
$('control').onclick=()=>state&&command(state.training?'pause':'train');
$('evaluate').onclick=()=>evaluate(state.checkpoints[0].name);
document.forms[0].onsubmit=e=>{e.preventDefault();const cfg=Object.fromEntries(new FormData(e.target));for(const k of ['trainPort','evalPort','episodes'])cfg[k]=Number(cfg[k]);command('settings',cfg);};
window.addEventListener('hashchange',route);window.addEventListener('resize',chart);route();
async function poll(){try{await refresh();if($('notice').textContent==='Dashboard offline')$('notice').textContent='';}
  catch(e){$('notice').textContent='Dashboard offline';}finally{setTimeout(poll,1500);}}
poll();
