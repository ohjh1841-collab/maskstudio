/* Original motion illustration. No optical simulation or third-party runtime. */
(()=>{
'use strict';
const $=s=>document.querySelector(s),clamp=(v,a=0,b=1)=>Math.max(a,Math.min(b,v)),mix=(a,b,t)=>a+(b-a)*t;
const scroller=$('#page-scroll');
const mq=matchMedia('(prefers-reduced-motion: reduce)');let reduced=mq.matches,paused=false,visible=true,running=false,phase=0,clock=0,last=0,raf=0,storyP=0;
let pixels=Array.from({length:6561},(_,i)=>{let x=i%81,y=Math.floor(i/81);return +(x>=35&&x<46&&y>=15&&y<66||y>=35&&y<46&&x>=15&&x<66)});
let targetPointer={x:0,y:0},pointer={x:0,y:0},runs=[];
const surfaces=[{el:$('#hero-canvas'),kind:'hero',inView:true,w:0,h:0},{el:$('#story-canvas'),kind:'story',inView:false,w:0,h:0}];
function send(type,data={}){window.parent.postMessage({isStreamlitMessage:true,type,...data},'*')}
function returnAction(action,preset=null){if(running)return;running=true;document.querySelectorAll('[data-action]').forEach(b=>b.disabled=true);send('streamlit:setComponentValue',{value:{action,preset,commit:Date.now()},dataType:'json'});setTimeout(()=>{running=false;document.querySelectorAll('[data-action]').forEach(b=>b.disabled=false)},4000)}
document.querySelectorAll('[data-action]').forEach(b=>b.addEventListener('click',()=>returnAction(b.dataset.action)));window.addEventListener('maskstudio:preset',e=>returnAction('start',e.detail));
function updateRuns(){runs=[];for(let y=0;y<81;y++){let x=0;while(x<81){if(pixels[y*81+x]){let e=x+1;while(e<81&&pixels[y*81+e])e++;runs.push({x:x/81-.5,z:y/81-.5,w:(e-x)/81,h:1/81});x=e}else x++}}}
function resize(s){let r=s.el.getBoundingClientRect();s.w=r.width;s.h=r.height;let d=Math.min(devicePixelRatio||1,1.75);s.el.width=Math.round(r.width*d);s.el.height=Math.round(r.height*d);s.ctx=s.el.getContext('2d');s.ctx.setTransform(d,0,0,d,0,0)}
const resizeObserver=new ResizeObserver(()=>{surfaces.forEach(resize);drawAll()});surfaces.forEach(s=>resizeObserver.observe(s.el));
const observer=new IntersectionObserver(entries=>{for(let e of entries){let s=surfaces.find(v=>v.el===e.target);if(s)s.inView=e.isIntersecting}wake();if(reduced||paused)drawAll()},{rootMargin:'100px'});surfaces.forEach(s=>observer.observe(s.el));
function project(s,x,y,z){let yaw=-.56+pointer.x*.075,tilt=.96+pointer.y*.045;let X=x*Math.cos(yaw)-z*Math.sin(yaw),Z=x*Math.sin(yaw)+z*Math.cos(yaw);let Y=Z*Math.cos(tilt)-y*Math.sin(tilt);let depth=Z*Math.sin(tilt)+y*Math.cos(tilt),perspective=1/(1+depth*.11);let unit=Math.min(s.w*(s.kind==='hero'?.87:.66),s.h*.86);return [s.w*.5+X*unit*perspective,s.h*.51+Y*unit*perspective]}
function poly(s,points,fill,stroke,width=1){let c=s.ctx;c.beginPath();points.forEach((p,i)=>{let v=project(s,...p);i?c.lineTo(...v):c.moveTo(...v)});c.closePath();if(fill){c.fillStyle=fill;c.fill()}if(stroke){c.strokeStyle=stroke;c.lineWidth=width;c.stroke()}}
function line(s,points,color,width=1,dash=[]){let c=s.ctx;c.beginPath();points.forEach((p,i)=>{let v=project(s,...p);i?c.lineTo(...v):c.moveTo(...v)});c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.stroke();c.setLineDash([])}
function plate(s,height,fill,stroke,size=1){poly(s,[[-size/2,height,-size/2],[size/2,height,-size/2],[size/2,height,size/2],[-size/2,height,size/2]],fill,stroke)}
function pattern(s,height,color,scale=.75){for(let r of runs){poly(s,[[r.x*scale,height,r.z*scale],[(r.x+r.w)*scale,height,r.z*scale],[(r.x+r.w)*scale,height,(r.z+r.h)*scale],[r.x*scale,height,(r.z+r.h)*scale]],color)}}
function scene(s,time){if(!s.ctx||!s.w||!s.h)return;let c=s.ctx;c.clearRect(0,0,s.w,s.h);let t=s.kind==='hero'? .48:storyP;let float=(reduced||paused)?0:Math.sin(time*.00055)*.018;let gap=s.kind==='hero'?.24:mix(.09,.30,Math.sin(t*Math.PI));let top=.26+gap+float,mid=.02+float,bottom=-.25-gap*.12;let scan=(reduced||paused)?.46:((time*.00012)%1);
// A faint coordinate field, grounded shadows, and a diagrammatic light source.
let shadow=c.createRadialGradient(s.w*.5,s.h*.75,2,s.w*.5,s.h*.75,s.w*.35);shadow.addColorStop(0,'#3b455c16');shadow.addColorStop(1,'#3b455c00');c.fillStyle=shadow;c.fillRect(0,0,s.w,s.h);
for(let g=-.65;g<=.66;g+=.13){line(s,[[g,bottom-.02,-.65],[g,bottom-.02,.65]],'#b5c5b022',.55);line(s,[[-.65,bottom-.02,g],[.65,bottom-.02,g]],'#b5c5b022',.55)}
plate(s,bottom,'#d9e0d7','#c0cdbd',1.03);plate(s,bottom+.012,'#e7ebe2','#bccab8',1.03);
// All animated traces and glow are explanatory, never exported as simulated data.
if(s.kind==='hero'||t>.22){let a=clamp((t-.2)*1.6,0,.55);if(s.kind==='hero')a=.34;let glow=c.createRadialGradient(s.w*.5,s.h*.65,1,s.w*.5,s.h*.65,s.w*.22);glow.addColorStop(0,`rgba(135,123,224,${a})`);glow.addColorStop(1,'rgba(135,123,224,0)');c.fillStyle=glow;c.fillRect(0,0,s.w,s.h);c.save();c.globalAlpha=s.kind==='hero'?.38:clamp(t);pattern(s,bottom+.02,'#8b82d3',.75);c.restore()}
// Convergent light is expressed through translucent polygons between two planes.
let beamAlpha=s.kind==='hero'?.12:mix(.015,.18,clamp((t-.1)*2));poly(s,[[-.35,top,-.35],[.35,top,-.35],[.24,mid,-.24],[-.24,mid,-.24]],`rgba(136,125,222,${beamAlpha})`);poly(s,[[.35,top,-.35],[.35,top,.35],[.24,mid,.24],[.24,mid,-.24]],`rgba(127,116,214,${beamAlpha*.7})`);
plate(s,mid-.014,'#b3c2b8','#afc0b1');poly(s,[[-.5,mid,-.5],[.5,mid,-.5],[.5,mid,.5],[-.5,mid,.5]],'#25474c','#416267');
pattern(s,mid+.003,'#e9eee1',.75);
// The scan traverses the plane; gentle segments illustrate an exposure sweep.
let scanZ=-.45+scan*.9;line(s,[[-.47,mid+.005,scanZ],[.47,mid+.005,scanZ]],'#c4baf7aa',1.4);
for(let j=0;j<8;j++){let x=-.35+j*.1;line(s,[[x,mid,scanZ],[x*.8,bottom+.02,scanZ*.8]],'#a79cdb25',.7)}
plate(s,top,'#f7f9f33d','#a2b4a2cc');
for(let g=-.4;g<.41;g+=.1){line(s,[[g,top,-.49],[g,top,.49]],'#a9bda332',.55);line(s,[[-.49,top,g],[.49,top,g]],'#a9bda332',.55)}
pattern(s,top+.003,s.kind==='story'&&t<.22?'#857cc2b3':'#7e78bd55',.75);
// Registration marks and projection guides anchor the object in the design language.
for(let [x,z] of [[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]]){line(s,[[x,top,z],[x,mid,z]],'#8ba28a55',.65,[2,5]);line(s,[[x-.035,top+.003,z],[x+.035,top+.003,z]],'#8e83c3',1);line(s,[[x,top+.003,z-.035],[x,top+.003,z+.035]],'#8e83c3',1)}
// A slow orbital guide frames the object, with no fixed particle count claims.
c.save();c.strokeStyle='#abbca72b';c.lineWidth=.75;c.beginPath();c.ellipse(s.w*.5,s.h*.53,s.w*.39,s.h*.31,-.2,0,Math.PI*2);c.stroke();if(!reduced){let angle=time*.0002;let x=s.w*.5+Math.cos(angle)*s.w*.39,y=s.h*.53+Math.sin(angle)*s.h*.31;c.fillStyle='#8a7eb2';c.beginPath();c.arc(x,y,2,0,Math.PI*2);c.fill()}c.restore();
}
function drawAll(){for(let s of surfaces)if(s.inView)scene(s,clock)}
function frame(now){raf=0;if(!visible||reduced||paused)return;let dt=Math.min(40,now-(last||now));last=now;clock+=dt;pointer.x=mix(pointer.x,targetPointer.x,.065);pointer.y=mix(pointer.y,targetPointer.y,.065);drawAll();wake()}
function wake(){if(!raf&&visible&&!paused&&!reduced&&surfaces.some(s=>s.inView))raf=requestAnimationFrame(frame)}
function scroll(){let y=scroller.scrollTop,doc=scroller;$('#scroll-progress').style.width=`${y/Math.max(1,doc.scrollHeight-innerHeight)*100}%`;$('.nav').classList.toggle('scrolled',y>25);let chapters=[...document.querySelectorAll('.chapter')],center=innerHeight*(innerWidth<=700?.73:.53);let best=0,distance=Infinity;chapters.forEach((e,i)=>{let r=e.getBoundingClientRect(),d=Math.abs(r.top+r.height/2-center);if(d<distance){distance=d;best=i}});phase=best;chapters.forEach((e,i)=>e.classList.toggle('active',i===best));document.querySelectorAll('[data-go-phase]').forEach((e,i)=>{e.classList.toggle('active',i===best);if(i===best)e.setAttribute('aria-current','step');else e.removeAttribute('aria-current')});$('#phase').textContent=['01 / INPUT','02 / SIMULATE','03 / DESIGN'][best];let rect=$('.process').getBoundingClientRect();storyP=clamp((innerHeight*.5-rect.top)/Math.max(1,rect.height-innerHeight*.3));if(reduced||paused)drawAll()}
scroller.addEventListener('scroll',scroll,{passive:true});document.querySelectorAll('[data-go-phase]').forEach(b=>b.addEventListener('click',()=>document.querySelector('.chapter[data-phase="'+b.dataset.goPhase+'"]').scrollIntoView({behavior:reduced?'instant':'smooth',block:'center'})));
window.addEventListener('resize',()=>{surfaces.forEach(resize);scroll();drawAll()},{passive:true});
window.addEventListener('pointermove',e=>{if(reduced||paused||e.pointerType==='touch')return;targetPointer.x=(e.clientX/innerWidth-.5)*2;targetPointer.y=(e.clientY/innerHeight-.5)*2},{passive:true});
window.addEventListener('pointerleave',()=>{targetPointer={x:0,y:0}});
document.addEventListener('visibilitychange',()=>{visible=!document.hidden;last=0;wake()});
function motionState(){$('#motion').disabled=reduced;$('#motion').title=reduced?'시스템의 모션 줄이기 설정이 적용되었습니다.':'';document.body.classList.toggle('paused',paused||reduced);$('#motion').setAttribute('aria-pressed',String(paused));$('#motion').setAttribute('aria-label',paused?'모션 재생':'모션 멈추기');$('#motion').innerHTML=paused?'<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6 4l10 6-10 6Z" fill="currentColor"/></svg>':'<svg viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="M7 5v10M13 5v10" stroke="currentColor" stroke-width="2"/></svg>';last=0;drawAll();wake()}
$('#motion').addEventListener('click',()=>{paused=!paused;motionState()});mq.addEventListener('change',()=>{reduced=mq.matches;pointer={x:0,y:0};motionState()});
window.addEventListener('message',e=>{if(e.source!==window.parent||e.data.type!=='streamlit:render')return;let a=e.data.args||{};if(window.MaskCollection)window.MaskCollection.update(a);if(Array.isArray(a.pixels)&&a.pixels.length===6561&&a.pixels.every(v=>v===0||v===1)){pixels=a.pixels.slice();updateRuns();drawAll()}});
window.addEventListener('maskstudio:morph-input',drawAll);
updateRuns();surfaces.forEach(resize);scroll();motionState();send('streamlit:componentReady',{apiVersion:1});send('streamlit:setFrameHeight',{height:900});
})();
