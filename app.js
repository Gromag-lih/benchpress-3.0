import { FilesetResolver, PoseLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const $ = id => document.getElementById(id);
const video=$("video"), canvas=$("overlay"), ctx=canvas.getContext("2d");
const startBtn=$("startBtn"), stopBtn=$("stopBtn"), statusEl=$("status");
let stream=null, landmarker=null, running=false, raf=0, lastVideoTime=-1, reps=0, phase="up", lastAngle=null, cameraMode="user";
const modelUrl="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";
const connections=[
 [11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],
 [23,25],[25,27],[27,29],[27,31],[29,31],[24,26],[26,28],[28,30],[28,32],[30,32],
 [0,1],[1,2],[2,3],[3,7],[0,4],[4,5],[5,6],[6,8]
];
function angle(a,b,c){const ab=[a.x-b.x,a.y-b.y],cb=[c.x-b.x,c.y-b.y];const dot=ab[0]*cb[0]+ab[1]*cb[1];const m=Math.hypot(...ab)*Math.hypot(...cb);return Math.acos(Math.max(-1,Math.min(1,dot/(m||1))))*180/Math.PI}
function visible(p){return p && (p.visibility??1)>.55}
function drawPoint(p,color,label){const x=p.x*canvas.width,y=p.y*canvas.height;ctx.beginPath();ctx.arc(x,y,7,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();ctx.lineWidth=2;ctx.strokeStyle="#071321";ctx.stroke();if(label){ctx.font="bold 12px Manrope, sans-serif";ctx.fillStyle=color;ctx.fillText(label,x+10,y-9)}}
function setState(id,ok){$(id).textContent=ok?"В кадре":"Не видно";$(id).classList.toggle("ok",!!ok)}
function resetUi(){["headState","shoulderState","hipState","footState"].forEach(id=>setState(id,false));$("supportCount").textContent="0 / 4";$("elbowAngle").innerHTML='—<small>°</small>';$("confidence").textContent="Ожидание данных";updateCoach({})}
function updateRep(a){if(!Number.isFinite(a))return;if(a>155&&phase==="down"){phase="up";reps++;$("reps").textContent=reps}else if(a<95){phase="down"}}
function coachCheck(id,state,text){
 const el=$(id);el.classList.toggle("ok",state==="ok");el.classList.toggle("warn",state==="warn");
 el.querySelector(".check-mark").textContent=state==="ok"?"✓":state==="warn"?"!":"•";
 el.querySelector("strong").textContent=text;
}
function updateCoach({body=false,supports=0,elbow=false,motion=false,angleValue=null}={}){
 coachCheck("checkBody",body?"ok":"warn",body?"В кадре":"Проверь кадр");
 coachCheck("checkSupports",supports===4?"ok":"warn",`${supports} / 4`);
 coachCheck("checkElbow",elbow?"ok":"warn",elbow?"Измеряется":"Нет данных");
 coachCheck("checkMotion",motion?"ok":"warn",motion?"Отслеживается":"Ожидание");
 const complete=body&&supports===4&&elbow;
 const badge=$("coachStatus");
 badge.className="coach-status "+(complete?"good":"warn");
 badge.textContent=complete?"Данные доступны":"Нужна проверка";
 if(!body){
  $("coachSummary").textContent="Не все ключевые части тела распознаны. Отодвинь камеру, улучши освещение и проверь, что тело целиком попадает в кадр.";
 }else if(supports<4){
  $("coachSummary").textContent=`Распознано ориентиров опоры: ${supports} из 4. Повернись боком к камере и проверь, что голова, плечи, таз и стопы видны.`;
 }else if(!elbow){
  $("coachSummary").textContent="Ориентиры видны, но угол локтя пока не определяется. Убедись, что камера сбоку и локоть не закрыт.";
 }else if(!motion){
  $("coachSummary").textContent=`Угол локтя измеряется${angleValue!==null?` — сейчас около ${Math.round(angleValue)}°`:""}. Начни плавное движение, чтобы сайт смог отследить цикл повторения.`;
 }else{
  $("coachSummary").textContent="Ориентиры и движение распознаются. Это подтверждает качество видеоданных, но не означает, что техника полностью правильная или безопасная.";
 }
}
function render(results){
 ctx.clearRect(0,0,canvas.width,canvas.height);
 const lm=results.landmarks?.[0];if(!lm){resetUi();updateCoach({});$("tip").textContent="Не удаётся распознать тело. Проверь освещение и положение камеры.";return}
 const good=(i)=>visible(lm[i]);
 ctx.lineWidth=3;ctx.strokeStyle="#62e0d0";ctx.lineCap="round";
 for(const [a,b] of connections){if(good(a)&&good(b)){ctx.beginPath();ctx.moveTo(lm[a].x*canvas.width,lm[a].y*canvas.height);ctx.lineTo(lm[b].x*canvas.width,lm[b].y*canvas.height);ctx.stroke()}}
 for(let i=0;i<lm.length;i++)if(good(i))drawPoint(lm[i],"#91a7ff");
 const supports=[
  {ids:[0],label:"Голова",state:"headState",point:0},
  {ids:[11,12],label:"Плечи",state:"shoulderState",point:11},
  {ids:[23,24],label:"Таз",state:"hipState",point:23},
  {ids:[27,28,31,32],label:"Стопы",state:"footState",point:27}
 ];
 let count=0;
 for(const s of supports){const ok=s.ids.some(good);setState(s.state,ok);if(ok){count++;drawPoint(lm[s.point],"#ffcf70",s.label)}}
 $("supportCount").textContent=`${count} / 4`;
 const candidates=[[11,13,15],[12,14,16]];
 let ang=null;for(const ids of candidates){if(ids.every(good)){ang=angle(lm[ids[0]],lm[ids[1]],lm[ids[2]]);break}}
 if(ang!==null){$("elbowAngle").innerHTML=`${Math.round(ang)}<small>°</small>`;updateRep(ang)}else $("elbowAngle").innerHTML='—<small>°</small>';
 const body=[0,11,12,23,24,27,28].filter(good).length>=6;
 const motion=ang!==null&&(phase==="down"||phase==="up");
 updateCoach({body,supports:count,elbow:ang!==null,motion,angleValue:ang});
 $("confidence").textContent=`Распознано ориентиров: ${lm.filter(visible).length}`;
 $("tip").textContent=count<4?"Не все ориентиры видны. Проверь, что голова, плечи, таз и стопы попали в кадр.":"Ориентиры видны. Держи камеру сбоку и сохраняй всё тело в кадре.";
}
async function loadModel(){
 if(landmarker)return landmarker;
 const vision=await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
 landmarker=await PoseLandmarker.createFromOptions(vision,{baseOptions:{modelAssetPath:modelUrl,delegate:"GPU"},runningMode:"VIDEO",numPoses:1,minPoseDetectionConfidence:.5,minPosePresenceConfidence:.5,minTrackingConfidence:.5});
 return landmarker;
}
async function loop(){
 if(!running)return;
 if(video.readyState>=2&&video.currentTime!==lastVideoTime){
  lastVideoTime=video.currentTime;
  const mirror=$("mirrorToggle").checked;
  canvas.width=video.videoWidth;canvas.height=video.videoHeight;
  ctx.save();if(mirror){ctx.translate(canvas.width,0);ctx.scale(-1,1)}
  const result=landmarker.detectForVideo(video,performance.now());
  render(result);ctx.restore();
 }
 raf=requestAnimationFrame(loop);
}
async function start(){
 try{
  $("loading").classList.remove("hidden");$("emptyState").classList.add("hidden");startBtn.disabled=true;statusEl.textContent="Запрашиваем камеру…";
  stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:cameraMode},width:{ideal:1280},height:{ideal:720}},audio:false});
  video.srcObject=stream;await video.play();
  statusEl.textContent="Загружаем распознавание…";await loadModel();
  running=true;startBtn.disabled=false;stopBtn.disabled=false;$("flipBtn").disabled=false;statusEl.textContent=cameraMode==="user"?"Анализ активен · фронтальная камера":"Анализ активен · основная камера";$("loading").classList.add("hidden");loop();
 }catch(e){console.error(e);$("loading").classList.add("hidden");$("emptyState").classList.remove("hidden");startBtn.disabled=false;statusEl.textContent="Не удалось запустить";$("tip").textContent=e.name==="NotAllowedError"?"Разреши доступ к камере в настройках браузера.":"Проверь камеру и подключение к интернету для первой загрузки модели.";stop()}
}
function stop(){running=false;cancelAnimationFrame(raf);if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;statusEl.textContent="Камера выключена";$("emptyState").classList.remove("hidden");stopBtn.disabled=true;$("flipBtn").disabled=true;startBtn.disabled=false;ctx.clearRect(0,0,canvas.width,canvas.height);resetUi()}
async function flipCamera(){
 if(!running)return;
 const next=cameraMode==="user"?"environment":"user";
 running=false;cancelAnimationFrame(raf);
 if(stream)stream.getTracks().forEach(t=>t.stop());
 stream=null;video.srcObject=null;cameraMode=next;
 try{
  stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:cameraMode},width:{ideal:1280},height:{ideal:720}},audio:false});
  video.srcObject=stream;await video.play();
  running=true;statusEl.textContent=cameraMode==="user"?"Анализ активен · фронтальная камера":"Анализ активен · основная камера";
  loop();
 }catch(e){
  cameraMode=next==="user"?"environment":"user";
  statusEl.textContent="Не удалось переключить камеру";
  $("tip").textContent="Браузер не смог открыть выбранную камеру. Проверь разрешения или попробуй другую.";
  stop();
 }
}
startBtn.addEventListener("click",start);stopBtn.addEventListener("click",stop);$("flipBtn").addEventListener("click",flipCamera);
$("mirrorToggle").addEventListener("change",()=>{video.style.transform=$("mirrorToggle").checked?"scaleX(-1)":"none"});
window.addEventListener("beforeunload",stop);
if("serviceWorker" in navigator && location.protocol.startsWith("http"))navigator.serviceWorker.register("./sw.js").catch(console.warn);
let installPrompt=null;window.addEventListener("beforeinstallprompt",e=>{e.preventDefault();installPrompt=e;$("installBtn").classList.remove("hidden")});
$("installBtn").addEventListener("click",async()=>{if(!installPrompt)return;installPrompt.prompt();await installPrompt.userChoice;installPrompt=null;$("installBtn").classList.add("hidden")});
