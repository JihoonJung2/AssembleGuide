/* Browser prototype: MediaPipe Hand Landmarker + causal hand-clear gate.
 * NOT a reproduction of the team's offline FAST+v3 v4 benchmark. */
(function(root){'use strict';
 const SDK='https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21';
 const MODEL='https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
 let loading=null,detector=null;
 async function init(){if(detector)return detector;if(!loading)loading=(async()=>{const {FilesetResolver,HandLandmarker}=await import(SDK+'/vision_bundle.mjs');const wasm=await FilesetResolver.forVisionTasks(SDK+'/wasm');detector=await HandLandmarker.createFromOptions(wasm,{baseOptions:{modelAssetPath:MODEL,delegate:'CPU'},runningMode:'IMAGE',numHands:2,minHandDetectionConfidence:.5,minHandPresenceConfidence:.5});return detector;})().catch(e=>{loading=null;throw e;});return loading;}
 function detect(image){if(!detector)throw Error('손 검출 모델이 준비되지 않았습니다.');const r=detector.detect(image);if(!Array.isArray(r.landmarks))throw Error('손 검출 결과를 확인할 수 없습니다.');return r.landmarks.length>0;}
 // Require distinct frames, five quiet samples, >= 230+180ms clear interval.
 // Any detected hand or motion cancels the quiet interval. A fresh hand or
 // manual request arms the gate. No repeated verdict until it is rearmed.
 class Gate{
  constructor({clearMs=410,minFrames=5}={}){this.clearMs=clearMs;this.minFrames=minFrames;this.reset();}
  reset(){this.armed=false;this.lastTime=-Infinity;this.quietSince=null;this.count=0;}
  arm(){this.armed=true;this.quietSince=null;this.count=0;}
  push({hand,moving,t,frameTime}){if(!Number.isFinite(t)||!Number.isFinite(frameTime)||frameTime<=this.lastTime)return {state:'stale',ready:false};this.lastTime=frameTime;if(hand){this.arm();return {state:'hand',ready:false};}if(moving){this.quietSince=null;this.count=0;return {state:'moving',ready:false};}if(!this.armed)return {state:'idle',ready:false};if(this.quietSince===null)this.quietSince=t;this.count++;if(this.count>=this.minFrames&&t-this.quietSince>=this.clearMs){this.armed=false;this.quietSince=null;this.count=0;return {state:'ready',ready:true};}return {state:'settling',ready:false};}
 }
 root.TopHand={init,detect,Gate};
})(typeof window==='undefined'?globalThis:window);
