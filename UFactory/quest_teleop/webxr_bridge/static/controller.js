const statusEl = document.getElementById('status');
const startBtn = document.getElementById('startBtn');
const canvas = document.getElementById('glCanvas');
const gl = canvas.getContext('webgl', { xrCompatible: true });

let ws = null;
let xrSession = null;
let refSpace = null;
let sendCount = 0;
let lastSendTime = 0;
const SEND_INTERVAL_MS = 20; // ~50Hz cap

function log(msg) {
  statusEl.textContent = msg;
  console.log(msg);
}

function connectWebSocket() {
  const wsUrl = `wss://${window.location.hostname}:8444`;
  ws = new WebSocket(wsUrl);
  ws.onopen = () => log('WebSocket 연결됨: ' + wsUrl);
  ws.onerror = (e) => log('WebSocket 오류: ' + JSON.stringify(e));
  ws.onclose = () => log('WebSocket 닫힘');
}

function quatFromOrientation(o) {
  return [o.x, o.y, o.z, o.w];
}

function posFromPosition(p) {
  return [p.x, p.y, p.z];
}

function onXRFrame(time, frame) {
  xrSession.requestAnimationFrame(onXRFrame);

  const glLayer = xrSession.renderState.baseLayer;
  gl.bindFramebuffer(gl.FRAMEBUFFER, glLayer.framebuffer);
  gl.clearColor(0.05, 0.05, 0.05, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  const now = performance.now();
  if (now - lastSendTime < SEND_INTERVAL_MS) return;

  const controllers = [];
  for (const inputSource of frame.session.inputSources) {
    if (!inputSource.gamepad) continue;
    const space = inputSource.gripSpace || inputSource.targetRaySpace;
    if (!space) continue;
    const pose = frame.getPose(space, refSpace);
    if (!pose) continue;

    const gp = inputSource.gamepad;
    controllers.push({
      handedness: inputSource.handedness,
      position: posFromPosition(pose.transform.position),
      orientation: quatFromOrientation(pose.transform.orientation),
      buttons: gp.buttons.map(b => ({ pressed: b.pressed, touched: b.touched, value: b.value })),
      axes: gp.axes.slice(),
    });
  }

  if (controllers.length > 0 && ws && ws.readyState === WebSocket.OPEN) {
    const payload = { t: now, controllers };
    ws.send(JSON.stringify(payload));
    sendCount++;
    lastSendTime = now;

    const right = controllers.find(c => c.handedness === 'right') || controllers[0];
    const p = right.position.map(v => v.toFixed(3));
    log(`전송됨: ${sendCount}건\n` +
        `handedness=${right.handedness}\n` +
        `position=[${p.join(', ')}]\n` +
        `trigger=${(right.buttons[0]?.value ?? 0).toFixed(2)} grip=${(right.buttons[1]?.value ?? 0).toFixed(2)}`);
  } else if (controllers.length === 0) {
    log('컨트롤러 입력 없음 (컨트롤러를 헤드셋 시야 안에서 켜주세요)');
  }
}

async function startVR() {
  if (!navigator.xr) {
    log('이 브라우저는 WebXR를 지원하지 않습니다.');
    return;
  }
  const supported = await navigator.xr.isSessionSupported('immersive-vr');
  if (!supported) {
    log('immersive-vr 세션이 지원되지 않습니다.');
    return;
  }

  connectWebSocket();

  try {
    xrSession = await navigator.xr.requestSession('immersive-vr', {
      optionalFeatures: ['local-floor'],
    });
  } catch (e) {
    log('세션 시작 실패: ' + e.message);
    return;
  }

  await gl.makeXRCompatible();
  xrSession.updateRenderState({ baseLayer: new XRWebGLLayer(xrSession, gl) });

  try {
    refSpace = await xrSession.requestReferenceSpace('local-floor');
  } catch (e) {
    refSpace = await xrSession.requestReferenceSpace('local');
  }

  xrSession.addEventListener('end', () => {
    log('VR 세션 종료됨');
    xrSession = null;
    if (ws) ws.close();
  });

  log('VR 세션 시작됨. 컨트롤러를 움직여보세요.');
  xrSession.requestAnimationFrame(onXRFrame);
}

startBtn.addEventListener('click', startVR);

if (!navigator.xr) {
  log('WebXR 미지원 브라우저입니다 (Quest 브라우저에서 접속하세요).');
}
