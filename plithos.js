const state = {
  stream: null,
  timer: null,
  running: false,
  lastFrameAt: 0,
  lastFpsTick: performance.now(),
  framesThisSecond: 0,
  frameInterval: 900,
};

const els = {
  startBtn: document.getElementById('startBtn'),
  stopBtn: document.getElementById('stopBtn'),
  refreshStatusBtn: document.getElementById('refreshStatusBtn'),
  backendStatus: document.getElementById('backendStatus'),
  rawVideo: document.getElementById('rawVideo'),
  annotatedFrame: document.getElementById('annotatedFrame'),
  fpsBadge: document.getElementById('fpsBadge'),
  frameIntervalRange: document.getElementById('frameIntervalRange'),
  frameIntervalValue: document.getElementById('frameIntervalValue'),
  cameraStateBadge: document.getElementById('cameraStateBadge'),
  liveEventText: document.getElementById('liveEventText'),
  modelsReadyValue: document.getElementById('modelsReadyValue'),
  modelsReadySub: document.getElementById('modelsReadySub'),
  peopleCountValue: document.getElementById('peopleCountValue'),
  violenceConfidenceValue: document.getElementById('violenceConfidenceValue'),
  alertCountValue: document.getElementById('alertCountValue'),
  violenceState: document.getElementById('violenceState'),
  litterState: document.getElementById('litterState'),
  fireState: document.getElementById('fireState'),
  lastUpdatedValue: document.getElementById('lastUpdatedValue'),
  backendInfo: document.getElementById('backendInfo'),
  alertList: document.getElementById('alertList'),
};

async function fetchStatus() {
  try {
    const res = await fetch('/status');
    const data = await res.json();
    els.backendStatus.textContent = data.models_ready ? 'Backend ready' : 'Backend not ready';
    els.modelsReadyValue.textContent = data.models_ready ? 'Ready' : 'Issue';
    els.modelsReadySub.textContent = data.model_errors?.length ? data.model_errors.join(' | ') : 'All required models loaded';
    els.alertCountValue.textContent = data.alert_count ?? 0;
    els.backendInfo.textContent = JSON.stringify(data, null, 2);
    if (data.last_result?.timestamp) updateResultUI(data.last_result);
  } catch (err) {
    els.backendStatus.textContent = 'Backend unavailable';
    els.modelsReadyValue.textContent = 'Offline';
    els.modelsReadySub.textContent = 'Start the API server first.';
    els.backendInfo.textContent = String(err);
  }
}

async function fetchAlerts() {
  try {
    const res = await fetch('/alerts?limit=8');
    const data = await res.json();
    renderAlerts(data.alerts || []);
  } catch (err) {
    renderAlerts([]);
  }
}

function renderAlerts(alerts) {
  if (!alerts.length) {
    els.alertList.innerHTML = '<div class="empty-state">No alerts yet.</div>';
    return;
  }
  els.alertList.innerHTML = alerts.map(alert => `
    <article class="alert-card">
      <div class="alert-top">
        <strong>${escapeHtml(alert.type.toUpperCase())}</strong>
        <span class="badge alert-severity-${escapeHtml(alert.severity)}">${escapeHtml(alert.severity)}</span>
      </div>
      <div class="alert-meta">${escapeHtml(alert.message)}<br>${escapeHtml(alert.timestamp || '--')} • People: ${escapeHtml(String(alert.person_count ?? 0))}</div>
    </article>
  `).join('');
}

function updateResultUI(result) {
  els.peopleCountValue.textContent = result.person_count ?? 0;
  els.violenceConfidenceValue.textContent = `${Math.round((result.violence_confidence || 0) * 100)}%`;
  els.violenceState.textContent = result.is_violent ? 'Detected' : 'Normal';
  els.litterState.textContent = result.is_littering ? `${result.litter_detections?.length || 0} object(s)` : 'None';
  els.fireState.textContent = (result.is_fire || result.is_smoke) ? 'Detected' : 'Clear';
  els.lastUpdatedValue.textContent = result.timestamp || '--';

  const messages = [];
  if (result.is_violent) messages.push('Violence detected');
  if (result.is_littering) messages.push('Litter detected');
  if (result.is_fire || result.is_smoke) messages.push('Fire or smoke detected');
  if (!messages.length) messages.push('No incident detected');
  els.liveEventText.textContent = messages.join(' • ');
}

async function startMonitoring() {
  if (state.running) return;
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false });
    els.rawVideo.srcObject = state.stream;
    els.cameraStateBadge.textContent = 'Camera live';
    state.running = true;
    processLoop();
  } catch (err) {
    els.cameraStateBadge.textContent = 'Camera blocked';
    els.liveEventText.textContent = `Camera error: ${err.message}`;
  }
}

function stopMonitoring() {
  state.running = false;
  if (state.timer) clearTimeout(state.timer);
  if (state.stream) {
    state.stream.getTracks().forEach(track => track.stop());
    state.stream = null;
  }
  els.rawVideo.srcObject = null;
  els.cameraStateBadge.textContent = 'Stopped';
}

async function processLoop() {
  if (!state.running) return;
  const video = els.rawVideo;
  if (!video.videoWidth || !video.videoHeight) {
    state.timer = setTimeout(processLoop, 250);
    return;
  }

  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  try {
    const b64 = canvas.toDataURL('image/jpeg', 0.72);
    const res = await fetch('/detect/frame', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ frame: b64, annotate: true }),
    });

    const data = await res.json();
    if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));

    if (data.annotated_frame) els.annotatedFrame.src = data.annotated_frame;
    updateResultUI(data);
    tickFps();
    fetchAlerts();
  } catch (err) {
    els.liveEventText.textContent = `Inference error: ${err.message}`;
  }

  state.timer = setTimeout(processLoop, state.frameInterval);
}

function tickFps() {
  state.framesThisSecond += 1;
  const now = performance.now();
  if (now - state.lastFpsTick >= 1000) {
    els.fpsBadge.textContent = `${state.framesThisSecond} FPS`;
    state.framesThisSecond = 0;
    state.lastFpsTick = now;
  }
}

function escapeHtml(value) {
  return value
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#039;');
}

els.startBtn.addEventListener('click', startMonitoring);
els.stopBtn.addEventListener('click', stopMonitoring);
els.refreshStatusBtn.addEventListener('click', async () => {
  await fetchStatus();
  await fetchAlerts();
});
els.frameIntervalRange.addEventListener('input', (e) => {
  state.frameInterval = Number(e.target.value);
  els.frameIntervalValue.textContent = `${state.frameInterval} ms`;
});

window.addEventListener('beforeunload', stopMonitoring);
fetchStatus();
fetchAlerts();
setInterval(fetchStatus, 10000);
setInterval(fetchAlerts, 12000);
