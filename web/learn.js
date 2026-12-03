'use strict';

const $ = id => document.getElementById(id);
const outputs = ['srt', 'pdf', 'ocr', 'audio'];
const token = window.TRANSVISION_TOKEN;
let reviewedClip = null;
try {
  reviewedClip = JSON.parse(sessionStorage.getItem('avcReviewedClip'));
} catch {
  sessionStorage.removeItem('avcReviewedClip');
}

async function api(route, data) {
  const response = await fetch(route, {
    method: data ? 'POST' : 'GET',
    headers: {'Content-Type': 'application/json', 'X-TransVision-Token': token},
    body: data ? JSON.stringify(data) : undefined,
  });
  const value = await response.json();
  if (!response.ok) throw Error(value.error || 'Request failed');
  return value;
}

function message(text, error = false) {
  $('message').textContent = text;
  $('message').classList.toggle('error', error);
}

async function perform(button, work) {
  button.disabled = true;
  try {
    await work();
  } catch (error) {
    message(error.message, true);
    $('message').scrollIntoView({block: 'nearest'});
  } finally {
    button.disabled = false;
  }
}

function notebookLink() {
  const link = $('currentNotebook');
  const id = $('job').value;
  link.hidden = !id;
  if (id) link.href = '/api/cloud/notebook?job_id=' + encodeURIComponent(id) + '&token=' + encodeURIComponent(token);
  else link.removeAttribute('href');
}

async function jobs(selectId) {
  const rows = await api('/api/cloud/jobs');
  const select = $('job');
  select.replaceChildren();
  for (const row of rows) {
    const names = row.videos.map(video => video.name).join(', ');
    select.append(new Option(names + ' · ' + row.job_id.slice(0, 8) + ' · ' + row.status, row.job_id));
  }
  if (selectId) select.value = selectId;
  if (!rows.length) select.append(new Option('Prepare a notebook first', ''));
  notebookLink();
}

function recordings() {
  return $('videos').value.split(/\r?\n/).map(path => path.trim().replace(/^"|"$/g, '')).filter(Boolean);
}

function reviewSettings(review) {
  if (!review.width || !review.height) throw Error('Review this video again to save a crop that can be shared across resolutions.');
  return {
    crop_fraction: review.crop.map((value, i) => value / (i % 2 ? review.height : review.width)),
    sensitivity: review.detail, motion_mode: review.motion, sample_seconds: review.interval,
    hide_camera: review.hide_camera !== false, ocr_profile: review.ocr_profile || 'prose',
  };
}

function requestData() {
  const exports = outputs.filter(id => $(id).checked);
  if (!exports.length) throw Error('Choose at least one output.');
  const videos = recordings();
  if (!videos.length) throw Error('Add your recordings first.');
  const visual = exports.includes('pdf') || exports.includes('ocr');
  const limit = visual ? Number($('visualLimit').value) : 0;
  if (!Number.isSafeInteger(limit) || limit < 0) throw Error('Use a whole number for the visual limit, or 0 for unlimited.');
  const data = {videos, settings: {
    exports, provider: $('provider').value, device: exports.includes('srt') ? $('device').value : 'cpu',
    model: $('model').value, language: $('language').value, preview_seconds: 0,
    max_visual_frames: limit, crop_mode: $('defaultCrop').value, crop_consensus: true,
    sensitivity: 0, motion_mode: 'summary', sample_seconds: 0.5,
  }};
  if (visual && $('setupMode').value === 'shared') {
    if (!reviewedClip) throw Error('Review one recording, then choose Use settings for full cloud run.');
    const shared = reviewSettings(reviewedClip);
    data.video_settings = videos.map(() => shared);
  }
  if (visual && $('setupMode').value === 'each') {
    const reviews = JSON.parse(sessionStorage.getItem('avcBatchReviews') || '{}');
    data.video_settings = videos.map(path => {
      const review = reviews[path.toLowerCase()];
      if (!review) throw Error('Review ' + path.split(/[\\/]/).pop() + ' or choose Use defaults.');
      return reviewSettings(review);
    });
  }
  return data;
}

function reviewVideo(path) {
  saveDraft();
  if (path) sessionStorage.setItem('avcPreviewVideo', path);
  location.assign('/preview');
}

function saveDraft() {
  sessionStorage.setItem('avcBatchDraft', JSON.stringify({
    videos: $('videos').value, mode: $('setupMode').value,
  }));
}

function renderQueue() {
  const paths = recordings();
  const reviews = JSON.parse(sessionStorage.getItem('avcBatchReviews') || '{}');
  $('reviewQueue').replaceChildren();
  if ($('setupMode').value === 'each') {
    for (const path of paths) {
      const row = document.createElement('div'); row.className = 'batch-review-row';
      const name = document.createElement('span');
      name.textContent = path.split(/[\\/]/).pop() + (reviews[path.toLowerCase()] ? ' · reviewed' : ' · waiting');
      const button = document.createElement('button'); button.textContent = reviews[path.toLowerCase()] ? 'Review again' : 'Review clip';
      button.onclick = () => reviewVideo(path);
      row.append(name, button); $('reviewQueue').append(row);
    }
  }
  $('batchCount').textContent = paths.length ? paths.length + ' recording(s) → one cloud notebook' : 'Add recordings to start. One notebook can process the whole batch.';
}

function updateConfiguration() {
  const visual = $('pdf').checked || $('ocr').checked;
  const speech = $('srt').checked;
  const colab = $('provider').value === 'colab';
  $('speechSettings').hidden = !speech;
  $('gpuSettings').hidden = !speech;
  $('visualLimitField').hidden = !visual;
  $('reviewActions').hidden = !visual || $('setupMode').value === 'default';
  $('openPreview').hidden = $('setupMode').value === 'each';
  $('setupHelp').textContent = $('setupMode').value === 'default'
    ? 'Defaults run in the cloud. Crop suggestions at 5, 10 and 30 seconds must agree; otherwise AVC keeps the full frame. No local preview is required.'
    : $('setupMode').value === 'shared'
      ? 'Review one representative recording. Its crop and selection settings apply to every recording in the batch.'
      : 'Review each recording using its button below. Each keeps its own crop and selection settings.';
  renderQueue();
  $('uploadStep').textContent = colab
    ? 'In Colab, upload the original recordings into /content/avc-input using the Files sidebar.'
    : 'Attach the original recordings as a private Kaggle dataset. Enable Internet for installation and model download.';
  const gpu = speech && $('device').value !== 'cpu';
  $('runStep').textContent = colab
    ? (gpu ? 'Choose a GPU runtime and select Run all.' : 'Select Run all.')
    : (gpu ? 'Choose an NVIDIA GPU accelerator and select Save & Run All.' : 'Select Save & Run All.');
}

$('job').onchange = notebookLink;
for (const id of [...outputs, 'provider', 'device', 'setupMode']) $(id).onchange = updateConfiguration;
$('browse').onclick = () => perform($('browse'), async () => {
  const result = await api('/api/cloud/browse', {kind: 'videos'});
  if (result.paths.length) $('videos').value = result.paths.join('\n');
  updateConfiguration(); saveDraft();
});
for (const [button, kind, target] of [['pickZip', 'archive', 'archive'], ['pickFolder', 'destination', 'destination']]) {
  $(button).onclick = () => perform($(button), async () => {
    const result = await api('/api/cloud/browse', {kind});
    if (result.path) $(target).value = result.path;
  });
}

$('prepare').onclick = () => perform($('prepare'), async () => {
  const data = requestData();
  saveDraft();
  message('Creating cloud notebook…');
  const job = await api('/api/cloud/prepare', data);
  await jobs(job.job_id);
  const panel = $('prepared');
  panel.hidden = false;
  panel.replaceChildren();
  const link = document.createElement('a');
  link.className = 'download';
  link.href = $('currentNotebook').href;
  link.textContent = 'Download full cloud notebook';
  panel.append(link);
  message('Batch notebook ready for ' + data.videos.length + ' recording(s). Download it and follow the cloud steps.');
});

$('import').onclick = () => perform($('import'), async () => {
  message('Checking the archive…');
  const result = await api('/api/cloud/import', {
    job_id: $('job').value,
    archive: $('archive').value.trim().replace(/^"|"$/g, ''),
    destination: $('destination').value.trim().replace(/^"|"$/g, ''),
  });
  $('imported').hidden = false;
  $('imported').textContent = 'Saved context in ' + result.folder;
  await jobs();
  message('Imported ' + result.recordings + ' recording(s).');
});

if (reviewedClip) {
  const panel = $('reviewedClip');
  panel.hidden = false;
  const title = document.createElement('h3');
  title.textContent = reviewedClip.name;
  const counts = document.createElement('p');
  counts.textContent = 'Reviewed ' + reviewedClip.start + ' to ' + reviewedClip.end + ' · ' +
    reviewedClip.selectedCount + ' of ' + reviewedClip.candidateCount + ' sample frames selected';
  const settings = document.createElement('p');
  settings.textContent = 'Detail ' + reviewedClip.detail + '/100 · ' +
    (reviewedClip.motion === 'demo' ? 'Capture demonstration changes' : 'Summarize movement') +
    ' · Scan interval ' + reviewedClip.interval + ' s';
  const coverage = document.createElement('p');
  coverage.textContent = 'These settings and the crop apply to the full recording. Review a different clip to check another section.';
  panel.append(title, counts, settings, coverage);
}

const draft = JSON.parse(sessionStorage.getItem('avcBatchDraft') || 'null');
if (draft) { $('videos').value = draft.videos || ''; $('setupMode').value = draft.mode || 'default'; }
$('videos').oninput = () => { renderQueue(); saveDraft(); };
$('setupMode').addEventListener('change', saveDraft);
$('openPreview').onclick = event => { event.preventDefault(); reviewVideo(recordings()[0]); };
updateConfiguration();
jobs().catch(error => message(error.message, true));
const windowClient = crypto.randomUUID();
function presence(closed = false) {
  fetch('/api/window', {
    method: 'POST', keepalive: true,
    headers: {'Content-Type': 'application/json', 'X-TransVision-Token': token},
    body: JSON.stringify({client: windowClient, closed}),
  }).catch(() => {});
}
presence();
setInterval(() => presence(), 15000);
window.addEventListener('pagehide', () => presence(true));
window.addEventListener('pageshow', () => presence());
