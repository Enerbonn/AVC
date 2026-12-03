const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'web/learn.html'), 'utf8');
function element() {
  return {
    value: '', checked: false, children: [], classList: {toggle() {}},
    addEventListener() {}, focus() {}, removeAttribute() {}, append(...items) { this.children.push(...items); },
    replaceChildren(...items) { this.children = items; },
  };
}
const elements = Object.fromEntries([...html.matchAll(/\bid="([^"]+)"/g)].map(match => [match[1], element()]));
for (const [id, value] of Object.entries({provider: 'kaggle', model: 'large-v3', language: 'tl', device: 'cuda', setupMode: 'default', defaultCrop: 'auto'})) {
  elements[id].value = value;
}
elements.srt.checked = true;
elements.pdf.checked = true;
elements.visualLimit.value = '300';
const context = vm.createContext({
  document: {getElementById: id => elements[id], createElement: element},
  window: {TRANSVISION_TOKEN: 'test', addEventListener() {}},
  sessionStorage: {getItem: () => null, setItem() {}},
  crypto: {randomUUID: () => 'test'},
  Option: function (text, value) { return {textContent: text, value}; },
  fetch: async () => ({ok: true, json: async () => []}),
  setInterval() {},
});
vm.runInContext(fs.readFileSync(path.join(root, 'web/learn.js'), 'utf8'), context);
const evaluate = code => vm.runInContext(code, context);

elements.videos.value = 'one.mp4\ntwo.mp4';
let data = JSON.parse(evaluate('JSON.stringify(requestData())'));
assert.deepEqual(data.videos, ['one.mp4', 'two.mp4']);
assert.equal(data.video_settings, undefined);
assert.equal(data.settings.crop_consensus, true);
assert.equal(data.settings.crop_mode, 'auto');
assert.equal(data.settings.sensitivity, 0);
assert.equal(data.settings.preview_seconds, 0);
elements.setupMode.value = 'shared';
assert.throws(() => evaluate('requestData()'), /Review one recording/);
evaluate('reviewedClip = {video:"one.mp4", width:1920, height:1080, crop:[192,108,1536,864], detail:15, motion:"summary", interval:1};');
data = JSON.parse(evaluate('JSON.stringify(requestData())'));
assert.equal(data.video_settings.length, 2);
assert.deepEqual(data.video_settings[0].crop_fraction, [.1,.1,.8,.8]);
assert.equal(data.video_settings[1].sensitivity, 15);
elements.setupMode.value = 'default';
elements.pdf.checked = false;
elements.provider.value = 'colab';
evaluate('updateConfiguration()');
assert.match(elements.uploadStep.textContent, /\/content\/avc-input/);
console.log('Batch UI checks passed: defaults without preview, shared crop, two-video settings and full coverage.');
