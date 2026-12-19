// Runs the model off the main thread, so the page never freezes. Nothing is sent to a server.
import { AutoModelForSequenceClassification, AutoTokenizer, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';

env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = new URL('./', self.location.href).pathname; // a path: full URLs are treated as remote

const MAX_LEN = 192;      // same as in training
const MAX_WORDS = 40;     // longest message for which each word is checked
let ready;

// Same cleaning as src/preprocess.py: lower case, single spaces
const clean = (t) => t.trim().toLowerCase().split(/\s+/).join(' ');

function load() {
  ready ??= (async () => {
    const seen = {};
    const progress_callback = (p) => {
      if (p.status !== 'progress' || !p.file.endsWith('.onnx')) return;
      seen[p.file] = p.loaded;
      postMessage({ type: 'loading', loaded: p.loaded, total: p.total });
    };
    const [tok, model] = await Promise.all([
      AutoTokenizer.from_pretrained('model'),
      AutoModelForSequenceClassification.from_pretrained('model', { dtype: 'q8', device: 'wasm', progress_callback }),
    ]);
    return { tok, model };
  })();
  ready.catch(() => { ready = undefined; });
  return ready;
}

async function score(texts) {
  const { tok, model } = await load();
  const { logits } = await model(tok(texts, { padding: true, truncation: true, max_length: MAX_LEN }));
  const d = logits.data;
  return texts.map((_, i) => 1 / (1 + Math.exp(d[2 * i] - d[2 * i + 1])));
}

// One message at a time; while someone is typing, only the newest one is scored
let latest = 0, queue = Promise.resolve();

async function handle(data) {
  try {
    if (data.type === 'load') {
      await load();
      postMessage({ type: 'ready' });
      return;
    }
    if (data.live && data.id !== latest) return;
    const text = clean(data.text);
    if (data.type === 'test') {
      const { tok } = await load();
      const tokens = tok(text).input_ids.dims[1];
      const start = performance.now();
      const [value] = await score([text]);
      postMessage({ type: 'result', id: data.id, value, ms: performance.now() - start, cut: tokens > MAX_LEN });
    } else if (data.type === 'words') {
      // Leave out one word at a time; the bigger the change, the more that word mattered
      const words = text.split(' ');
      if (words.length < 2 || words.length > MAX_WORDS) return;
      const [value, ...without] = await score([text, ...words.map((_, i) => words.filter((_, j) => j !== i).join(' '))]);
      postMessage({ type: 'words', id: data.id, change: without.map((v) => value - v) });
    }
  } catch (error) {
    postMessage({ type: 'error', id: data.id, message: String(error?.message ?? error) });
  }
}

onmessage = ({ data }) => {
  if (data.live) latest = data.id;
  queue = queue.then(() => handle(data));
};
