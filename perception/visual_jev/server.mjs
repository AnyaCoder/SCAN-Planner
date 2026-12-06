import http from 'node:http';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import jpeg from 'jpeg-js';
import {loadDecisionModel} from './model.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const modelDir = process.env.VISUAL_JEV_MODEL_DIR || path.resolve(here, '../models/visual_jev_4b_onnx');
const cameraUrl = process.env.VISUAL_JEV_CAMERA_URL || 'http://127.0.0.1:8765/frame.jpg';
const port = Number(process.env.VISUAL_JEV_PORT || 8771);
const host = process.env.VISUAL_JEV_BIND || '0.0.0.0';
const threads = Number(process.env.VISUAL_JEV_THREADS || 4);
const state = {ready: false, loading: 'initializing', busy: false, backend: 'onnxruntime-node-cpu-int4', requests: 0};
let reader;
let modelStatus;
let latest = null;

export function normalizeQuestions(input) {
  if (!input || (typeof input !== 'object')) throw new Error('questions must be an array or named object');
  const entries = Array.isArray(input) ? input.map((q, i) => [q.name || `q${i}`, q]) : Object.entries(input);
  if (!entries.length || entries.length > 32) throw new Error('provide 1 to 32 questions');
  return entries.map(([name, q]) => {
    if (q.type && q.type !== 'choice') throw new Error('only choice questions are supported');
    const instruction = q.instruction || q.instructions;
    const options = q.options || (q.criteria && Object.entries(q.criteria).map(([id, description]) => description ? `${id}: ${description}` : id));
    if (typeof instruction !== 'string' || !instruction.trim()) throw new Error('question instruction is required');
    if (!Array.isArray(options) || options.length < 2 || options.length > 16 || options.some(x => typeof x !== 'string'))
      throw new Error('each question requires 2 to 16 string options');
    return {name, instruction, options};
  });
}

function send(res, status, data) {
  res.writeHead(status, {'Content-Type': 'application/json; charset=utf-8'});
  res.end(JSON.stringify(data));
}

async function body(req) {
  const chunks = []; let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > 16 * 1024 * 1024) throw new Error('request body exceeds 16 MiB');
    chunks.push(chunk);
  }
  return JSON.parse(Buffer.concat(chunks).toString('utf8'));
}

async function readImage(request) {
  let bytes;
  if (request.image_base64) bytes = Buffer.from(request.image_base64.replace(/^data:image\/jpeg;base64,/, ''), 'base64');
  else {
    const response = await fetch(cameraUrl, {signal: AbortSignal.timeout(15000)});
    if (!response.ok) throw new Error(`camera HTTP ${response.status}`);
    bytes = Buffer.from(await response.arrayBuffer());
  }
  const frame = jpeg.decode(bytes, {useTArray: true, formatAsRGBA: true});
  return {rgb: frame.data, width: frame.width, height: frame.height, channels: 4};
}

async function initialize() {
  const loaded = await loadDecisionModel({
    modelDir, threads, backend: process.env.VISUAL_JEV_TEXT_BACKEND || 'ort',
    batchSize: process.env.VISUAL_JEV_QUESTION_BATCH ? Number(process.env.VISUAL_JEV_QUESTION_BATCH) : undefined,
    onStatus: message => {state.loading = message; console.log(message);},
  });
  reader = loaded.runner;
  modelStatus = loaded.status;
  Object.assign(state, loaded.status);
  state.ready = true; state.loading = null;
  state.model = loaded.manifest.id;
  console.log(JSON.stringify({event: 'ready', ...state, host, port}));
}

const server = http.createServer(async (req, res) => {
  if (req.method === 'GET' && req.url === '/health') return send(res, 200, state);
  if (req.method === 'GET' && req.url === '/latest.json') return send(res, latest ? 200 : 404, latest || {error: 'no decisions yet'});
  if (req.method !== 'POST' || req.url !== '/decide') return send(res, 404, {error: 'use GET /health or POST /decide'});
  if (!state.ready) return send(res, 503, state);
  if (state.busy) return send(res, 409, {error: 'another decision is running'});
  let request, questions;
  try {request = await body(req); questions = normalizeQuestions(request.questions);}
  catch (error) {return send(res, 400, {error: error.message});}
  state.busy = true;
  const started = Date.now();
  try {
    const image = await readImage(request);
    const context = typeof request.state === 'string' ? request.state : JSON.stringify(request.state || '');
    const result = await reader.decide({image, questions, context});
    Object.assign(state, modelStatus);
    result.cost.backend = state.backend;
    latest = {...result, source: request.image_base64 ? 'request-image' : 'go2-front-camera',
      timestamp: new Date().toISOString(), backend: state.backend, end_to_end_ms: Date.now() - started};
    state.requests += 1; state.last_ms = latest.end_to_end_ms;
    console.log(JSON.stringify({event: 'decision', ms: latest.end_to_end_ms,
      parts: result.cost.parts, decisions: result.answers.map(x => ({name: x.name, decision: x.decision, probability: x.probability}))}));
    send(res, 200, latest);
  } catch (error) {
    console.error(error.stack || error.message);
    send(res, 500, {error: error.message});
  } finally {state.busy = false;}
});

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  server.listen(port, host, () => console.log(`Visual Jev listening on ${host}:${port}`));
  initialize().catch(error => {state.error = error.message; console.error(error.stack); process.exitCode = 1; server.close();});
  process.on('SIGTERM', () => server.close(async () => {await reader?.dispose(); process.exit(0);}));
}
