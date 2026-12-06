import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {Tokenizer} from '@huggingface/tokenizers';
import {loadMedia} from '@s1s2/web/media';
import * as ort from 'onnxruntime-node';
import {DecisionRunner} from './decision.mjs';
import {TrtSession} from './trt_session.mjs';
import {FullGraphRunner} from './full_graph.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
let halfLookup;

function halfTable() {
  if (halfLookup) return halfLookup;
  halfLookup = new Float32Array(65536);
  for (let bits = 0; bits < 65536; ++bits) {
    const sign = bits & 32768 ? -1 : 1, exponent = bits >> 10 & 31, fraction = bits & 1023;
    halfLookup[bits] = exponent === 0 ? sign * 2 ** -14 * (fraction / 1024)
      : exponent === 31 ? fraction ? NaN : sign * Infinity
      : sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
  }
  return halfLookup;
}

export async function loadDecisionModel({
  modelDir, threads = 4, backend = 'ort', batchSize = backend.startsWith('trt') ? 4 : 1, onStatus = () => {},
}) {
  const manifest = JSON.parse(await fs.readFile(path.join(modelDir, 'manifest.json'), 'utf8'));
  const tokenizer = new Tokenizer(
    JSON.parse(await fs.readFile(path.join(modelDir, 'tokenizer.json'), 'utf8')),
    JSON.parse(await fs.readFile(path.join(modelDir, 'tokenizer_config.json'), 'utf8')));
  for (const [i, tokenId] of manifest.image.readout.tokenIds.entries()) {
    const actual = tokenizer.encode(` ${String.fromCharCode(65 + i)}`, {add_special_tokens: false}).ids;
    if (actual.length !== 1 || actual[0] !== tokenId) throw new Error('Option tokenizer does not match model manifest');
  }
  const status = {backend: 'onnxruntime-node-cpu-int4'};
  let packed = batchSize > 1;
  const cpuSession = (source, options) => ort.InferenceSession.create(source,
    {...options, intraOpNumThreads: threads, interOpNumThreads: 1});
  const trtSession = engine => TrtSession.create(path.join(modelDir, engine),
    process.env.VISUAL_JEV_TRT_PLUGIN || path.join(here, 'runtime/trt-build/libvisual_jev_trt.so'),
    path.join(here, 'trt/bridge.py'));
  const backends = {text: 'onnxruntime-cpu-int4', vision: 'onnxruntime-cpu-int4'};
  const updateBackend = () => {status.backend = `${backends.text}-text/${backends.vision}-vision`;};
  let fullSession, fullMetadata;
  if (backend === 'trt') {
    try {
      fullMetadata = JSON.parse(await fs.readFile(path.join(modelDir, 'visual_jev_q4.json'), 'utf8'));
      fullSession = await trtSession('visual_jev_q4.engine');
      status.backend = 'tensorrt-w4a16-full-graph';
      packed = false;
    } catch (error) {
      throw new Error(`Required TensorRT W4A16 full graph is unavailable: ${error.message}`);
    }
  }
  const runtime = {
    Tensor: ort.Tensor,
    InferenceSession: {create: async (source, options) => {
      if (fullSession) {
        let session;
        return {run: async feeds => {session ??= cpuSession(source, options); return (await session).run(feeds);},
          release: async () => {if (session) await (await session).release();}};
      }
      if (backend.startsWith('trt') && source.endsWith('/text.onnx')) {
        try {
          const session = await trtSession('text_native_fp16.engine');
          backends.text = 'tensorrt-native-fp16'; updateBackend();
          packed = true;
          return session;
        } catch (error) {status.trt_error = error.message; onStatus(`TensorRT initialization failed: ${error.message}; loading CPU`);}
      }
      if (backend.startsWith('trt') && source.endsWith('/vision.onnx')) {
        try {
          const metadata = JSON.parse(await fs.readFile(path.join(modelDir, 'vision_native_fp16.json'), 'utf8'));
          const session = await trtSession('vision_native_fp16.engine');
          let cpu;
          backends.vision = 'tensorrt-native-fp16'; updateBackend();
          return {
            run: async feeds => {
              const grid = Array.from(feeds.image_grid_thw.data, Number);
              if (grid.length === metadata.grid.length && grid.every((value, i) => value === metadata.grid[i])) {
                backends.vision = 'tensorrt-native-fp16'; updateBackend();
                return session.run(Object.fromEntries(session.inputNames.map(name => [name, feeds[name]])));
              }
              cpu ??= cpuSession(source, options);
              backends.vision = 'onnxruntime-cpu-int4'; updateBackend();
              return (await cpu).run(feeds);
            },
            release: async () => {await session.release(); if (cpu) await (await cpu).release();},
          };
        } catch (error) {status.vision_trt_error = error.message; onStatus(`TensorRT vision initialization failed: ${error.message}; loading CPU`);}
      }
      const graph = source.endsWith('/text.onnx') && batchSize > 1
        ? path.join(modelDir, 'text_cpu_batched.onnx') : source;
      return cpuSession(graph, options);
    }},
  };
  const model = await loadMedia({manifest, modality: 'image', device: 'cpu', modules: {ort: runtime},
    tokenizer: {encode: text => tokenizer.encode(text, {add_special_tokens: false}).ids,
      decode: ids => tokenizer.decode(ids)}, localDirs: {[manifest.repo]: modelDir}, onStatus});
  // Every half value is exactly representable in float. Reuse its decoded value
  // rather than recomputing a power for every embedding element on every frame.
  const lookup = halfTable();
  model.embed = async ids => {
    const half = await model.table.rows(ids), values = new Float32Array(half.length);
    for (let i = 0; i < half.length; ++i) values[i] = lookup[half[i]];
    return values;
  };
  const fallback = new DecisionRunner(model, {batchSize: fullSession ? 1 : batchSize, packed});
  const runner = fullSession ? new FullGraphRunner(model, fullSession, fullMetadata.grid, fallback, status) : fallback;
  return {runner, model, manifest, status};
}
