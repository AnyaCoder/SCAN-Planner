import {
  mropePositions, nextPosition, optionScores, prefixText, prepareImage,
  rgbaToRgb, suffixText,
} from '@s1s2/web/media';

const cacheName = (pattern, layer) => pattern.replace('%d', String(layer));

function answer(question, hidden, model) {
  const scores = optionScores(hidden, model.rows, question.options.length, model.spec.readout.temperature);
  return {
    name: question.name, modality: 'image', task: 'choice', available: true, path: 's1',
    decision: question.options[scores.choice], choice: scores.choice,
    probability: scores.probabilities[scores.choice], probabilities: scores.probabilities,
    logits: scores.logits, margin: scores.margin, rawMargin: scores.rawMargin,
    options: question.options,
  };
}

// Reuse the pinned SDK's preprocessing, embedding, M-RoPE and readout. Batch
// independent question suffixes without padding; branch masks isolate them.
export class DecisionRunner {
  constructor(model, {batchSize = 4, packed = true} = {}) {
    if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 32)
      throw new Error('batchSize must be an integer from 1 to 32');
    this.model = model;
    this.batchSize = batchSize;
    this.packed = packed;
  }

  async encode(image, context) {
    const m = this.model, spec = m.spec, H = spec.text.model.hidden;
    const rgb = image.channels === 4 ? rgbaToRgb(image.rgb) : image.rgb;
    const pp = spec.preprocess;
    const start = performance.now();
    const prep = prepareImage(rgb, image.height, image.width, pp);
    const preprocessMs = performance.now() - start;
    const inputs = {
      [spec.vision.inputs.pixelValues]: m.tensor(prep.pixelValues, [prep.rows, prep.dim]),
      [spec.vision.inputs.grid]: new m.ort.Tensor('int64', BigInt64Array.from(prep.grid, BigInt), [1, 3]),
    };
    const visionStart = performance.now();
    const outputs = await m.vision.run(inputs);
    try {
      const features = await m.toF32(outputs[spec.vision.outputs.features]);
      const deepstack = await Promise.all(spec.vision.outputs.deepstack.map(name => m.toF32(outputs[name])));
      if (features.length !== prep.mergedTokens * H) throw new Error('Unexpected image feature dimensions');
      const ids = m.tok.encode(prefixText(context, prep.mergedTokens));
      const imagePositions = ids.map(id => id === spec.prompt.imagePad);
      if (imagePositions.filter(Boolean).length !== prep.mergedTokens) throw new Error('Image token count mismatch');
      // Image slots receive visual features directly; loading their placeholder
      // token embedding would immediately overwrite most rows of this prefix.
      const textIds = ids.filter((_, i) => !imagePositions[i]);
      const textEmbeds = await m.embed(textIds);
      const embeds = new Float32Array(ids.length * H), stacks = deepstack.map(() => new Float32Array(ids.length * H));
      let textRow = 0;
      for (let i = 0; i < ids.length; ++i) if (!imagePositions[i]) {
        embeds.set(textEmbeds.subarray(textRow * H, (textRow + 1) * H), i * H);
        ++textRow;
      }
      let row = 0;
      for (let i = 0; i < ids.length; ++i) if (imagePositions[i]) {
        embeds.set(features.subarray(row * H, (row + 1) * H), i * H);
        deepstack.forEach((values, d) => stacks[d].set(values.subarray(row * H, (row + 1) * H), i * H));
        ++row;
      }
      return {prep, embeds, stacks, positions: mropePositions(imagePositions, prep.grid, pp.mergeSize),
        length: ids.length, preprocessMs, visionMs: performance.now() - visionStart};
    } finally {for (const tensor of Object.values(outputs)) tensor.dispose?.();}
  }

  async prefill(encoded) {
    const m = this.model, spec = m.spec.text, {hidden: H, kvHeads, headDim, layers} = spec.model;
    const S = encoded.length, T = m.ort.Tensor;
    const feeds = {
      [spec.inputs.embeds]: m.tensor(encoded.embeds, [1, S, H]),
      [spec.inputs.attentionMask]: new T('int64', new BigInt64Array(S).fill(1n), [1, S]),
      [spec.inputs.positionIds]: new T('int64', BigInt64Array.from(encoded.positions.flatMap(values => Array.from(values)), BigInt), [3, 1, S]),
    };
    spec.inputs.deepstack.forEach((name, d) => {feeds[name] = m.tensor(encoded.stacks[d], [1, S, H]);});
    if (this.packed) feeds.branch_ids = new T('int32', new Int32Array(S), [1, S]);
    const fetches = [];
    for (let l = 0; l < layers; ++l) for (const kind of ['Key', 'Value']) {
      feeds[cacheName(spec.cache[`past${kind}`], l)] = m.tensor(new Float32Array(0), [1, kvHeads, 0, headDim]);
      fetches.push(cacheName(spec.cache[`present${kind}`], l));
    }
    return m.text.run(feeds, fetches);
  }

  async branch(questions, encoded, prefix) {
    const m = this.model, spec = m.spec.text, H = spec.model.hidden, T = m.ort.Tensor;
    const tokens = questions.map(q => m.tok.encode(suffixText(q.instruction, q.options)));
    if (!this.packed && tokens.length > 1) throw new Error('Original CPU graph accepts one cached question per pass');
    const L = tokens.reduce((sum, ids) => sum + ids.length, 0), S = encoded.length;
    const embeds = new Float32Array(L * H), positions = new BigInt64Array(3 * L);
    const branchIds = new Int32Array(L), lastRows = [], base = nextPosition(encoded.positions);
    let offset = 0;
    for (let b = 0; b < tokens.length; ++b) {
      embeds.set(await m.embed(tokens[b]), offset * H);
      branchIds.fill(b, offset, offset + tokens[b].length);
      for (let axis = 0; axis < 3; ++axis) for (let i = 0; i < tokens[b].length; ++i)
        positions[axis * L + offset + i] = BigInt(base + i);
      offset += tokens[b].length;
      lastRows.push(offset - 1);
    }
    const feeds = {
      [spec.inputs.embeds]: m.tensor(embeds, [1, L, H]),
      [spec.inputs.attentionMask]: new T('int64', new BigInt64Array(S + L).fill(1n), [1, S + L]),
      [spec.inputs.positionIds]: new T('int64', positions, [3, 1, L]),
    };
    if (this.packed) feeds.branch_ids = new T('int32', branchIds, [1, L]);
    for (const name of spec.inputs.deepstack) feeds[name] = m.tensor(new Float32Array(L * H), [1, L, H]);
    for (let l = 0; l < spec.model.layers; ++l) for (const kind of ['Key', 'Value']) {
      const source = prefix[cacheName(spec.cache[`present${kind}`], l)];
      feeds[cacheName(spec.cache[`past${kind}`], l)] = source;
    }
    const outputs = await m.text.run(feeds, [spec.output.hidden]);
    try {
      const hidden = await m.toF32(outputs[spec.output.hidden]);
      return questions.map((q, b) => {
        const last = lastRows[b] * H;
        return answer(q, hidden.subarray(last, last + H), m);
      });
    } finally {for (const tensor of Object.values(outputs)) tensor.dispose?.();}
  }

  async decide({image, questions, context = ''}) {
    const start = performance.now(), encoded = await this.encode(image, context);
    const prefixStart = performance.now(), prefix = await this.prefill(encoded);
    const prefixMs = performance.now() - prefixStart, branchStart = performance.now(), answers = [];
    try {
      for (let i = 0; i < questions.length; i += this.batchSize)
        answers.push(...await this.branch(questions.slice(i, i + this.batchSize), encoded, prefix));
      return {answers, cost: {
        ms: performance.now() - start,
        parts: {preprocess: encoded.preprocessMs, vision: encoded.visionMs, prefix: prefixMs, branches: performance.now() - branchStart},
        passes: 2 + Math.ceil(questions.length / this.batchSize), question_batch_size: this.batchSize,
        imageTokens: encoded.prep.mergedTokens, grid: encoded.prep.grid, resized: encoded.prep.resized,
      }};
    } finally {for (const tensor of Object.values(prefix)) tensor.dispose?.();}
  }

  async dispose() {await this.model.dispose();}
}
