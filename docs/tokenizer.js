// Runs the Hindi-Hinglish BPE tokenizer (32K vocabulary, Metaspace, byte fallback) in the browser.
// tokenizer.json holds one record per line: [character, id] or, in merge order, [left, right, id].
function makeTokenizer(rows) {
  const chars = new Map(), ranks = new Map(), ids = new Map();
  for (const r of rows) {
    if (r.length === 2) { chars.set(r[0], r[1]); ids.set(r[0], r[1]); }
    else { ranks.set(r[0] + ' ' + r[1], ranks.size); ids.set(r[0] + r[1], r[2]); }
  }
  const utf8 = new TextEncoder(), cache = new Map();

  function piece(text) {
    if (cache.has(text)) return cache.get(text);
    // Characters outside the vocabulary become raw bytes, so nothing is ever unknown.
    let parts = [];
    for (const c of text) {
      if (chars.has(c)) parts.push({ t: c, id: chars.get(c) });
      else for (const b of utf8.encode(c)) parts.push({ t: '', byte: b, id: 4 + b });
    }
    for (;;) {
      let best = Infinity, at = -1;
      for (let i = 0; i < parts.length - 1; i++) {
        if ('byte' in parts[i] || 'byte' in parts[i + 1]) continue;
        const r = ranks.get(parts[i].t + ' ' + parts[i + 1].t);
        if (r !== undefined && r < best) { best = r; at = i; }
      }
      if (at < 0) break;
      const t = parts[at].t + parts[at + 1].t;
      parts.splice(at, 2, { t, id: ids.get(t) });
    }
    if (cache.size < 20000) cache.set(text, parts);
    return parts;
  }

  return {
    // Spaces become a marker that starts the next piece; each piece is merged on its own.
    encode: text => (text.replaceAll(' ', '\u2581').match(/\u2581[^\u2581]*|[^\u2581]+/gu) || []).flatMap(piece),
    decode(tokens) {
      const bytes = [];
      for (const k of tokens) 'byte' in k ? bytes.push(k.byte) : bytes.push(...utf8.encode(k.t));
      return new TextDecoder('utf-8', { ignoreBOM: true }).decode(new Uint8Array(bytes)).replaceAll('\u2581', ' ');
    }
  };
}
if (typeof module !== 'undefined') module.exports = makeTokenizer;
