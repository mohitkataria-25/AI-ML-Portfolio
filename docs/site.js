{
  const $ = id => document.getElementById(id);
  const esc = s => s.replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
  const PRESETS = ['mera claim अभी तक process nahi hua 😊', 'भारत में कई भाषाएँ बोली जाती हैं।', 'yaar kal ka plan kya hai?', 'Attention is all you need'];

  // Benchmark: tokens per word, from the frozen v0.1-experimental release report.
  const BENCH = [['Native Hindi', 1.2955, 1.5820, '18.1% fewer'], ['Informal chat', 1.3223, 1.4524, '9.0% fewer'], ['Mixed script', 1.4214, 1.5257, '6.8% fewer'], ['Hinglish', 1.3939, 1.4363, '3.0% fewer'], ['Romanized Hindi', 3.1570, 2.7750, '13.8% more']];
  const bar = (name, cls, v) => `<div class="bar"><span>${name}</span><div class="track"><b class="${cls}" style="width:${v / 3.157 * 82}%"></b>${(v + 1e-9).toFixed(2)}</div></div>`;
  $('bars').innerHTML = BENCH.map(([n, a, b, d]) => `<div class="set${a > b ? ' worse' : ''}"><h4>${n}<span>${d} tokens</span></h4>${bar('Mine', 'm', a)}${bar('XLM-R', 'x', b)}</div>`).join('');

  // Recorded output of the support agent's rule-based mode on its own sample orders.
  const RUNS = [
    { say: 'mera order ORD-1002 abhi tak nahi aaya', saw: 'Hinglish, order status, ORD-1002', tool: 'order_status', got: 'status: delayed\nexpected_delivery: 2026-07-16\ndelay_reason: weather disruption', then: 'Answer with the facts', reply: 'Aapka order ORD-1002 weather disruption ki wajah se delay ho gaya hai aur ab July 16, 2026 tak aane ki ummeed hai.' },
    { say: 'Can I get a refund for ORD-1003?', saw: 'English, refund, ORD-1003', tool: 'refund_eligibility', got: 'eligible: false\nreason: return_window_expired', then: 'Answer with the facts', reply: 'Your order ORD-1003 is not eligible for a refund because the return window has expired.' },
    { say: 'mera order ORD-9999 kaha hai?', saw: 'Hinglish, order status, ORD-9999', tool: 'order_status', got: "error: No order found with id 'ORD-9999'", then: 'Hand over to a person', reply: 'Mujhe woh order nahi mila. Main isse further support ke liye escalate kar raha hoon.' },
    { say: 'mera refund nahi aaya, human agent se baat karni hai', saw: 'Hinglish, wants a person', tool: 'create_escalation_ticket', got: 'ticket_id: ESC-6729\nstatus: created', then: 'Hand over to a person', reply: 'Main aapko ek support agent se connect kar raha/rahi hoon. Aapka ticket ID ESC-6729 hai.' }
  ];
  const play = n => {
    const r = RUNS[n];
    $('trace').innerHTML = [['said', esc(r.say)], ['c4', `<b>Understood</b>${esc(r.saw)}`], ['c0', `<b>Used a tool</b><code>${esc(r.tool)}\n${esc(r.got)}</code>`], [r.then[0] === 'H' ? 'c2' : 'c3', `<b>Decided</b>${r.then}`], ['reply', esc(r.reply)]]
      .map(([c, h], i) => `<div class="${c}" style="animation-delay:${i * .25}s">${h}</div>`).join('');
    RUNS.forEach((_, i) => $('run' + i).setAttribute('aria-pressed', String(i === n)));
  };
  $('runs').innerHTML = RUNS.map((r, i) => `<button type="button" id="run${i}">${esc(r.say)}</button>`).join('');
  RUNS.forEach((_, i) => $('run' + i).addEventListener('click', () => play(i)));
  play(0);

  const text = $('text');
  $('presets').innerHTML = PRESETS.map((p, i) => `<button type="button" id="preset${i}">${esc(p)}</button>`).join('');
  PRESETS.forEach((p, i) => $('preset' + i).addEventListener('click', () => { text.value = p; draw(); }));
  const save = v => { try { sessionStorage.setItem('text', v); } catch {} };
  try { text.value = sessionStorage.getItem('text') ?? text.value; } catch {}

  let tk = null;
  const show = k => 'byte' in k ? `0x${k.byte.toString(16).toUpperCase().padStart(2, '0')}` : k.t.replace('\u2581', '') || '␣';
  function draw() {
    save(text.value);
    if (!tk) return;
    const toks = tk.encode(text.value), words = (text.value.match(/\S+/g) || []).length;
    $('out').innerHTML = toks.map((k, i) => `<span class="tok c${i % 5}">${esc(show(k))}<i>${k.id}</i></span>`).join('');
    [toks.length, words, words ? (toks.length / words).toFixed(2) : '0'].forEach((v, i) => $('stats').querySelectorAll('dd')[i].textContent = v);
    $('status').textContent = tk.decode(toks) === text.value ? 'The numbers are token ids. Decoding them gives back exactly what you typed.' : 'The numbers are token ids.';
  }
  text.addEventListener('input', draw);

  // Page view: every sentence on the page, split by the same tokenizer.
  const view = $('view');
  let undo = null;
  view.addEventListener('click', () => {
    if (undo) { undo.forEach(([span, node]) => span.replaceWith(node)); undo = null; }
    else {
      undo = [];
      let n = 0;
      const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, {
        acceptNode: x => x.data.trim() && !x.parentElement.closest('header,.tiles,#out,#stats,#status,#trace,button,label,textarea,script,.skip') ? 1 : 2 });
      const nodes = [];
      while (walk.nextNode()) nodes.push(walk.currentNode);
      for (const node of nodes) {
        const wrap = document.createElement('span');
        for (const k of tk.encode(node.data.replace(/\s+/g, ' '))) {
          const s = document.createElement('span');
          s.className = 'seen c' + n++ % 5;
          s.textContent = tk.decode([k]);
          wrap.append(s);
        }
        node.replaceWith(wrap);
        undo.push([wrap, node]);
      }
      view.textContent = `${n.toLocaleString('en')} tokens. Back to normal`;
    }
    if (!undo) view.textContent = 'View page as tokens';
    view.setAttribute('aria-pressed', String(!!undo));
  });

  (async () => {
    try {
      const res = await fetch('tokenizer.json');
      if (!res.ok) throw new Error(res.status);
      const reader = res.body.getReader(), dec = new TextDecoder();
      let json = '', got = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        json += dec.decode(value, { stream: true });
        got += value.length;
        $('status').textContent = `Loading the 32,000-token vocabulary: ${Math.round(got / 1024)} KB`;
      }
      tk = makeTokenizer(JSON.parse(json + dec.decode()));
      view.disabled = false;
      draw();
    } catch {
      $('status').textContent = 'The tokenizer could not load. Reload the page to try again.';
    }
  })();
}
