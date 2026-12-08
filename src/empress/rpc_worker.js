// Persistent HELIOS JSON-RPC WebSocket worker (Node 22+, built-in WebSocket).
const readline = require('node:readline');

const url = process.argv[2];
if (!url) {
  process.stderr.write('Missing HELIOS WebSocket URL\n');
  process.exit(2);
}

const ws = new WebSocket(url);
let ready = false;
let stdinClosed = false;
const queue = [];

function sendLine(line) {
  if (!line.trim()) return;
  if (ready) {
    ws.send(line);
  } else {
    queue.push(line);
  }
}

ws.onopen = () => {
  ready = true;
  for (const item of queue) {
    ws.send(item);
  }
  queue.length = 0;
};

ws.onmessage = (event) => {
  try {
    const msg = JSON.parse(event.data);
    if (msg && msg.id !== undefined) {
      process.stdout.write(JSON.stringify(msg) + '\n');
    }
  } catch (err) {
    process.stderr.write(`Malformed message from HELIOS: ${err && err.message ? err.message : err}\n`);
  }
};

ws.onerror = (event) => {
  const errObj = event && event.error ? (event.error.stack || event.error.message || String(event.error)) : '';
  const detail = (event && event.message) || errObj || 'WebSocket error';
  process.stderr.write(`HELIOS connection failed: ${detail}\n`);
  process.exit(2);
};

ws.onclose = (event) => {
  process.stderr.write(`HELIOS WebSocket closed (code=${event.code}, reason=${event.reason || ''})\n`);
  process.exit(stdinClosed ? 0 : 3);
};

process.stdout.on('error', () => process.exit(0));

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', sendLine);
rl.on('close', () => {
  stdinClosed = true;
  if (ready) {
    try { ws.close(); } catch { process.exit(0); }
  }
});
