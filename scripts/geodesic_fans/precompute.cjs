'use strict';
// Used only by bundle.py --precompute. No query or scores are cached.
const geo = require('./geometry.js');
const {makeBank} = require('./matching.js');
const target = geo.fromBase64(JSON.parse(require('node:fs').readFileSync(0,'utf8')));
const n=32, m=16, pct=20;
const bank=makeBank(target,n,m,pct);
for(let id=0;id<target.v.length;id++) bank.trace(geo,id);
process.stdout.write(JSON.stringify({n,m,pct,data:Buffer.from(bank.pack()).toString('base64')}));
