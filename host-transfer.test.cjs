// Ensure that the public page is built from the matching release, even offline.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const read = file => fs.readFileSync(path.join(__dirname,file),'utf8');
const source = JSON.parse(read('transfer/hosts.json'));
const payload = source.panels;
const script = read('docs/showcase/host-transfer.js');
const markup = read('docs/showcase/transfer.html');
assert.deepEqual(JSON.parse(script.split('const data = ')[1].split(';')[0]),payload);
assert.equal(markup.split('id="host-transfer"').length,2);
assert.ok(markup.includes('src="host-transfer.js"'));
assert.ok(fs.existsSync(path.join(__dirname,'transfer/HOSTS.md')));
