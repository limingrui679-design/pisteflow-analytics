// Confirm that the interactive chart ships with the reviewed data and working inputs.
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const read=f=>fs.readFileSync(path.join(__dirname,f),"utf8");
const site="docs/showcase/";
const page=read(site+"seasons.html");
const study=JSON.parse(read("transfer/season_points.json"));
const payload=JSON.parse(page.split('<script type="application/json" id="source">')[1].split('</script>')[0]);
assert.deepEqual(payload,study);
assert.ok(read(site+"transfer.html").includes('href="seasons.html"'));
assert.ok(page.includes('href="seasons.css"') && read(site+"seasons.css").includes("focus-visible"));
assert.ok(page.includes('src="seasons.js"'));
assert.equal([...page.matchAll(/<select[^>]*>([\s\S]*?)<\/select>/g)].reduce((n,m)=>n*(m[1].match(/<option /g)||[]).length,1),36);
assert.ok(read("transfer/SEASONS.md").includes("seasons.html"));
const view=read(site+"seasons.js");
new (require("node:vm").Script)(view);
assert.ok(view.includes("createObjectURL") && view.includes("URLSearchParams"));
console.log("36 seasons settings and embedded results match");
