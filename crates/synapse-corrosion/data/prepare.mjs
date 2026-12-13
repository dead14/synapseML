// Optional regeneration only. Run from the workspace root. See README.md for attribution.
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { execFileSync, spawn } from 'node:child_process';
import { once } from 'node:events';

const inputs = [
  [1, 'c89b7558-a319-479e-ae10-c4cbba4f3e62', '68dc9b2b651f07f27b8f3a28d24f3909f74e505f9da17fa8782e750f0c3db49f'],
  [3, '9ec152be-cef0-4d3a-913d-aeec36671de0', '3622b9d5689e504bd09c3cf389e2fc2b1c638fb50d13a0b290d84f3464a2f611'],
  [5, '78c2016c-133d-4588-a6dc-bb6d189c3f1e', '2e948c8f23aa0668e57798c03e4ac9b34b617c89599631c8e93da1601d63d31c'],
  [7, 'cf4d8dd2-f84b-4205-9740-6999b0841914', '37128dfb91f40325314af71cb4e8771e76577ef3ca0f75ed5020f771b8cab462'],
];

mkdirSync('target', { recursive: true });
const joints = new Map();
for (const [year, id, digest] of inputs) {
  const file = `target/year${year}.xlsx`;
  if (!existsSync(file)) {
    const url = `https://data.mendeley.com/public-files/datasets/c2h2jf5c54/files/${id}/file_downloaded`;
    execFileSync('curl', ['-fSL', '--retry', '2', url, '-o', file], { stdio: 'inherit' });
  }
  if (createHash('sha256').update(readFileSync(file)).digest('hex') !== digest)
    throw Error(`Unexpected SHA-256 for ${file}`);

  // Stream the pinned worksheets, whose A/B/C/L/O columns are Year/GWNUM/JL.m/WT.mm/MD.mm.
  // Some other cells are absent, so read the explicit cell coordinates.
  const tar = spawn(process.platform === 'win32' ? 'tar' : 'bsdtar',
    ['-xOf', file, 'xl/worksheets/sheet1.xml'], { stdio: ['ignore', 'pipe', 'inherit'] });
  const done = once(tar, 'close');
  let tail = '', count = 0;
  for await (const chunk of tar.stdout.setEncoding('utf8')) {
    const rows = (tail + chunk).split('</row>');
    tail = rows.pop();
    for (const row of rows) {
      if (row.includes('<row r="1"')) continue;
      count++;
      const v = {};
      for (const [, col, value] of row.matchAll(/<c r="([ABCLO])\d+"[^>]*><v>([^<]+)<\/v>/g))
        v[col] = Number(value);
      const { A: run, B: key, C: length, L: wall, O: depth } = v;
      if (run !== year || !Number.isInteger(key)) throw Error(`Invalid key in ${file} row ${count + 1}`);
      if (!joints.has(key)) joints.set(key, { wall, min: length, max: length, depths: new Map() });
      const j = joints.get(key);
      if (wall !== j.wall || !(length > 0 && depth >= 0 && depth < wall)) j.invalid = true;
      j.min = Math.min(j.min, length);
      j.max = Math.max(j.max, length);
      j.depths.set(year, Math.max(depth, j.depths.get(year) ?? 0));
    }
  }
  if ((await done)[0] !== 0) throw Error(`Extraction failed for ${file}`);
  console.log(file, count, 'features');
}

const eligible = [...joints].filter(([, j]) =>
  !j.invalid && j.depths.size === 4 && j.max - j.min <= 0.15
).sort(([a], [b]) => a - b);
console.log(joints.size, 'joint IDs,', eligible.length, 'eligible');
if (eligible.length < 32) throw Error('Too few complete series');
const sample = Array.from({ length: 32 }, (_, i) => eligible[Math.floor((i + 0.5) * eligible.length / 32)]);
function csv(series) {
  const rows = ['joint_id,time_years,source,thickness_mm'];
  for (const [key, j] of series)
    for (const [year, depth] of j.depths)
      rows.push(`${key},${year - 1},ILI,${(j.wall - depth).toFixed(4)}`);
  return rows.join('\n') + '\n';
}
writeFileSync('target/ili-all.csv', csv(eligible));
writeFileSync(new URL('ili.csv', import.meta.url), csv(sample));
