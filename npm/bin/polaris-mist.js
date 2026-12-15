#!/usr/bin/env node
/**
 * `npx polaris-mist` universal launcher:
 * Delegates directly to `~/.local/bin/polaris-mist` if installed, or runs the official
 * https://getpolaris.us/mist.sh bootstrapper first.
 */
const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const localBin = path.join(os.homedir(), '.local', 'bin', 'polaris-mist');
const args = process.argv.slice(2);

if (!fs.existsSync(localBin)) {
  console.log('≋ Polaris-Mist CLI not found locally — bootstrapping via https://getpolaris.us/mist.sh ...');
  const boot = spawnSync('sh', ['-c', 'curl -fsSL https://getpolaris.us/mist.sh | sh'], { stdio: 'inherit' });
  if (boot.status !== 0) process.exit(boot.status || 1);
  if (args.length === 0) process.exit(0);
}

const res = spawnSync(localBin, args.length ? args : ['status'], { stdio: 'inherit' });
process.exit(res.status || 0);
