import {build} from 'esbuild';import {spawnSync} from 'node:child_process';
await build({entryPoints:['tools/web/head-character-check.ts'],outfile:'dist/head-character-check.mjs',bundle:true,platform:'node',format:'esm',target:'node20',tsconfigRaw:{compilerOptions:{target:'ES2022'}}});process.exitCode=spawnSync(process.execPath,['dist/head-character-check.mjs'],{stdio:'inherit'}).status??1;
