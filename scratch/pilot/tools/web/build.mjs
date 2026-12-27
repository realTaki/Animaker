import { build } from "esbuild";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { join } from "node:path";
import { spawnSync } from "node:child_process";

const repo = fileURLToPath(new URL("../../../../", import.meta.url));
const stageFlag = process.argv[2];
const legacy = ["--fixed","--portable","--export"].includes(stageFlag);
const out = process.env.ANIMAKER_PILOT_BUILD_DIR || join(repo, legacy ? "dist/pilot/legacy" : "dist/pilot");
if (legacy) process.env.ANIMAKER_PILOT_BUILD_DIR=out;
await mkdir(out, { recursive: true });
const plugins = [
    {
        name: "standalone-host",
        setup(ctx) {
            for (const [filter, file] of [
                [/^clay$/, "scratch/pilot/preview/compat.ts"],
                [/^clay\/modeling$/, "base/web/modeling.ts"],
                [/^\.\/shader-host$/, "base/web/shader-host.ts"],
            ])
                ctx.onResolve({ filter }, () => ({ path: join(repo, file) }));
        },
    },
];
const opts = {
    absWorkingDir: repo,
    bundle: true,
    plugins,
    loader: { ".png": "dataurl" },
    tsconfigRaw: { compilerOptions: { target: "ES2022" } },
    logLevel: "warning",
};
const cli = process.argv[2];
if (cli === "--export" || cli === "--portable" || cli === "--fixed" || cli === "--test") {
    const entry = cli === "--test" ? "check" : "export",
        js = join(out, entry + ".mjs");
    await build({
        ...opts,
        entryPoints: [`scratch/pilot/tools/web/${entry}.ts`],
        outfile: js,
        platform: "node",
        target: "node20",
        format: "esm",
    });
    const task = spawnSync(process.execPath, [js, cli], { stdio: "inherit", cwd: repo });
    process.exitCode = task.status ?? 1;
} else {
    const result = await build({
        ...opts,
        entryPoints: ["scratch/pilot/preview/viewer.ts"],
        format: "iife",
        target: "es2020",
        minify: true,
        legalComments: "inline",
        write: false,
    });
    const html = await readFile(join(repo, "scratch/pilot/preview/index.html"), "utf8");
    const licenses = await Promise.all(
        [
            "LICENSE",
            "node_modules/three/LICENSE",
            "node_modules/three-bvh-csg/LICENSE",
            "node_modules/three-mesh-bvh/LICENSE",
        ].map(async (path) => path + "\n" + (await readFile(join(repo, path), "utf8"))),
    );
    await writeFile(
        join(out, "anime-pilot.html"),
        html
            .replace(
                "<!-- licenses -->",
                () => "<pre>" + licenses.join("\n\n").replaceAll("&", "&amp;").replaceAll("<", "&lt;") + "</pre>",
            )
            .replace(
                "<!-- bundle -->",
                () => "<script>" + result.outputFiles[0].text.replace(/<\/script/gi, "<\\/script") + "</script>",
            ),
    );
    console.log("Open dist/pilot/anime-pilot.html directly. No server or external requests.");
}
