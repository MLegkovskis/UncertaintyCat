import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const repositoryRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const examplesDirectory = join(repositoryRoot, "examples");
const webOutput = join(repositoryRoot, "apps", "web", "dist");
const assetsDirectory = join(webOutput, "assets");

const publicAssets = readdirSync(assetsDirectory)
  .filter((name) => name.endsWith(".js") || name.endsWith(".js.map"))
  .map((name) => ({
    name,
    content: readFileSync(join(assetsDirectory, name), "utf8"),
  }));

const homeHtml = readFileSync(join(webOutput, "home.html"), "utf8");
const shellHtml = readFileSync(join(webOutput, "index.html"), "utf8");
const plots = ["beam-exceedance.webp", "calibration-holdout.webp", "sobol-20-input.webp", "sobol-20-input-mobile.webp"];
const studies = ["beam-reliability.json", "exponential-calibration.json", "sobol-20-input.json"];
if (!homeHtml.includes('rel="canonical" href="https://uncertaintycat.com/"') ||
    !homeHtml.includes('"@type": "SoftwareApplication"') ||
    !shellHtml.includes('name="robots" content="noindex"') ||
    [...plots, ...studies].some((name) => !homeHtml.includes(`/showcase/${name}`))) {
  throw new Error("Public landing content or private shell indexing rules are missing from the build.");
}
publicAssets.push({ name: "home.html", content: homeHtml });
for (const name of studies) {
  const content = readFileSync(join(webOutput, "showcase", name), "utf8");
  const study = JSON.parse(content);
  if (study.synthetic !== true) throw new Error(`Public study must be synthetic: ${name}`);
  if (name === "sobol-20-input.json" && (study.indices.length !== 20 || study.model_evaluations !== 45_056))
    throw new Error("The public Sobol study must include all twenty estimates and its evaluation count.");
  publicAssets.push({ name, content });
}
for (const name of plots) readFileSync(join(webOutput, "showcase", name));

const leakedExamples = [];
for (const filename of readdirSync(examplesDirectory).filter((name) => name.endsWith(".py"))) {
  const source = readFileSync(join(examplesDirectory, filename), "utf8");
  const hash = createHash("sha256").update(source).digest("hex");
  const sourceMarkers = source
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length >= 48)
    .sort((left, right) => right.length - left.length)
    .slice(0, 5);
  const leakedBy = publicAssets.find(
    ({ content }) => content.includes(hash) || sourceMarkers.some((marker) => content.includes(marker)),
  );
  if (leakedBy) leakedExamples.push(`${filename} in ${leakedBy.name}`);
}

if (leakedExamples.length) {
  throw new Error(
    `Authenticated example source leaked into public web assets:\n${leakedExamples.join("\n")}`,
  );
}

console.log("Public web bundle contains no canonical authenticated example source.");
