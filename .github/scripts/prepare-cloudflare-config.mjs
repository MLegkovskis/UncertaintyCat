import { readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";

const databaseId = process.env.CLOUDFLARE_D1_DATABASE_ID?.trim();
if (!databaseId || !/^[0-9a-f-]{36}$/i.test(databaseId)) {
  throw new Error(
    "CLOUDFLARE_D1_DATABASE_ID must be a valid D1 database UUID.",
  );
}
const aiProvider = (process.env.AI_PROVIDER?.trim().toLowerCase() || "groq");
if (!["groq", "cloudflare"].includes(aiProvider)) {
  throw new Error("AI_PROVIDER must be either 'groq' or 'cloudflare'.");
}

const source = resolve("apps/api/wrangler.production.jsonc");
const target = resolve("apps/api/wrangler.generated.jsonc");
const sourceText = await readFile(source, "utf8");
const config = JSON.parse(sourceText.replace(/,\s*([}\]])/g, "$1"));
config.d1_databases[0].database_id = databaseId;
config.vars.AI_PROVIDER = aiProvider;
if (process.env.GITHUB_SHA) config.vars.RELEASE_SHA = process.env.GITHUB_SHA;
if (process.env.COMPUTE_IMAGE) {
  config.containers[0].image = process.env.COMPUTE_IMAGE;
  delete config.containers[0].image_build_context;
}
await writeFile(target, `${JSON.stringify(config, null, 2)}\n`, {
  mode: 0o600,
});
console.log(
  `Prepared production Wrangler configuration with D1 and AI provider '${aiProvider}'.`,
);
