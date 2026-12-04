set -euo pipefail

wrangler() {
  npm exec --workspace @uncertaintycat/api -- wrangler "$@"
}

is_current_main() {
  local current
  current="$(gh api "repos/$GITHUB_REPOSITORY/git/ref/heads/main" --jq .object.sha)" || exit 1
  if [[ "$current" != "$GITHUB_SHA" ]]; then
    echo "Main moved to $current. That revision has its own release."
    return 1
  fi
}

is_current_main || exit 0
for name in CLOUDFLARE_API_TOKEN CLOUDFLARE_ACCOUNT_ID BETTER_AUTH_SECRET \
  CLOUDFLARE_ACCESS_CLIENT_ID CLOUDFLARE_ACCESS_CLIENT_SECRET OPENAI_API_KEY; do
  : "${!name:?Missing production configuration}"
done
# Hash the checked-in inputs copied or used by the Linux amd64 image build.
image=uncertaintycat-compute
tag="$(git ls-tree -r "$GITHUB_SHA" -- .dockerignore LICENSE pyproject.toml uv.lock uncertaintycat_core services | sha256sum)"
tag="${tag%% *}"
images="$(wrangler containers images list --config wrangler.production.jsonc --filter "/$image$" --json)"
if jq -e --arg name "$image" --arg tag "$tag" \
  'any(.[]; .name == $name and (.tags | index($tag) != null))' <<<"$images" >/dev/null; then
  echo "Using existing compute image $tag"
else
  docker build --platform linux/amd64 --file services/compute/Dockerfile.sandbox --tag "$image:$tag" .
  wrangler containers push "$image:$tag" --config wrangler.production.jsonc
fi

export COMPUTE_IMAGE="registry.cloudflare.com/$CLOUDFLARE_ACCOUNT_ID/$image:$tag"
node .github/scripts/prepare-cloudflare-config.mjs
is_current_main || exit 0

wrangler d1 migrations apply uncertaintycat-production --remote --config wrangler.generated.jsonc
umask 077
secret_file="$(mktemp)"
trap 'rm -f "$secret_file"' EXIT
{
  printf 'BETTER_AUTH_SECRET=%s\n' "$BETTER_AUTH_SECRET"
  printf 'CLOUDFLARE_ACCESS_CLIENT_ID=%s\n' "$CLOUDFLARE_ACCESS_CLIENT_ID"
  printf 'CLOUDFLARE_ACCESS_CLIENT_SECRET=%s\n' "$CLOUDFLARE_ACCESS_CLIENT_SECRET"
  printf 'OPENAI_API_KEY=%s\n' "$OPENAI_API_KEY"
} > "$secret_file"
wrangler deploy --config wrangler.generated.jsonc --secrets-file "$secret_file"

origin=https://uncertaintycat.com
for attempt in {1..12}; do
  if curl -fsS --max-time 8 "$origin/health" | jq -e --arg sha "$GITHUB_SHA" \
    '.status == "ok" and .revision == $sha' >/dev/null; then
    test "$(curl -sS --max-time 8 -o /dev/null -w '%{http_code}' "$origin/api/v1/projects")" = 401
    curl -fsS --max-time 8 "$origin/api/v1/session" | jq -e '
      .identity.authenticated == false and .ai.provider == "openai" and .ai.configured == true' >/dev/null
    echo "Verified production revision $GITHUB_SHA"
    exit 0
  fi
  sleep 3
done
echo "Production did not report revision $GITHUB_SHA" >&2
exit 1
