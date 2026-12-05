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
  docker build --platform linux/amd64 --file services/compute/Dockerfile.sandbox \
    --build-arg "COMPUTE_IMAGE_TAG=$tag" --tag "$image:$tag" .
  docker image inspect "$image:$tag" --format 'Sandbox image size {{.Size}} bytes'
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
  if [[ -n "${COMPUTE_QUOTA_EXEMPT_OWNER_ID:-}" ]]; then
    printf 'COMPUTE_QUOTA_EXEMPT_OWNER_ID=%s\n' "$COMPUTE_QUOTA_EXEMPT_OWNER_ID"
  fi
  printf 'OPENAI_API_KEY=%s\n' "$OPENAI_API_KEY"
} > "$secret_file"
wrangler deploy --config wrangler.generated.jsonc --secrets-file "$secret_file" \
  --containers-rollout=immediate

container_api="https://api.cloudflare.com/client/v4/accounts/$CLOUDFLARE_ACCOUNT_ID/containers/applications"
container_app="$(curl -fsS --max-time 10 -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" "$container_api" |
  jq -er '.result[] | select(.name == "uncertaintycat-isolatedcomputesandbox") | .id')"
for attempt in {1..36}; do
  rollout_status="$(curl -fsS --max-time 10 -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" "$container_api/$container_app/rollouts" |
    jq -er --arg image "$COMPUTE_IMAGE" '
      .result | map(select(.target_configuration.image == $image)) | sort_by(.created_at) | last | .status // "missing"')"
  case "$rollout_status" in
    completed)
      echo "Verified completed compute image rollout $tag"
      break
      ;;
    missing)
      # A first deployment creates the application directly.
      if curl -fsS --max-time 10 -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" "$container_api/$container_app" |
        jq -e --arg image "$COMPUTE_IMAGE" '.result.version == 1 and .result.configuration.image == $image' >/dev/null; then
        rollout_status=completed
        break
      fi
      ;;
    reverted|replaced)
      echo "Compute image rollout was $rollout_status" >&2
      exit 1
      ;;
  esac
  sleep 5
done
if [[ "$rollout_status" != completed ]]; then
  echo "Production compute image rollout did not complete for $tag" >&2
  exit 1
fi

origin=https://uncertaintycat.com
for attempt in {1..12}; do
  if curl -fsS --max-time 8 "$origin/health" | jq -e --arg sha "$GITHUB_SHA" \
    '.status == "ok" and .revision == $sha' >/dev/null; then
    test "$(curl -sS --max-time 8 -o /dev/null -w '%{http_code}' "$origin/api/v1/projects")" = 401
    test "$(curl -sS --max-time 8 -o /dev/null -w '%{http_code}' "$origin/api/v1/operator/overview")" = 401
    test "$(curl -sS --max-time 8 -o /dev/null -w '%{http_code}' "$origin/api/v1/model-versions/health-check/calibration-validation")" = 401
    curl -fsS --max-time 8 "$origin/api/auth/ok" >/dev/null
    curl -fsS --max-time 8 "$origin/api/v1/session" | jq -e '
      .identity.authenticated == false and (.providers | index("cloudflare")) != null
      and .ai.provider == "openai" and .ai.configured == true' >/dev/null
    curl -fsS --max-time 8 "$origin/" | grep 'https://uncertaintycat.com/showcase/beam-exceedance.webp' >/dev/null
    curl -fsS --max-time 8 "$origin/showcase/sobol-20-input.json" | jq -e '.synthetic == true and (.indices | length) == 20' >/dev/null
    curl -fsS --max-time 8 "$origin/robots.txt" | grep -Fx "Sitemap: $origin/sitemap.xml" >/dev/null
    echo "Verified production revision $GITHUB_SHA"
    exit 0
  fi
  sleep 3
done
echo "Production did not report revision $GITHUB_SHA" >&2
exit 1
