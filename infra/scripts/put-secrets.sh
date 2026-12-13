#!/usr/bin/env bash
# Write the InvestIQ secrets to SSM Parameter Store as SecureString.
# Secrets never go through Terraform: a managed value would land in the state file.
# Usage: put-secrets.sh [--show-hmac]
set -euo pipefail

show_hmac=0
case "${1:-}" in
  "") ;;
  --show-hmac) show_hmac=1 ;;
  *)
    echo "usage: $0 [--show-hmac]" >&2
    exit 2
    ;;
esac

export AWS_REGION="${AWS_REGION:-eu-west-1}"
export AWS_DEFAULT_REGION="$AWS_REGION"
profile_args=()
if [[ -n "${AWS_PROFILE:-}" ]]; then
  profile_args=(--profile "$AWS_PROFILE")
fi

put() {
  # The value goes through a file:// URI on a private temp file so it never appears in argv.
  local name="$1" value="$2" tmp
  tmp="$(mktemp)"
  chmod 600 "$tmp"
  printf '%s' "$value" >"$tmp"
  if ! aws ${profile_args[@]+"${profile_args[@]}"} ssm put-parameter \
    --name "$name" --type SecureString --overwrite \
    --value "file://$tmp" >/dev/null; then
    rm -f "$tmp"
    echo "failed to write $name" >&2
    return 1
  fi
  rm -f "$tmp"
  echo "wrote $name"
}

read -rsp "Alpaca key id: " alpaca_key_id
echo
read -rsp "Alpaca secret: " alpaca_secret
echo
if [[ -z "$alpaca_key_id" || -z "$alpaca_secret" ]]; then
  echo "Alpaca key id and secret must not be empty" >&2
  exit 1
fi

hmac_in="$(openssl rand -hex 32)"
hmac_out="$(openssl rand -hex 32)"

put /investiq/alpaca/key_id "$alpaca_key_id"
put /investiq/alpaca/secret "$alpaca_secret"
put /investiq/hmac/web_to_aws "$hmac_in"
put /investiq/hmac/aws_to_web "$hmac_out"

if [[ "$show_hmac" -eq 1 ]]; then
  echo "HMAC web to AWS (Amplify secret for signing requests): $hmac_in"
  echo "HMAC AWS to web (Amplify secret for verifying events): $hmac_out"
fi
