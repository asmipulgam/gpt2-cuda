#!/bin/bash
# Runs `terraform apply` with the Modal token taken from the clipboard (macOS).
# The token is never printed, and the clipboard is cleared afterwards.
set -euo pipefail
cd "$(dirname "$0")"

echo "1. In Modal, open API tokens and create a new token."
echo "2. Copy the whole line that starts with: modal token set"
read -r -p "3. Come back here and press Enter. "

copied=$(pbpaste)
id=$(grep -oE 'ak-[A-Za-z0-9]+' <<<"$copied" | head -1 || true)
secret=$(grep -oE 'as-[A-Za-z0-9]+' <<<"$copied" | head -1 || true)
[ -n "$id" ] && echo "Token ID: found" || echo "Token ID: NOT found (starts with ak-)"
[ -n "$secret" ] && echo "Token secret: found" || echo "Token secret: NOT found (starts with as-)"
if [ -z "$id" ] || [ -z "$secret" ]; then
    echo "Copy the whole line from Modal, then run ./apply.sh again. Nothing was changed."
    exit 1
fi
pbcopy </dev/null

export TF_VAR_modal_token_id="$id" TF_VAR_modal_token_secret="$secret"
terraform init -input=false >/dev/null
terraform apply
