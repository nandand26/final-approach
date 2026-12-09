#!/bin/sh
# Container start-up for FinalApproach.
#
# 1. Writes .streamlit/secrets.toml with the [auth] block that st.login() reads,
#    from APP_BASE_URL, AUTH_COOKIE_SECRET, GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET
#    and optional GOOGLE_SERVER_METADATA_URL.
#      - all four set: write the file (replaces any old one).
#      - some set:     stop with an error naming the missing ones.
#      - none set:     keep an existing file untouched (local dev), else warn.
# 2. Starts Streamlit on 0.0.0.0:${PORT:-8501}. If arguments are given, runs
#    those instead (tests use this to check step 1 alone).
#
# STREAMLIT_SECRETS_FILE overrides where the file is written (tests use a temp dir).
set -eu

APP_DIR="$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)"
SECRETS_FILE="${STREAMLIT_SECRETS_FILE:-$APP_DIR/.streamlit/secrets.toml}"
METADATA_URL="${GOOGLE_SERVER_METADATA_URL:-https://accounts.google.com/.well-known/openid-configuration}"

# TOML basic string: escape backslash and double quote.
toml_escape() {
    printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g'
}

set_count=0
missing=""
for name in APP_BASE_URL AUTH_COOKIE_SECRET GOOGLE_CLIENT_ID GOOGLE_CLIENT_SECRET; do
    eval "value=\${$name:-}"
    if [ -n "$value" ]; then
        set_count=$((set_count + 1))
    else
        missing="$missing $name"
    fi
done

if [ "$set_count" -eq 4 ]; then
    case "$APP_BASE_URL" in
        http://*|https://*) ;;
        *)
            echo "entrypoint: ERROR: APP_BASE_URL must start with https:// (or http://)." >&2
            exit 1
            ;;
    esac
    base_url="${APP_BASE_URL%/}"
    mkdir -p "$(dirname -- "$SECRETS_FILE")"
    tmp_file="$SECRETS_FILE.tmp.$$"
    umask 077
    cat > "$tmp_file" <<EOF
# Written by scripts/entrypoint.sh at container start. Do not commit.
[auth]
redirect_uri = "$(toml_escape "$base_url")/oauth2callback"
cookie_secret = "$(toml_escape "$AUTH_COOKIE_SECRET")"
client_id = "$(toml_escape "$GOOGLE_CLIENT_ID")"
client_secret = "$(toml_escape "$GOOGLE_CLIENT_SECRET")"
server_metadata_url = "$(toml_escape "$METADATA_URL")"
EOF
    mv "$tmp_file" "$SECRETS_FILE"
    echo "entrypoint: wrote [auth] block to $SECRETS_FILE (redirect_uri $base_url/oauth2callback)"
elif [ "$set_count" -gt 0 ]; then
    echo "entrypoint: ERROR: auth env vars incomplete. Missing:$missing" >&2
    exit 1
elif [ -f "$SECRETS_FILE" ]; then
    echo "entrypoint: auth env vars not set; keeping existing $SECRETS_FILE"
else
    echo "entrypoint: WARNING: no auth env vars and no $SECRETS_FILE; Google login will fail." >&2
fi

if [ -z "${REDIS_URL:-}" ]; then
    echo "entrypoint: WARNING: REDIS_URL is not set. With RATE_LIMIT_REQUIRE_REDIS=true every turn is blocked." >&2
fi

if [ "$#" -gt 0 ]; then
    exec "$@"
fi

cd "$APP_DIR"
exec streamlit run app.py \
    --server.address=0.0.0.0 \
    --server.port="${PORT:-8501}" \
    --server.headless=true \
    --server.fileWatcherType=none \
    --server.runOnSave=false \
    --browser.gatherUsageStats=false
