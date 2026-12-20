#!/usr/bin/env bash
# ==============================================================================
# Idempotent OpenJDK 17/21 + Joern CLI installer for Google Colab (Linux x86_64)
# ==============================================================================
set -euo pipefail

JOERN_INSTALL_DIR="${JOERN_INSTALL_DIR:-/opt/joern}"

echo "[1/3] Checking Java (JDK 17/21)..."
if command -v java >/dev/null 2>&1; then
  JAVA_VER=$(java -version 2>&1 | head -n 1 || true)
  echo "  Found existing Java: ${JAVA_VER}"
else
  JAVA_VER=""
fi

if ! echo "${JAVA_VER}" | grep -qE '"(17|21)\.'; then
  echo "  Installing OpenJDK 17 headless..."
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openjdk-17-jdk-headless unzip curl jq >/dev/null
  # Set Java 17 as default if update-alternatives has it
  if [ -d /usr/lib/jvm/java-17-openjdk-amd64 ]; then
    export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
    update-alternatives --set java "${JAVA_HOME}/bin/java" >/dev/null 2>&1 || true
    update-alternatives --set javac "${JAVA_HOME}/bin/javac" >/dev/null 2>&1 || true
  fi
fi

java -version 2>&1 | head -n 2

echo "[2/3] Checking Joern CLI..."
if [ -x "${JOERN_INSTALL_DIR}/joern-cli/joern" ] && [ -x "${JOERN_INSTALL_DIR}/joern-cli/c2cpg.sh" ]; then
  echo "  Joern already installed at ${JOERN_INSTALL_DIR}/joern-cli"
else
  mkdir -p "${JOERN_INSTALL_DIR}"
  TMP_ZIP="/tmp/joern-cli.zip"
  rm -f "${TMP_ZIP}"

  # Try direct platform-specific latest release URL first, then legacy joern-cli.zip, then installer script
  DOWNLOAD_URL=$(curl -fsSL "https://api.github.com/repos/joernio/joern/releases/latest" \
    | python3 -c "
import json, sys
data = json.load(sys.stdin)
assets = {a['name']: a['browser_download_url'] for a in data.get('assets', [])}
for candidate in ['joern-cli-linux-x86_64.zip', 'joern-cli.zip']:
    if candidate in assets:
        print(assets[candidate])
        break
" 2>/dev/null || true)

  if [ -n "${DOWNLOAD_URL}" ]; then
    echo "  Downloading Joern from: ${DOWNLOAD_URL}"
    curl -fL --retry 3 --retry-delay 3 -o "${TMP_ZIP}" "${DOWNLOAD_URL}"
    rm -rf "${JOERN_INSTALL_DIR}/joern-cli"
    unzip -q -o "${TMP_ZIP}" -d "${JOERN_INSTALL_DIR}"
    rm -f "${TMP_ZIP}"
    # Some archives extract straight into bin/ instead of joern-cli/
    if [ ! -d "${JOERN_INSTALL_DIR}/joern-cli" ] && [ -x "${JOERN_INSTALL_DIR}/joern" ]; then
      mkdir -p "${JOERN_INSTALL_DIR}/joern-cli"
      mv "${JOERN_INSTALL_DIR}"/* "${JOERN_INSTALL_DIR}/joern-cli/" 2>/dev/null || true
    fi
  else
    echo "  Falling back to official joern-install.sh..."
    curl -fL "https://github.com/joernio/joern/releases/latest/download/joern-install.sh" -o /tmp/joern-install.sh
    chmod +x /tmp/joern-install.sh
    /tmp/joern-install.sh --install-dir="${JOERN_INSTALL_DIR}/joern-cli" --without-plugins || \
      /tmp/joern-install.sh --install-dir="${JOERN_INSTALL_DIR}/joern-cli"
    rm -f /tmp/joern-install.sh
  fi
fi

# Symlink binaries to /usr/local/bin for convenient PATH access
for bin in joern c2cpg.sh joern-parse joern-export; do
  if [ -x "${JOERN_INSTALL_DIR}/joern-cli/${bin}" ]; then
    ln -sf "${JOERN_INSTALL_DIR}/joern-cli/${bin}" "/usr/local/bin/${bin}"
  fi
done

echo "[3/3] Verifying Joern installation..."
which joern
which c2cpg.sh || which joern-parse
joern --help 2>&1 | head -n 5 || true
echo "[OK] Joern + JDK ready!"
