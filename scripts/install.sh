#!/bin/sh
set -e

# Configuration
OWNER="brunobasto" # Update this to your GitHub username/org
REPO="zift"
BINARY_NAME="zift"
GITHUB_URL="https://github.com/$OWNER/$REPO"

# Colors for output
info() { echo "\033[1;32m[INFO]\033[0m $1"; }
error() { echo "\033[1;31m[ERROR]\033[0m $1" >&2; exit 1; }

# Detect OS and Architecture
OS=$(uname -s | tr '[:upper:]' '[:lower:]')
ARCH=$(uname -m)

case "$OS" in
  darwin)
    case "$ARCH" in
      x86_64) TARGET="x86_64-apple-darwin" ;;
      arm64)  TARGET="aarch64-apple-darwin-metal" ;;
      *) error "Unsupported architecture: $ARCH" ;;
    esac
    ;;
  linux)
    case "$ARCH" in
      x86_64)  TARGET="x86_64-unknown-linux-musl" ;;
      aarch64) TARGET="aarch64-unknown-linux-musl" ;;
      *) error "Unsupported architecture: $ARCH" ;;
    esac
    ;;
  *) error "Unsupported OS: $OS" ;;
esac

info "Detected platform: $TARGET"

# Get latest version from GitHub API
TAG=$(curl -s "https://api.github.com/repos/$OWNER/$REPO/releases/latest" | grep -o '"tag_name": "[^"]*' | cut -d'"' -f4)

if [ -z "$TAG" ]; then
    # Fallback if no release yet
    error "Could not find latest release. Please ensure a release exists on GitHub."
fi

info "Latest version: $TAG"

# Download and Install
TEMP_DIR=$(mktemp -d)
trap 'rm -rf "$TEMP_DIR"' EXIT

URL="$GITHUB_URL/releases/download/$TAG/$BINARY_NAME-$TARGET.tar.gz"
info "Downloading $URL..."
curl -L "$URL" -o "$TEMP_DIR/archive.tar.gz"

info "Extracting..."
tar -xzf "$TEMP_DIR/archive.tar.gz" -C "$TEMP_DIR"

INSTALL_DIR="/usr/local/bin"
if [ ! -w "$INSTALL_DIR" ]; then
    info "Requesting sudo permissions to install to $INSTALL_DIR..."
    sudo mv "$TEMP_DIR/$BINARY_NAME" "$INSTALL_DIR/"
else
    mv "$TEMP_DIR/$BINARY_NAME" "$INSTALL_DIR/"
fi

chmod +x "$INSTALL_DIR/$BINARY_NAME"
info "Successfully installed $BINARY_NAME to $INSTALL_DIR"
info "Run 'zift --help' to get started!"
