#!/usr/bin/env bash
set -euo pipefail

# 1. Install C++ FASTER interop and benchmark system dependencies on Debian/Ubuntu hosts.
if command -v apt-get >/dev/null 2>&1 && ! dpkg -s g++ libaio-dev uuid-dev libtbb-dev >/dev/null 2>&1; then
  if [ "$(id -u)" -eq 0 ]; then
    DEBIAN_FRONTEND=noninteractive apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends g++ libaio-dev uuid-dev libtbb-dev
  elif command -v sudo >/dev/null 2>&1; then
    sudo DEBIAN_FRONTEND=noninteractive apt-get update
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends g++ libaio-dev uuid-dev libtbb-dev
  fi
fi

# 2. Ensure Rust 1.98.1 and required components (matching rust-toolchain.toml) are installed.
if ! command -v rustup >/dev/null 2>&1 && [ -x "$HOME/.cargo/bin/rustup" ]; then
  export PATH="$HOME/.cargo/bin:$PATH"
fi
if ! command -v rustup >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.98.1
  export PATH="$HOME/.cargo/bin:$PATH"
fi
rustup toolchain install 1.98.1 --profile minimal --component rustfmt,clippy,llvm-tools-preview

# 3. Check out pinned upstream microsoft/FASTER reference commit for C++ interop tests.
FASTER_COMMIT="321d872eabda6a0345c8bd76419f89723ed864ae"
FASTER_DIR="$HOME/.cache/rasterkv/upstream-faster"
if [ "$(git -C "$FASTER_DIR" rev-parse HEAD 2>/dev/null || true)" != "$FASTER_COMMIT" ]; then
  rm -rf "$FASTER_DIR"
  mkdir -p "$FASTER_DIR"
  git init -q "$FASTER_DIR"
  git -C "$FASTER_DIR" remote add origin https://github.com/microsoft/FASTER.git
  git -C "$FASTER_DIR" fetch -q --depth 1 origin "$FASTER_COMMIT"
  git -C "$FASTER_DIR" checkout -q FETCH_HEAD
fi

# 4. Persist shell environment exports idempotently for non-interactive bash shells.
if [ "$(uname -s)" = "Linux" ] && [ -f "$HOME/.bashrc" ]; then
  sed -i '/case \$- in/,/esac/d' "$HOME/.bashrc" 2>/dev/null || true
fi
touch "$HOME/.bashrc"
FASTER_EXPORT='export FASTER_CPP_ROOT="$HOME/.cache/rasterkv/upstream-faster"'
grep -qxF "$FASTER_EXPORT" "$HOME/.bashrc" || echo "$FASTER_EXPORT" >> "$HOME/.bashrc"
if [ -d "$HOME/.cargo/bin" ]; then
  CARGO_PATH_EXPORT='export PATH="$HOME/.cargo/bin:$PATH"'
  grep -qxF "$CARGO_PATH_EXPORT" "$HOME/.bashrc" || echo "$CARGO_PATH_EXPORT" >> "$HOME/.bashrc"
fi

# 5. Warm up the Cargo dependency cache.
cargo fetch --locked

# 6. Install official stable skills (engineering + productivity) from mattpocock/skills.
SKILLS_REPO_URL="https://github.com/mattpocock/skills.git"
SKILLS_CACHE_DIR="$HOME/.cache/mattpocock-skills"
SKILLS_TARGET_DIR="$HOME/.agents/skills"
MANIFEST_FILE="$HOME/.agents/.mattpocock-skills.manifest"

if git -C "$SKILLS_CACHE_DIR" rev-parse --git-dir >/dev/null 2>&1; then
  git -C "$SKILLS_CACHE_DIR" fetch -q --depth 1 origin main
  git -C "$SKILLS_CACHE_DIR" reset --hard -q FETCH_HEAD
else
  rm -rf "$SKILLS_CACHE_DIR"
  mkdir -p "$(dirname "$SKILLS_CACHE_DIR")"
  git clone -q --depth 1 --branch main "$SKILLS_REPO_URL" "$SKILLS_CACHE_DIR"
fi

mkdir -p "$SKILLS_TARGET_DIR"
NEW_MANIFEST="$(mktemp)"
trap 'rm -f "${NEW_MANIFEST:-}"' EXIT

is_managed_skill() {
  [ -f "$MANIFEST_FILE" ] && grep -qxF -- "$1" "$MANIFEST_FILE"
}

FOUND_SKILLS=0
for category in engineering productivity; do
  for skill_dir in "$SKILLS_CACHE_DIR/skills/$category"/*; do
    [ -d "$skill_dir" ] || continue
    [ -f "$skill_dir/SKILL.md" ] || continue
    FOUND_SKILLS=$((FOUND_SKILLS + 1))
    skill_name="$(basename "$skill_dir")"
    target_path="$SKILLS_TARGET_DIR/$skill_name"
    if [ -e "$target_path" ] || [ -L "$target_path" ]; then
      if ! is_managed_skill "$skill_name"; then
        echo "Warning: skipping existing unmanaged skill at $target_path" >&2
        continue
      fi
      rm -rf "$target_path"
    fi
    cp -R "$skill_dir" "$target_path"
    printf '%s\n' "$skill_name" >> "$NEW_MANIFEST"
  done
done

if [ "$FOUND_SKILLS" -eq 0 ]; then
  echo "Error: no skills found in $SKILLS_CACHE_DIR/skills/{engineering,productivity}" >&2
  exit 1
fi

sort -u "$NEW_MANIFEST" -o "$NEW_MANIFEST"
if [ -f "$MANIFEST_FILE" ]; then
  while IFS= read -r old_skill; do
    [ -n "$old_skill" ] || continue
    if ! grep -qxF -- "$old_skill" "$NEW_MANIFEST"; then
      rm -rf "$SKILLS_TARGET_DIR/$old_skill"
    fi
  done < "$MANIFEST_FILE"
fi
mv "$NEW_MANIFEST" "$MANIFEST_FILE"
