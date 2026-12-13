#!/usr/bin/env bash
# The registry review's banned constructs (docs/STATUS.md shows the output). Scans what ships (src/, extension.cmake,
# extension.json); tests/, tools/ and docs/ are excluded by production_paths. Exit 0 = nothing banned found.
set -uo pipefail
cd "$(dirname "$0")/../.."
rc=0
scan() { # label, pattern, paths...
  local label=$1 pat=$2; shift 2
  local out
  out=$(git grep -n -I -E "$pat" -- "$@" 2>/dev/null)
  if [ -n "$out" ]; then echo "[$label] FOUND"; echo "$out"; rc=1; else echo "[$label] none"; fi
}
scan "process launching" '\b(system|popen|fork|vfork|execv[a-z]*|execl[a-z]*|posix_spawn[p]?)\s*\(|std::filesystem::.*(copy|remove)_|CreateProcess|ShellExecute' src
scan "network" '\b(socket|connect|getaddrinfo|gethostbyname|curl_[a-z_]+|libcurl|WSAStartup)\b|<(sys/socket|netdb|netinet/in|arpa/inet)\.h>|https?://[a-z0-9.-]+' src
scan "environment harvesting" '\b(getenv|secure_getenv|environ)\b' src extension.cmake
scan "dynamic loading and asm" '\b(dlopen|dlsym|LoadLibrary)\b|__asm|asm\s+volatile' src
scan "cmake process, download, fetch, install code" 'execute_process|FetchContent|ExternalProject|file\s*\(\s*(DOWNLOAD|UPLOAD)|install\s*\(\s*CODE|add_custom_command|include\s*\(|find_program' extension.cmake
scan "private gufo headers" 'gufo/ext/internal|#\s*include\s*"src/(core|models|runtime|platform|families|ext)/' src extension.cmake
# Any gufo include outside gufo/ext/ (a plain second pass):
out=$(git grep -n -I -E '#\s*include\s*[<"]gufo/' -- src | grep -v 'gufo/ext/')
if [ -n "$out" ]; then echo "[non-ext gufo includes] FOUND"; echo "$out"; rc=1; else echo "[non-ext gufo includes] none"; fi
echo "[experimental public headers, listed in README]"; git grep -n -I -E 'gufo/ext/experimental/' -- src | sed 's/^/  /'
echo "[prebuilt binaries in production paths]"
bad=$(git ls-files src extension.cmake extension.json models.lock.json | grep -E '\.(pt|so|a|o|bin|exe|dll|npy|gguf|safetensors|pyc|whl)$')
if [ -n "$bad" ]; then echo "FOUND"; echo "$bad"; rc=1; else echo "  none (fixtures with .pt files exist only under tests/, excluded from production)"; fi
echo "[model ids and keys of this extension]"; python3 -I - <<'PY'
import json
d = json.load(open("extension.json"))
for p in d["providers"]:
    print("  provider", p["id"], p["capability"], p["keys"], p["model_ids"])
for m in d["models"]:
    print("  model", m["id"])
PY
exit $rc
