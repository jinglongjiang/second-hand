#!/usr/bin/env bash
# Copy the pinned official repos into src/ and rename RGL/SG-D3QN top-level packages (crowd_nav/crowd_sim clash with
# q1nav's own). Import paths and the gym id are the only edits. usage: vendor.sh CLONE_ROOT  (CLONE_ROOT holds the 3 clones)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$1
declare -A PIN=([RelationalGraphLearning]=8e87aa5ed8221efd688f8e6857ba4c38637bf6e1
                [SG-D3QN]=c749128275557495e7774017b56cc178ae427ea2
                [safe-interactive-crowdnav]=c702fb8ac9ba6439ca61da7dde68b8524bbc6a1f)
for r in "${!PIN[@]}"; do
  got=$(git -C "$root/$r" rev-parse HEAD); [[ $got == "${PIN[$r]}" ]] || { echo "$r at $got, want ${PIN[$r]}" >&2; exit 1; }
done
mkdir -p "$here/src"
vend() {  # repo prefix
  local dst="$here/src/$2"; [[ -e $dst ]] && { echo "exists: $dst" >&2; exit 1; }
  mkdir -p "$dst"
  cp -r "$root/$1/crowd_nav" "$dst/${2}_nav"; cp -r "$root/$1/crowd_sim" "$dst/${2}_sim"
  find "$dst" -name '*.py' -print0 | xargs -0 perl -pi -e "s/(?<![\\w.])crowd_(nav|sim)(?=\\.(?!py\\b)|')/${2}_\$1/g; s/id='CrowdSim-v0'/id='${2}-CrowdSim-v0'/"
  find "$dst" -name '__pycache__' -prune -exec rm -rf {} +
  echo "${PIN[$1]}" > "$dst/COMMIT"
}
vend RelationalGraphLearning rgl
vend SG-D3QN sg
# SICNav: package names (sicnav, crowd_sim_plus) do not clash; copied unchanged
d="$here/src/sicnav"; [[ -e $d ]] && { echo "exists: $d" >&2; exit 1; }
mkdir -p "$d"; cp -r "$root/safe-interactive-crowdnav"/{sicnav,crowd_sim_plus,LICENSE} "$d/"
mkdir -p "$d/sicnav_diffusion/JMID/MID/models"  # crowd_sim_plus/__init__ imports this empty package only
for f in sicnav_diffusion/__init__.py sicnav_diffusion/JMID/__init__.py sicnav_diffusion/JMID/MID/__init__.py sicnav_diffusion/JMID/MID/models/__init__.py; do
  if [[ -f "$root/safe-interactive-crowdnav/$f" ]]; then cp "$root/safe-interactive-crowdnav/$f" "$d/$f"; fi
done
echo "${PIN[safe-interactive-crowdnav]}" > "$d/COMMIT"
grep -rnP "(^|[^\w.])crowd_(nav|sim)\.(?!py)" --include=*.py "$here/src/rgl" "$here/src/sg" && { echo "unrenamed refs left" >&2; exit 1; } || true
echo vendored OK
