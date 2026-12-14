#!/usr/bin/env bash

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m' # No Color

# if [[ `git status --porcelain` ]]; then
#   echo -e "${RED}Changes must be pushed first.${NC}"
#   exit
# else
v=$(python -c "
import sys
try:
  import tomllib
except ImportError:
  import tomli as tomllib
with open('pyproject.toml', 'rb') as f:
  data = tomllib.load(f)
print(data['project']['version'])
") || exit
# release candidates (x.y.z.rcN) are GitHub pre-releases; others become "latest"
case "$v" in
  *rc*) p=--prerelease ;;
  *) p=--latest ;;
esac

# git tag -a "v${v}" -m "${1:-Release}" && git push origin --tags && echo -e "${GREEN}Released version v${v} ${NC}" && exit
set -v
gh repo set-default munch-group/phasic
if gh release create "$p" "v${v}" --title "v${v}" --notes ""; then
  echo -e "${GREEN}Released version v${v} ($p)${NC}"
else
  echo -e "${RED}Failed${NC}"; exit 1
fi
# fi
