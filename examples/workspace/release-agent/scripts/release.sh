#!/bin/sh
# Tag the current commit as a release. People run this too, so it is frozen in ai-workspace.yaml.
set -eu
version="${1:?usage: release.sh X.Y.Z}"
git tag -a "v$version" -m "release $version"
echo "tagged v$version; push it with: git push origin v$version"
