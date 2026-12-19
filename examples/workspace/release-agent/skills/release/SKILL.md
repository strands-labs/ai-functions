---
name: release
description: Cut a release of this project - check, bump the version, tag.
---

# Cutting a release

1. Make sure the working tree is clean and the tests pass.
2. Bump the version in the project's version file and commit it as `release X.Y.Z`.
3. Run `scripts/release.sh X.Y.Z` from the workspace's folder to tag it.
