#!/usr/bin/env bash
set -euo pipefail
cd /home/sahil
checks=$1
bundle=$2
commit=$3
sed -i 's/\r$//' "$checks" graphcr-v1-known-hosts
sha256sum -c "$checks"
if [[ ! -d GraphCR-V1-Validation ]]; then
    git clone --branch main "$bundle" GraphCR-V1-Validation >&2
fi
cd GraphCR-V1-Validation
test "$(git rev-parse HEAD)" = "$commit"
tar -xzf ../v1-benchmark-inputs.tar.gz
install -d -m 700 /home/sahil/.ssh
cp ../graphcr-v1-known-hosts /home/sahil/.ssh/
if [[ ! -s /home/sahil/.ssh/graphcr-v1-publish.pub ]]; then
    ssh-keygen -q -t ed25519 -N '' -f /home/sahil/.ssh/graphcr-v1-publish
fi
cat /home/sahil/.ssh/graphcr-v1-publish.pub
