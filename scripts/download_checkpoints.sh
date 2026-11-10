#!/bin/bash
# Download the two model checkpoints used in the paper into checkpoints/ and check their sha256.
#   TabICL v2:  https://huggingface.co/jingang/TabICL            tabicl-classifier-v2-20260212.ckpt
#   TabPFN v2:  https://huggingface.co/Prior-Labs/TabPFN-v2-clf   tabpfn-v2-classifier.ckpt (vanilla v2 classifier)
# Check the licenses of both model repositories before redistributing the weights.
set -euo pipefail
cd "$(dirname "$0")/../checkpoints"
get() {  # repo file
  [ -f "$2" ] || curl -L --fail -o "$2" "https://huggingface.co/$1/resolve/main/$2"
}
get jingang/TabICL tabicl-classifier-v2-20260212.ckpt
get Prior-Labs/TabPFN-v2-clf tabpfn-v2-classifier.ckpt
shasum -a 256 -c SHA256SUMS
