#!/usr/bin/env bash

BASE=https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/635/GCF_000001635.26_GRCm38.p6

curl -fL -O "${BASE}/GCF_000001635.26_GRCm38.p6_genomic.gtf.gz"
curl -fL -O "${BASE}/GCF_000001635.26_GRCm38.p6_assembly_structure/Primary_Assembly/assembled_chromosomes/chr2acc"

cat > .sha256 <<'SUMS'
9edd08041fb2b4085646b4c7c852f60f47a7ea65b3bd77d40a65e8d9ba3f3d22  GCF_000001635.26_GRCm38.p6_genomic.gtf.gz
de8843aafbe4eb668d91138e25cd95dc3f81bf6a793e43e515fea38c800ce8b5  chr2acc
SUMS
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum --check .sha256
else
    shasum -a 256 --check .sha256
fi
rm -f .sha256
