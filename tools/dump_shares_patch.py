#!/usr/bin/env python3
"""dump_shares_patch.py FILE: adds to a copy of src/stages/direct.cu the writing of every own-shadow job's share (collected where the source has -DBCU_DUMP_SHARES; key: a hash
of the event point and the pair) to the file named by -DBCU_DUMP_SHARES=\"PATH\"; tools/compare_shares.py reads two such files. Not for the tree itself. (Trees before
round 9 B had the collecting in the patch: use the patch of their own commit.)"""
import sys
p=sys.argv[1]
s=open(p).read()
s=s.replace('''        picture_kernel<<<(lines.count + 127) / 128, 128, 0, stream>>>(picture, queue);''','''#ifdef BCU_DUMP_SHARES
        {
            int n = 0;
            cudaMemcpyFromSymbol(&n, g_dump_n, sizeof(n));
            n = std::min(n, 1 << 24);
            std::vector<unsigned long long> keys(static_cast<std::size_t>(n));
            std::vector<float> shares(static_cast<std::size_t>(n));
            cudaMemcpyFromSymbol(keys.data(), g_dump_key, keys.size() * sizeof(unsigned long long));
            cudaMemcpyFromSymbol(shares.data(), g_dump_share, shares.size() * sizeof(float));
            if (FILE* f = std::fopen(BCU_DUMP_SHARES, "ab")) {
                std::fwrite(&n, sizeof(int), 1, f);
                std::fwrite(keys.data(), sizeof(unsigned long long), keys.size(), f);
                std::fwrite(shares.data(), sizeof(float), shares.size(), f);
                std::fclose(f);
            }
            const int zero = 0;
            cudaMemcpyToSymbol(g_dump_n, &zero, sizeof(zero));
        }
#endif
        picture_kernel<<<(lines.count + 127) / 128, 128, 0, stream>>>(picture, queue);''',1)
open(p,'w').write(s)
