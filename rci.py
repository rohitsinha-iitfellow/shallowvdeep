# From the review of papers based on GEM PRJT by NMRC(CVPR)
import math

def rci_score(rqs_list):
    S_shallow = max(rqs_list)
    S_deep = 1
    for rqs in rqs_list:
        S_deep *= rqs
    S_deep = S_deep ** (1 / len(rqs_list))  # Geometric mean
    rci = (S_shallow - S_deep) * math.log2(len(rqs_list) + 1)
    return rci