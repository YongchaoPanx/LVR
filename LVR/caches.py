# caches.py
# LVR cache data structures

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class LVRCaches:
    """
    Cache structure for LVR algorithm.
    
    Attributes:
        P: log p_V(prefix*) for V-prefixes (prefix in native V); 
           stores log prob of the prefix (joint mass)
        C: relative cover sets for each sub-prefix y_{1:k} in V_sub 
           -> set of V-prefixes in native V
    """
    # P: log p_V(prefix*) for V-prefixes (prefix in native V); store log prob of the prefix (joint mass)
    P: Dict[Tuple[int, ...], float]
    # C: relative cover sets for each sub-prefix y_{1:k} in V_sub -> set of V-prefixes in native V
    C: Dict[Tuple[int, ...], List[Tuple[int, ...]]]

