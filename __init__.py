from typing import Dict, Any
from .latent_scrub import LatentScrubNode

NODE_CLASS_MAPPINGS: Dict[str, Any] = {
    "LatentResidueCleaner": LatentScrubNode,
}

NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {
    "LatentResidueCleaner": "Latent Residue Cleaner",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]
