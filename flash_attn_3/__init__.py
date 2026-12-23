__version__ = "3.1.0"

from flash_attn_3.flash_attn_interface import (
    flash_attn_func,
    flash_attn_qkvpacked_func,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
    flash_attn_combine,
    get_scheduler_metadata,
)