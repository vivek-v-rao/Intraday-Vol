ALL_VOL_COLS: list[str] = [
    "vol_cc_ann",
    "vol_cc_pos_ann",
    "vol_cc_neg_ann",
    "vol_co_oc_ann",
    "vol_co_ann",
    "vol_oc_ann",
    "vol_intraday_rv_ann",
    "vol_rsv_pos_ann",
    "vol_rsv_neg_ann",
    "vol_bv_ann",
    "vol_jump_ann",
    "vol_medrv_ann",
    "vol_realized_range_ann",
    "vol_subsampled_rv_ann",
    "vol_tsrv_ann",
    "vol_rk_ann",
    "vol_parkinson_ann",
    "vol_gk_ann",
    "vol_rs_ann",
    "vol_yz_ann",
]

def clean_vol_label(label: str) -> str:
    """Map internal names to display labels."""
    mapping = {
        "vol_cc_ann":             "close-to-close",
        "vol_cc_pos_ann":         "close-to-close+",
        "vol_cc_neg_ann":         "close-to-close-",
        "vol_co_oc_ann":          "close-open/open-close",
        "vol_co_ann":             "close-to-open",
        "vol_oc_ann":             "open-to-close",
        "vol_intraday_rv_ann":    "intraday_rv",
        "vol_rsv_pos_ann":        "semivariance+",
        "vol_rsv_neg_ann":        "semivariance-",
        "vol_bv_ann":             "bipower",
        "vol_jump_ann":           "jump",
        "vol_medrv_ann":          "medrv",
        "vol_realized_range_ann": "realized-range",
        "vol_subsampled_rv_ann":  "subsampled_rv",
        "vol_tsrv_ann":           "tsrv",
        "vol_rk_ann":             "realized_kernel",
        "vol_parkinson_ann":      "parkinson",
        "vol_gk_ann":             "garman-klass",
        "vol_rs_ann":             "rogers-satchell",
        "vol_yz_ann":             "yang-zhang",
    }
    return mapping.get(label, label)


def label_to_col(label: str) -> str | None:
    """Map a display label back to its internal column name, or None if not found."""
    for col in ALL_VOL_COLS:
        if clean_vol_label(col) == label:
            return col
    return None
