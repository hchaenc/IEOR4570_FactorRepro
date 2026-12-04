"""Owner: A. The Ken French Data Library files this project snapshots.

One entry per dataset ID. `section` says which block of the CSV to keep:
- "monthly_factors": factor files, whose first block is monthly (YYYYMM) and later blocks are annual.
- "value_weighted_monthly": portfolio files, the block titled "Average Value Weighted Returns -- Monthly".
- "equal_weighted_monthly": portfolio files, the block titled "Average Equal Weighted Returns -- Monthly".
`columns`, when set, keeps only those columns (the one-way "Portfolios_Formed_on_*" files put quintiles,
deciles and sometimes other splits side by side in one block; we keep the ten deciles).
"""

from dataclasses import dataclass

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"


@dataclass(frozen=True)
class Source:
    dataset_id: str
    zip_name: str
    section: str  # "monthly_factors" | "value_weighted_monthly" | "equal_weighted_monthly"
    columns: tuple[str, ...] | None = None  # keep only these (in this order); None = all

    @property
    def url(self) -> str:
        return BASE_URL + self.zip_name


DECILES = ("Lo 10", "Dec 2", "Dec 3", "Dec 4", "Dec 5", "Dec 6", "Dec 7", "Dec 8", "Dec 9", "Hi 10")
DECILES_EP = ("Lo 10", "2-Dec", "3-Dec", "4-Dec", "5-Dec", "6-Dec", "7-Dec", "8-Dec", "9-Dec", "Hi 10")  # E/P file's spelling
ONE_WAY_DECILES = [
    ("ac", "Portfolios_Formed_on_AC_CSV.zip", DECILES),          # accruals
    ("ni", "Portfolios_Formed_on_NI_CSV.zip", DECILES),          # net share issues
    ("beta", "Portfolios_Formed_on_BETA_CSV.zip", DECILES),      # market beta
    ("var", "Portfolios_Formed_on_VAR_CSV.zip", DECILES),        # total return variance
    ("resvar", "Portfolios_Formed_on_RESVAR_CSV.zip", DECILES),  # residual (idiosyncratic) variance
    ("ep", "Portfolios_Formed_on_E-P_CSV.zip", DECILES_EP),      # earnings / price
]

SOURCES: dict[str, Source] = {
    s.dataset_id: s
    for s in [
        Source("ff3_factors_monthly", "F-F_Research_Data_Factors_CSV.zip", "monthly_factors"),
        Source("ff_momentum_monthly", "F-F_Momentum_Factor_CSV.zip", "monthly_factors"),
        Source("port6_size_bm_vw_monthly", "6_Portfolios_2x3_CSV.zip", "value_weighted_monthly"),
        Source("port6_size_prior12_2_vw_monthly", "6_Portfolios_ME_Prior_12_2_CSV.zip", "value_weighted_monthly"),
        # A5: profitability, investment, short- and long-term reversal
        Source("ff5_factors_monthly", "F-F_Research_Data_5_Factors_2x3_CSV.zip", "monthly_factors"),
        Source("ff_st_reversal_monthly", "F-F_ST_Reversal_Factor_CSV.zip", "monthly_factors"),
        Source("ff_lt_reversal_monthly", "F-F_LT_Reversal_Factor_CSV.zip", "monthly_factors"),
        Source("port6_size_op_vw_monthly", "6_Portfolios_ME_OP_2x3_CSV.zip", "value_weighted_monthly"),
        Source("port6_size_inv_vw_monthly", "6_Portfolios_ME_INV_2x3_CSV.zip", "value_weighted_monthly"),
        Source("port6_size_prior1_1_vw_monthly", "6_Portfolios_ME_Prior_1_0_CSV.zip", "value_weighted_monthly"),
        Source("port6_size_prior60_13_vw_monthly", "6_Portfolios_ME_Prior_60_13_CSV.zip", "value_weighted_monthly"),
        # A6: one-way decile sort on momentum, value- and equal-weighted (same zip, two blocks)
        Source("port10_prior12_2_vw_monthly", "10_Portfolios_Prior_12_2_CSV.zip", "value_weighted_monthly"),
        Source("port10_prior12_2_ew_monthly", "10_Portfolios_Prior_12_2_CSV.zip", "equal_weighted_monthly"),
        # More factors (2026-12-04): one-way decile sorts, value- and equal-weighted
        *[Source(f"port10_{key}_{w}_monthly", zip_name, f"{'value' if w == 'vw' else 'equal'}_weighted_monthly", cols)
          for key, zip_name, cols in ONE_WAY_DECILES for w in ("vw", "ew")],
    ]
}
