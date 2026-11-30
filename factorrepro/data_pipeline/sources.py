"""Owner: A. The Ken French Data Library files this project snapshots.

One entry per dataset ID. `section` says which block of the CSV to keep:
- "monthly_factors": factor files, whose first block is monthly (YYYYMM) and later blocks are annual.
- "value_weighted_monthly": portfolio files, the block titled "Average Value Weighted Returns -- Monthly".
- "equal_weighted_monthly": portfolio files, the block titled "Average Equal Weighted Returns -- Monthly".
"""

from dataclasses import dataclass

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"


@dataclass(frozen=True)
class Source:
    dataset_id: str
    zip_name: str
    section: str  # "monthly_factors" | "value_weighted_monthly" | "equal_weighted_monthly"

    @property
    def url(self) -> str:
        return BASE_URL + self.zip_name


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
    ]
}
