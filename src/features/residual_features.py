"""Apply a frozen reference; unsupported times remain NaN."""
import numpy as np
import pandas as pd
from .preprocessing import KEYS

def apply_reference(df, reference, columns):
    joined = df[KEYS+columns].merge(reference.drop(columns="time_hr"),on="tick",how="left",validate="many_to_one",sort=False)
    support = joined["supported"].eq(True)
    features = {}
    for c in columns:
        r = joined[c]-joined[c+"__median"]
        features[c+"__residual"] = r
        features[c+"__z"] = r/joined[c+"__scale"]
        features[c+"__outside"] = np.where(support, ((joined[c]<joined[c+"__q_low"])|(joined[c]>joined[c+"__q_high"])).astype(float), np.nan)
    return pd.concat([joined[KEYS],pd.DataFrame(features)],axis=1)
