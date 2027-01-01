
import csv
from pathlib import Path

import pandas as pd


def get_corrected_headers(
    file_path,
    encoding="utf-8",
    delimiter=","
):
    """
    Validate and correct the malformed IndPenSim
    PAT reference header.
    """

    with open(
        file_path,
        "r",
        encoding=encoding,
        newline=""
    ) as f:

        reader = csv.reader(f, delimiter=delimiter)

        original_headers = next(reader)
        first_row = next(reader)

    headers = original_headers.copy()

    # Verify the expected malformed header fragments
    expected_fragments = [
        "1- No Raman spec",
        "1-Raman spec recorded",
        "2-PAT control(PAT_ref:PAT ref)"
    ]

    observed_fragments = [
        name.strip() for name in headers[33:36]
    ]

    if (
        len(headers) == len(first_row) + 2
        and observed_fragments == expected_fragments
    ):

        headers[33:36] = ["PAT reference"]

    elif len(headers) != len(first_row):

        raise ValueError(
            "Unexpected CSV header mismatch: "
            f"{len(headers)} headers and "
            f"{len(first_row)} data fields."
        )

    # Validate corrected headers
    if len(headers) != len(first_row):
        raise ValueError("Header correction failed.")

    if len(headers) != len(set(headers)):
        raise ValueError("Duplicate column names detected.")

    return headers


def read_indpensim_csv(
    file_path,
    encoding="utf-8",
    delimiter=",",
    **kwargs
):
    """
    Read IndPenSim data using validated column names.

    Supports usecols, nrows, chunksize and other
    pandas read_csv arguments.
    """

    headers = get_corrected_headers(
        file_path,
        encoding=encoding,
        delimiter=delimiter
    )

    return pd.read_csv(
        file_path,
        header=None,
        skiprows=1,
        names=headers,
        encoding=encoding,
        sep=delimiter,
        **kwargs
    )
