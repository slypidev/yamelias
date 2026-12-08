import pandas as pd
from pathlib import Path

def read_file(data_path):
    """Reads a file into a DataFrame based on its extension.

    Supports .csv, .xlsx/.xls/.xlsm/.xlsb, and .json formats.
    Returns None for unsupported extensions.

    Parameters
    ----------
    data_path : str
        Path to the input file.

    Returns
    -------
    pd.DataFrame or None
        Loaded DataFrame, or None if extension is unsupported.
    """
    ext = Path(data_path).suffix
    match ext:
        case '.csv':
            return pd.read_csv(data_path, encoding='UTF-8')
        case '.xlsx' | '.xls' | '.xlsm' | '.xlsb' :
            return pd.read_excel(data_path, encoding='UTF-8')
        case '.json':
            return pd.read_json(data_path, encoding='UTF-8')
        case _:
            return None

