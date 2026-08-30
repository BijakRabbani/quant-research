from kedro.io import AbstractDataset
import pandas as pd
from typing import Any, Dict
import os


class CustomParquetDataset(AbstractDataset):
    """
    Create custom parquet dataset to handle both pd.Series and pd.DataFrame
    """
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.name = self.filepath.split('/')[-1].split('.')[0]

    def _load(self) -> pd.DataFrame:
        """
        """
        data = pd.read_parquet(self.filepath)
        if len(data.columns) == 1:
            data = data.iloc[:,0]
        return data

    def _save(self, data: pd.DataFrame) -> None:
        """
        """
        if type(data) == pd.Series:
            data.to_frame(name=self.name).sort_index().to_parquet(self.filepath, index=True)
        
        elif type(data) == pd.DataFrame:
            
            # Change column name to data name for df with 1 column
            if data.shape[1] == 1:
                data.columns = [self.name]
        
            data.sort_index().to_parquet(self.filepath, index=True)
        
        else:
            raise Exception('Datatype must be pd.Series or pd.DataFrame')
    
    def _describe(self) -> Dict[str, Any]:
        """"""
        return dict(filepath=self.filepath)
    
    def exists(self):
        return os.path.exists(self.filepath)