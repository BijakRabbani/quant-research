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


class CustomExcelDataset(AbstractDataset):
    """
    Dataset class to load and save Excel files.
    It can append data to existing file, drop duplicates based on key column, and sort by specific column.
    """
    def __init__(self, filepath: str, append=True, key_column=None, sort_by=None):
        self.filepath = filepath
        self.append = append
        self.key_column = key_column
        self.sort_by = sort_by

    def _load(self) -> pd.DataFrame:
        """
        """
        data = pd.read_excel(self.filepath)
        return data

    def _save(self, data: pd.DataFrame) -> None:
        """
        """
        if self.append:    
            try:
                old_data = pd.read_excel(self.filepath)
            except FileNotFoundError:
                old_data = pd.DataFrame()
            data = pd.concat([old_data,data])
            
        if self.key_column is not None:
            data = data.drop_duplicates(self.key_column)
        
        if self.sort_by is not None:
            data = data.sort_values(self.sort_by)
        
        data.to_excel(self.filepath, index=False)
        
    def _describe(self) -> Dict[str, Any]:
        """"""
        return dict(filepath=self.filepath)