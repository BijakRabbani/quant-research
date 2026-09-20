import functools
import pandas as pd
from kedro.config import OmegaConfigLoader
 

def matrix_op(func):
    '''
    Convert data to matrix for before running the function.
    The dataframe shoudl have two index: date and stock, and one column. 
    Otherwise, it will be ignored.
    '''
    @functools.wraps(func)
    def wrapper_decorator(*args, **kwargs):
        args = list(args)
        for i in range(len(args)):
            if type(args[i]) == pd.Series:
                if args[i].index.names != ['date', 'stock']:
                    continue
                args[i] = args[i].to_frame()
            if type(args[i]) == pd.DataFrame:
                if args[i].index.names != ['date', 'stock']:
                    continue
                if args[i].shape[1] != 1:
                    raise Exception('matrix_op only accept Pandas DataFrame with 1 column')
                args[i] = transpose(args[i])

        args = tuple(args)
        result = func(*args, **kwargs)
        result = invtranspose(result)
        return result

    return wrapper_decorator


def transpose(data):
    if type(data) == pd.Series:
        temp = data.to_frame().copy()
    else:
        temp = data.copy()

    column_name = temp.columns[0]
    temp = temp.reset_index(['date', 'stock'])
    result = temp.pivot_table(columns='stock', 
                              index='date', 
                              values=column_name,
                              aggfunc='last')
    return result


def invtranspose(dataT):
    dataT = dataT.reset_index().melt(id_vars='date')
    dataT = dataT.set_index(['date', 'stock'])

    # Get stock listed from config for indexing
    conf_loader = OmegaConfigLoader(conf_source='conf/base')
    index_path = conf_loader.get('catalog')['stock_listed']['filepath']
    stock_listed = pd.read_parquet(index_path)

    # Reindex the dataT with stock listed to ensure consistency
    dataT = dataT.reindex(stock_listed)

    return dataT