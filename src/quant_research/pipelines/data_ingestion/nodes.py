import pandas as pd
import numpy as np
import requests
from io import BytesIO
from zipfile import ZipFile
import yfinance as yf
import datetime as dt
from ...utils import matrix_op


def parse_date(date: str) -> str:
    MONTH2NUM = {'JAN':'01',
                 'FEB':'02',
                 'MAR':'03',
                 'APR':'04',
                 'MAY':'05',
                 'JUN':'06',
                 'JUL':'07',
                 'AUG':'08',
                 'SEP':'09',
                 'OCT':'10',
                 'NOV':'11',
                 'DEC':'12'}
    if date is not np.nan:
        temp = date.split('-')
        if temp[1].isnumeric():
            date = '-'.join(temp[::-1])
        else:
            temp[1] = MONTH2NUM[temp[1]]
            date = '-'.join(temp[::-1])
    return date


def ingest_ksei_data() -> pd.DataFrame:
    '''
    Get stock listing and other data from KSEI
    NOTE: 
        This function will download latest data from KSEI website.
        The problem is that we will use the listed stocks to run our research and backtest.
        This will cause survival bias, because we will use the stocks that are still listed today, and ignore the stocks that have been delisted.
        To avoid this, ideally we should use all listed stocks and delisted stocks within the backtest period.
        However, that is problem for other time..
    '''
    dls = "https://web.ksei.co.id/Download/efek/efekSaham.txt.zip"
    resp = requests.get(dls, verify=False)
    zipfile = ZipFile(BytesIO(resp.content))
    file = zipfile.namelist()[0]
    df = pd.read_csv(zipfile.open(file), delimiter='|')
    df.loc[:,'Listing Date'] = df.loc[:,'Listing Date'].apply(lambda x : parse_date(x))
    df.loc[:,'Eff. Isin Date'] = df.loc[:,'Eff. Isin Date'].apply(lambda x : parse_date(x))   
    df = df[df['Stock Exchange'].notnull()]
    return df


def extract_listing_data(ksei_data: pd.DataFrame) -> pd.DataFrame:
    '''
    Extract listing date for each stock
    '''
    data = ksei_data[['Securities Code','Listing Date']].dropna()
    data.columns = ['stock','listing_date']
    return data


def ingest_jci_value(start_date: str, interval: str) -> pd.DataFrame:
    """
    Get JCI data from Yahoo Finance
    """
    data = yf.download(tickers='^JKSE', 
                       start=start_date,
                       end=dt.date.today(),
                       auto_adjust=False,
                       interval=interval) 
    data = data[['Adj Close']]
    data = data.reset_index()
    data.columns = ['date','jci_value']  
    data = data.set_index('date')
    return data


def extract_trading_date(data: pd.DataFrame, dropna: bool = True):
    """
    Get trading date data
    """
    dates = data.reset_index()[['date']]
    return dates


def extract_stock_listed(listed: pd.DataFrame, date_list: pd.DataFrame) -> pd.DataFrame:
    """
    Create an index which consist of date and all listed stocks for each date
    """
    stock_list = listed['stock'].values
    stock_listed = pd.DataFrame(0, index=date_list, columns=stock_list)
    for _, row in listed.iterrows():
        stock_listed.loc[row['listing_date']:, row['stock']] = 1

    stock_listed = stock_listed.fillna(0)
    stock_listed = stock_listed.astype(int)
    stock_listed.columns.name = 'stock'
    stock_listed.index.name = 'date'
    stock_listed = stock_listed.reset_index()
    
    index_ref = stock_listed.melt(id_vars='date', var_name='stock')
    index_ref.index.name = 'index'
    index_ref = index_ref.set_index(['date', 'stock']).sort_index()
    index_ref = index_ref[index_ref == 1].dropna()
    index_ref = index_ref.reset_index()[['date','stock']]
    
    return index_ref


def ingest_market_data(stock_listed: pd.DataFrame, interval: str) -> pd.DataFrame:
    '''
    Get market data from Yahoo Finance
    '''
    # Get data
    tickers = (stock_listed['stock'] + '.JK').unique().tolist()#[:5]
    start_date = stock_listed.loc[0,'date']
    end_date = stock_listed.loc[:,'date'].iloc[-1]
    data = yf.download(
        tickers=tickers, 
        start=start_date, 
        end=dt.date.today(), 
        auto_adjust=False, 
        interval=interval,
        )

    # Reformat
    data.index = data.reset_index()['Date']
    data.index = data.index.rename('date')
    data.columns = data.columns.set_levels(data.columns.levels[1].str.replace('.JK', ''), level=1)
    data.columns = data.columns.rename(['feature','stock'])
    data.columns = data.columns.set_levels(['adj_close', 'close', 'high', 'low', 'open', 'volume'],level=0)
    
    # Impute Volume
    data.loc[:,pd.IndexSlice['volume',:]] = data.loc[:,pd.IndexSlice['volume',:]].fillna(0)

    return data


def clean_market_data(data: pd.DataFrame, stock_listed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    '''
    Clean market data, remove outliers, impute missing price, and separate
    '''
    # Remove outliers
    # data = drop_outliers_iqr(data, 1.5) # Deactivated because not efficient enough
    
    # Impute Price
    data = data.ffill()
    
    # Melt
    data = data.unstack().unstack(level=0)
    data.index = data.index.rename(['stock', 'date'])
    data = data.swaplevel(0, 1, 0).sort_index()
    
    # Reindex and separate
    data = data.reindex(stock_listed)
    close = data[['close']]
    adj_close = data[['adj_close']]
    high = data[['high']]
    low = data[['low']]
    open = data[['open']]
    volume = data[['volume']]

    return close, adj_close, high, low, open, volume


def drop_outliers(data):
    '''
    Remove outliers, using z-score with threshold 5 times std
    '''
    result = data.swaplevel(axis=1)
    ref = result.xs('adj_close', level=1, axis=1)
    start_id = 0
    end_id = 240
    while start_id < ref.index.shape[0]:
        
        if end_id > ref.index.shape[0]:
            start_id = ref.index.shape[0] - 240
        
        temp = ref.iloc[start_id:end_id]
        mean = temp.mean()
        std = temp.std()
        outliers = (temp < mean-5*std) | (temp>mean+5*std)
        outlier_stocks = outliers.columns[outliers.sum(0) > 0]
        for stock in outlier_stocks:
            outlier_date = outliers.index[outliers[stock]]
            result.loc[outlier_date, stock] = np.nan
   
        start_id += 240
        end_id += 240
        
    return result.swaplevel(axis=1)


def drop_outliers_iqr(data, mul):
    '''
    Remove outliers, using IQR
    '''
    result = data.copy()
    start_id = 0
    end_id = 240
    while start_id < data.index.shape[0]:
        
        if end_id > data.index.shape[0]:
            start_id = data.index.shape[0] - 240
        
        temp = data.iloc[start_id:end_id]
        q1 = temp.quantile(0.25)
        q3 = temp.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - mul * iqr
        upper_bound = q3 + mul * iqr
        outliers = (temp < lower_bound) | (temp > upper_bound)
        outlier_stocks = outliers.columns[outliers.sum(axis=0) > 0]
        for stock in outlier_stocks:
            outlier_date = outliers.index[outliers[stock]]
            result.loc[outlier_date, stock] = np.nan
   
        start_id += 240
        end_id += 240
        
    return result


def get_end_of_month_dates(date_list: pd.Series) -> pd.DataFrame:
    '''
    Get end of month dates
    '''
    eom_id = date_list.dt.strftime('%Y-%m').drop_duplicates(keep='last')
    date_eom = date_list.loc[eom_id.index]
    return date_eom


def get_first_of_month_dates(date_list: pd.Series) -> pd.DataFrame:
    '''
    Get first of month dates
    '''
    fom_id = date_list.dt.strftime('%Y-%m').drop_duplicates(keep='first')
    date_fom = date_list.loc[fom_id.index]
    return date_fom


def get_calculation_dates(date_list: pd.Series, start_date_IS: str,) -> pd.DataFrame:
    '''
    Get end of month dates
    '''
    eom_id = date_list.dt.strftime('%Y-%m').drop_duplicates(keep='last')
    date_eom = date_list.loc[eom_id.index]
    date_eom = date_eom[(start_date_IS <= date_eom)]
    date_eom = date_eom.to_frame('date_end_of_month')
    return date_eom


def get_rebalancing_dates(date_list: pd.Series, start_date_IS: str,) -> pd.DataFrame:
    '''
    Get first of month dates
    '''
    fom_id = date_list.dt.strftime('%Y-%m').drop_duplicates(keep='first')
    date_fom = date_list.loc[fom_id.index]
    date_fom = date_fom[(start_date_IS <= date_fom)]
    date_fom = date_fom.to_frame('date_first_of_month')
    return date_fom


def get_end_of_month_dates_in_sample(date_list: pd.Series, start_date_IS: str, end_date_IS: str) -> pd.DataFrame:
    '''
    Get end of month dates in in-sample period
    '''
    eom_id = date_list.dt.strftime('%Y-%m').drop_duplicates(keep='last')
    date_eom = date_list.loc[eom_id.index]
    date_eom = date_eom[(start_date_IS <= date_eom) & (date_eom <= end_date_IS)]
    date_eom = date_eom.to_frame('date_end_of_month')
    return date_eom


def get_first_of_month_dates_in_sample(date_list: pd.Series,  start_date_IS: str, end_date_IS: str) -> pd.DataFrame:
    '''
    Get first of month dates in in-sample period
    '''
    fom_id = date_list.dt.strftime('%Y-%m').drop_duplicates(keep='first')
    date_fom = date_list.loc[fom_id.index]
    date_fom = date_fom[(start_date_IS <= date_fom) & (date_fom <= end_date_IS)]
    date_fom = date_fom.to_frame('date_first_of_month')
    return date_fom


def get_sector_mapping(ksei_data: pd.DataFrame) -> pd.DataFrame:
    '''
    Get sector mapping for each stock
    '''
    data = ksei_data[['Securities Code','Sec. sector']]
    data.columns = ['stock','sector']
    data = data.set_index('stock')
    return data


@matrix_op
def calculate_daily_return(data: pd.DataFrame) -> pd.DataFrame:
    return np.log(data / data.shift(1))


@matrix_op
def calculate_monthly_return(data: pd.DataFrame, eom_dates: pd.Series) -> pd.DataFrame:
    data = data.loc[eom_dates]
    return np.log(data / data.shift(1))


@matrix_op
def calculate_future_month_return(data: pd.DataFrame) -> pd.DataFrame:
    return np.log(data.shift(-21) / data)