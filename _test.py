#%%
# import pandas as pd

# data = pd.read_parquet('data/01_raw/date_end_of_month.parquet')

#%%
from pathlib import Path
from kedro.framework.session import KedroSession
from kedro.framework.startup import bootstrap_project


if __name__ == "__main__":

    project_path = Path(__file__).parent 
    print(project_path)
    bootstrap_project(project_path)
    with KedroSession.create(project_path=project_path) as session:
        context = session.load_context()
        session.run(
            pipeline_name='data_ingestion',
            node_names=['get_first_of_month_dates']
            )