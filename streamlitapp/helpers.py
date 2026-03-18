import pandas as pd 
import os 

def load_rules(fname: str) -> pd.DataFrame:
    """Load a csv from the outputs folder

    Args:
        fname (str): the file to load

    Returns:
        pd.DataFrame: the dataframe with the expression as index
    """
    cols = ["precision","recall","f1","tp","fp","length","class"]
    df = pd.read_csv(os.path.join("outputs", fname), index_col=0)
    df.set_index("expression", drop=True, inplace=True)
    df = df[cols]
    return df

def avg_scores_per_class(df: pd.DataFrame, topk: int = None, sort_by: str = 'f1') -> pd.DataFrame:
    """Compute the avg score per class in the dataframe

    Args:
        df (pd.DataFrame): the input dataframe
        topk (int): the top k element to consider
        sort_by (str): the criterion to pick the top k.
            Possible value are: `f1`, `recall`, `precision`

    Returns:
        pd.DataFrame: the avg dataframe
    """
    rule_grp = df
    if topk is not None:
        if sort_by is not None:
            rule_grp = rule_grp.sort_values(by=sort_by, ascending=False)
        rule_grp = rule_grp.groupby('class').head(topk)
    df_avg = rule_grp.groupby('class')[['length', 'precision', 'recall', 'f1']].mean()
    df_avg['#rules'] = rule_grp['class'].value_counts()
    df_avg.rename(columns={
                'precision': 'Avg P',
                'recall': 'Avg R',
                'f1': 'Avg F1',
                'length': 'Avg Len'
            }, inplace=True)
    return df_avg

def get_stats(k: int,
              df_xdt: pd.DataFrame,
              sotas: dict[str, pd.DataFrame],
              xdt_name: str) -> pd.DataFrame:
    """Compute statistics for each model and put them in the same dataframe

    Args:
        k (int): the top k rows to select
        df_xdt (pd.DataFrame): the rules found by xdt
        sotas (dict[str, pd.DataFrame]): dict of sota_name -> rules found by the sota
        xdt_name (str): the name of the xdt model

    Returns:
        pd.DataFrame: the statistics
    """
    sort_bys = ['f1', 'recall', 'precision']
    topk_scores = [avg_scores_per_class(df_xdt)]
    keys = [xdt_name]

    for sota_name, df_sota in sotas.items():
        topk_scores.append(avg_scores_per_class(df_sota))
        keys.append(sota_name)

    if k is not None:
        topk_scores_gfoil = [avg_scores_per_class(df_xdt, sort_by=sort_by, topk=k) 
                                for sort_by in sort_bys]

        topk_scores = topk_scores_gfoil + topk_scores
        keys = [f'{xdt_name}@{k}{sort_by[0]}' 
                    for sort_by in sort_bys] + keys

    stats = pd.concat(topk_scores,
            keys=keys,
            axis=0)
    
    return stats