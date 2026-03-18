import streamlit as st

import helpers

st.title("Exhaustive Rule Generation From Data Using Decision Trees")

st.text(("This app shows in details how the eXhaustive Decision Tree (XDT) "
        "algorithm compared to state-of-the-art rule generation algorithms. "
        "In particular, while existing methods can only retrieve few rules from the data, "
        "XDT is able to find more rules with at least the same quality."))

st.markdown('''
|            | multi-class | num. feat. | cat. feat. | non-binary cat. | Exhaustive |
|----------|:-----------:|:----------:|:----------:|:---------------:|:----------:|
| SBRL       | ❌      | ❌     | ✅     | ❌          | ❌     |
| CORELS     | ❌      | ❌     | ✅     | ❌          | ❌     |
| DT         | ✅      | ✅     | ✅     | ✅          | ❌     |
| RRL        | ✅      | ✅     | ❌     | ❌          | ❌     |
| XDT (ours) | ✅      | ✅     | ✅     | ✅          | ✅     |
''')
results = {
            "Mushroom": {
                "xdt_gfoil": "mushroom_XDT_gfoil.csv",
                "xdt_gini": "mushroom_XDT_gini.csv",
                "sota": "mushroom_BRL.csv",
                "sota_name": "SBRL",
                "sota_long_name": "Scalable Bayesian Rule List (SBRL)",
                "nb_explanation_per_sample": """
                        |            | min  | max   | mean  | std  |
                        |------------|------|-------|-------|------|
                        | XDT\_gloil | 3.00 | 37.00 | 19.98 | 8.36 |
                        | XDT\_gini  | 1.00 | 33.00 | 6.19  | 5.85 |
                        | BRL        | 1.00 | 1.00  | 1.00  | 0.00 |
                    """
            },
            "IBM Telco Churn dataset": {
                "xdt_gfoil": "telco_XDT_gfoil.csv",
                "xdt_gini": "telco_XDT_gini.csv",
                "sota": "telco_BRL.csv",
                "sota_name": "SBRL",
                "sota_long_name": "Scalable Bayesian Rule List (SBRL)",
                "nb_explanation_per_sample": """
                        |            | min  | max   | mean | std  |
                        |------------|------|-------|------|------|
                        | XDT\_gloil | 0.00 | 12.00 | 1.71 | 2.76 |
                        | XDT\_gini  | 0.00 | 22.00 | 4.11 | 4.96 |
                        | BRL        | 1.00 | 1.00  | 1.00 | 0.00 |
                    """
            },
            "ProPublica's COMPAS recidivism": {
                "xdt_gfoil": "Compas Recidivism_XDT_gfoil.csv",
                "xdt_gini": "Compas Recidivism_XDT_gini.csv",
                "sota": "Compas Recidivism_CORELS.csv",
                "sota_name": "CORELS",
                "sota_long_name": "Certifiably Optimal RulE ListS (CORELS)",
                "nb_explanation_per_sample": """
                        |            | min  | max   | mean | std  |
                        |------------|------|-------|------|------|
                        | XDT\_gloil | 0.00 | 7.00  | 0.06 | 0.51 |
                        | XDT\_gini  | 0.00 | 10.00 | 0.08 | 0.66 |
                        | CORELS     | 1.00 | 1.00  | 1.00 | 0.00 |
                    """
            },
            "Bank-marketing": {
                "xdt_gfoil": "bank-marketing_XDT_gfoil.csv",
                "xdt_gini": "bank-marketing_XDT_gini.csv",
                "sota": "bank-marketing_CORELS.csv",
                "sota_name": "CORELS",
                "sota_long_name": "Certifiably Optimal RulE ListS (CORELS)",
                "sota2": "bank-marketing_RRL.csv",
                "sota_name2": "RRL",
                "sota_long_name2": "Rule-based Representation Learner (RRL)",
                "nb_explanation_per_sample": """
                        |            | min  | max   | mean  | std  |
                        |------------|------|-------|-------|------|
                        | XDT\_gloil | 0.00 | 22.00 | 14.18 | 6.26 |
                        | XDT\_gini  | 0.00 | 8.00  | 1.73  | 1.21 |
                        | RRL        | 0.00 | 3.00  | 0.06  | 0.27 |
                    """
            }
        }

dataset = st.selectbox("Select a dataset", sorted(results.keys()))
dataset_info = results[dataset]

df_xdt_gfoil = helpers.load_rules(dataset_info["xdt_gfoil"])

df_xdt_gini = helpers.load_rules(dataset_info["xdt_gini"])

df_sota = helpers.load_rules(dataset_info["sota"])
df_sota2 = helpers.load_rules(dataset_info["sota2"]) if "sota2" in dataset_info else None

max_cls_brl = df_sota['class'].value_counts().max()
topks = [max_cls_brl, max_cls_brl*2, None]

st.header("Statistical summary of the rules found")

sotas = {dataset_info["sota_name"]: df_sota}
if df_sota2 is not None:
    sotas[dataset_info["sota_name2"]] = df_sota2

st.subheader("Number of explanations per sample")
st.markdown(dataset_info['nb_explanation_per_sample'])

st.subheader("Average performance of the models")
k = st.selectbox("topk", topks)
tab1, tab2 = st.tabs(["XDT with gfoil", "XDT with gini"])

with tab1:
    stats1 = helpers.get_stats(k, df_xdt_gfoil, sotas, "XDT_gfoil")
    st.dataframe(stats1)

with tab2:
    stats2 = helpers.get_stats(k, df_xdt_gini, sotas, "XDT_gini")
    st.dataframe(stats2)

st.header("Rules found per models")
st.markdown('''
Each row in the tables can be read as
`IF [expression] THEN [class] with precision [precision], recall [recall], f1 score [f1]`.
In addition, the following information are provided for each rule:  
+ `tp`: number of sample from the corresponding class that statisfy the expression,  
+ `fp`: number of sample that satisfy the expression but are not from the corresponding class,  
+ `length`: number of conditions in the expression.
''')

st.subheader("Rule found by XDT")
tab1, tab2 = st.tabs(["XDT using GFOIL", "XDT using GINI"])

with tab1:
    st.dataframe(df_xdt_gfoil)

with tab2:
    st.dataframe(df_xdt_gini)

st.subheader("Rules found by SOTA")
st.text("The rules shown here are from the original papers of the methods.")
if df_sota2 is not None:
    tab1, tab2 = st.tabs([dataset_info["sota_long_name"], dataset_info["sota_long_name2"]])
    with tab1:
        st.dataframe(df_sota)
    with tab2:
        st.dataframe(df_sota2)
else:
    tab1 = st.tabs([dataset_info["sota_long_name"]])[0]
    with tab1:
        st.dataframe(df_sota)